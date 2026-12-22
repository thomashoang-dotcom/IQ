"""Fixed-catalog transfer. Reuse the v14 code. Only the row-count guard changes."""
import argparse, sys, csv, hashlib, json, gzip, os, statistics as st, platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'v14'/'nyc'
sys.path.insert(0,str(OLD))
import search as s, check, finish
from search import np, GRID, power_bounds
from finish_check import Checker, pairs
check.ROWS=range(128)
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
if not __debug__:raise SystemExit("Assertions required")
class SmallCatalog(s.Catalog):
    def __init__(self,xx):
        self.X=X=np.array(xx)
        assert X.shape==(128,4) and X.min()>=0 and X.max()<=1
        self.q=q=int(X.min(1).argmax())
        above=np.flatnonzero((X>X[q]).any(1)).tolist()+[q]
        self.sky=sky=np.array([i for i in above if not ((X[above]>=X[i]).all(1)&(X[above]>X[i]).any(1)).any()])
        self.bounds=B=[[power_bounds(z) for z in row] for row in xx]
        # Use coarser 32-bit enclosures for whole-catalog witness scans.
        self.lo=np.array([[[a>>64 for a,b in z] for z in row] for row in B],dtype=np.int64)
        self.hi=self.lo+1
        self.levels=[np.unique(X[:,j],return_index=True) for j in range(4)]
        self.order=np.argsort(X.mean(1),kind='stable')
        self.Z=X[:,None,:]**GRID[None,:,None]

    def proof_box(self,x,rivals,pi,lam,wins,losses,extend):
        return super().proof_box(x,rivals,pi,lam,wins,losses,self.expand)

ARMS=['dominance_low','ceiling_low','dominance_high','ceiling_high']
def bounds(X):
    return [[tuple(check.floor_power(x,k,32) for k in (1,2,3)) for x in r] for r in X]
def prepare(X):
    started=s.clock()
    c=SmallCatalog(X)
    c.fit_range()
    cx=Checker(X,finish.cover(c.X))
    elapsed=s.clock()-started
    rec=dict(masses=c.prelog,pre=np.flatnonzero(c.pre).tolist())
    prior=check.range_mask(json.loads(json.dumps(rec)),bounds(X),c.q)
    assert len(prior)==c.precan.sum()
    return c,cx,rec,elapsed
def solve(c,cx,h,tag,arm):
    c.expand=arm.startswith('ceiling')
    c.order=np.argsort(c.X.mean(1),kind='stable')
    if arm.endswith('high'):c.order=c.order[::-1]
    cx.interval.cache_clear()
    if any(k==0 for i,j,k in h):
        return dict(objects=[],finish=[],kept=np.flatnonzero(c.pre).tolist(),seen=[],tests=0,seconds=0,first_s=0,first_kept=int(c.pre.sum()),first_seen=0)
    start=s.clock()
    stats,objects,kept,seen=s.run(c,h,tag,1,True)
    first=s.clock()-start
    last=stats[-1]
    items,_,sets,rec,_=finish.process(c.X,cx,h,tag,1,set(kept),set(seen))
    return dict(objects=objects,finish=items,kept=sets['kept'],seen=sets['witnessed'],tests=last['tested'],seconds=first+rec['elapsed'],first_s=first,first_kept=len(kept),first_seen=len(seen))
def audit(X,V,cx,prior,h,arm,record):
    assert len(h)==14 and len({tuple(sorted([i,j])) for i,j,v in h})==14
    assert all(0<=i<128 and 0<=j<128 and i!=j and v in (1,-1,0) for i,j,v in h)
    live,seen=set(prior),set()
    if any(k==0 for i,j,k in h):assert not record['objects'] and not record['finish']
    proofs=0
    for kind,x,*data in record['objects']:
        assert x in live-seen
        if kind=='exclude':
            cut,pi,lam=data
            z=check.check_cut(X,h,cut,check.masses(pi),lam)
            if arm.startswith('dominance'):assert cut==[x]*4
            live={i for i in live if any(a>b for a,b in zip(X[i],z))}
            assert x not in live
            proofs+=1
        else:
            assert kind=='witness'
            seen|=check.witness(data[0],V,h)
            assert x in seen
        assert seen<=live
    assert record['first_kept']==len(live) and record['first_seen']==len(seen)
    nbranch=0
    for typ,x,*data in record['finish']:
        assert x in live-seen
        if typ=='w':
            cx.witness(x,pairs(h),*data)
            seen.add(x)
        else:
            assert typ=='e'
            cx.exclude(x,pairs(h),*data)
            live.remove(x)
            nbranch+=1
    assert sorted(live)==record['kept'] and sorted(seen)==record['seen']
    return live,seen,proofs,nbranch

def preflight():
    X=np.random.default_rng(65911).random((128,4)).tolist()
    q=np.asarray(X).sum(1)
    h=[[i,i+1,int(np.sign(q[i]-q[i+1]))] for i in range(0,28,2)]
    c,cx,rec,_=prepare(X)
    covered=set(np.flatnonzero(1.05*q>=max(q)))
    for arm in ARMS:
        r=solve(c,cx,h,'test',arm)
        live,seen,_,_=audit(X,bounds(X),cx,rec['pre'],h,arm,json.loads(json.dumps(r)))
        assert covered<=live
        print(arm,len(seen),len(live),r['tests'])
        if r['objects']:
            corrupt=json.loads(json.dumps(r))
            corrupt['objects'][0][1]=129
            try:audit(X,bounds(X),cx,rec['pre'],h,arm,corrupt)
            except AssertionError:pass
            else:raise AssertionError("Invalid pivot accepted")
    print('Preflight passed')

def inputs(src):
    X=check.load(src/'fixture.json')['X']
    rows=check.load(src/'interviews.json')
    assert len(rows)==108 and len({r['id'] for r in rows})==108
    assert len({(r['seed'],r['truth'],r['arm']) for r in rows})==108
    return X,rows
def run(src,out,cpu):
    if cpu!=None:os.sched_setaffinity(0,{cpu})
    out.mkdir(parents=True,exist_ok=True)
    X,rows=inputs(src)
    env=dict(python=sys.version,numpy=np.__version__,scipy=s.scipy.__version__,os=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),source=sha(__file__),modules={f:sha(OLD/f) for f in ('check.py','finish.py','finish_check.py','search.py','proof/verify.py')},inputs={f:sha(src/f) for f in ('fixture.json','interviews.json')})
    if (out/'environment.json').is_file():assert env==check.load(out/'environment.json')
    else:(out/'environment.json').write_text(json.dumps(env,indent=1))
    s.simplex(np.eye(4))
    c,cx,rec,secs=prepare(X)
    if not (out/'range.gz').is_file():s.write(out/'range.gz',dict(proofs=rec,seconds=secs))
    for j,case in enumerate(rows):
        file=out/('record%03d.gz'%j)
        if file.exists():continue
        data={}
        for arm in ARMS[j%4:]+ARMS[:j%4]:
            data[arm]=solve(c,cx,case['history'],case['id'],arm)
        s.write(file,data)
        if j%10==0:print('Verified search',j,case['id'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['run','preflight'])
    p.add_argument('--source',type=Path,default=ROOT.parent/'transfer')
    p.add_argument('--output',type=Path,default=ROOT/'measured')
    p.add_argument('--cpu',type=int)
    a=p.parse_args()
    if a.operation=='preflight':preflight()
    else:run(a.source,a.output,a.cpu)
