"""Branch consistency and checked one-error execution for the NYC replay."""
import sys,os
for k in ('OMP_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict,Counter
from time import perf_counter as now
import platform,json,hashlib,gzip
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'cert23'),str(ROOT/'v14/batch')]
import verify23 as v
import verifier as cert
from verify23 import np
if not __debug__: raise SystemExit("Use Python with assertions enabled")
ARMS=['reverse','omit','reverse_share','omit_share']
DEADLINES=[.5,1.,2.]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(h):return hashlib.sha256(json.dumps(h).encode()).hexdigest()
def flip(h,k):return [[i,j,-s if t==k else s] for t,(i,j,s) in enumerate(h)]
def inputs():
    x=read(ROOT/'transfer/fixture.json')['X']
    rows=[i for i in read(ROOT/'transfer/interviews.json') if i['arm']=='entropy']+read(ROOT/'v16/robust/measured/profiles.json')
    assert len(rows)==60 and all(len(r['history'])==14 for r in rows)
    jobs={}
    for r in rows:
        h=flip(r['history'],13)
        assert len({tuple(sorted([a,b])) for a,b,s in h})==14 and all(a!=b and s in (-1,1) for a,b,s in h)
        jobs.setdefault(key(h),h)
    return x,rows,jobs
def branches(h,arm):
    return ([h]+[flip(h,k) for k in range(len(h))]) if arm.startswith('reverse') else [h[:k]+h[k+1:] for k in range(len(h))]
def pairlist(h):return [(a,b) if s==1 else (b,a) for a,b,s in h]
def conflict(c,h):
    W,L=np.array(pairlist(h)).T
    z=(c.Z[L]-c.Z[W]).reshape(len(h),-1)
    r=cert.lp(np.r_[np.zeros(len(h)),-1.],A_ub=np.c_[-z.T,np.ones(z.shape[1])],
              b_ub=np.zeros(z.shape[1]),A_eq=np.r_[np.ones(len(h)),0.][None,:],
              b_eq=[1.],bounds=[(0,None)]*len(h)+[(None,None)])
    if not r.success or r.x[-1]<1e-8:return None
    lam=[max(0,round(t*cert.M)) for t in r.x[:-1]]
    for col in c.X.T:
        net=defaultdict(int)
        for i,j,l in zip(L,W,lam):
            net[col[i]]+=l
            net[col[j]]-=l
        if not cert.positive(net,1):return None
    return lam

class Refine(v.finish.Finish):
    """Use the previous continuous-power verifier with variable history length."""
    def __init__(self,c,cx,h):
        self.check=cx
        self.choices=pairlist(h)
        self.X=c.X
        self.r=c.X[cx.cover]
        self.u,self.v=[c.X[list(ids)] for ids in zip(*self.choices)]
        self.stats=Counter()
class LP:
    def __init__(self,c,h):
        self.win,self.loss=np.array(pairlist(h)).T
        d=(c.Z[self.win]-c.Z[self.loss]).reshape(len(h),-1).T
        self.A=np.c_[-c.Z[c.sky].reshape(len(c.sky),-1).T,d,np.ones(d.shape[0])]
        self.E=np.r_[np.ones(len(c.sky)),np.zeros(len(h)+1)][None,:]
        self.cost=np.r_[np.zeros(self.A.shape[1]-1),-1.]
        self.bounds=[(0,None)]*(len(self.cost)-1)+[(None,None)]
    def visit(self,c,x):
        sol=v.s.linprog(self.cost,A_ub=self.A,b_ub=-1.05*c.Z[x].ravel(),A_eq=self.E,b_eq=[1.],
                        bounds=self.bounds,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not sol.success:return
        if sol.fun < -1e-9:
            k=len(c.sky)
            pi=np.rint(sol.x[:k]*1e10).astype(np.int64)
            lam=np.rint(sol.x[k:-1]*1e10).astype(np.int64)
            cut=c.proof_box(x,c.sky,pi,lam,self.win,self.loss,True)
            if cut is not None:
                return ('cut',cut,{int(r):int(k) for r,k in zip(c.sky,pi) if k},lam.tolist())
        else:
            atoms=-sol.ineqlin.marginals.reshape(len(v.GRID),4)
            p=np.rint(2*(v.GRID@atoms)/np.maximum(atoms.sum(0),1e-13)).clip(1,3).astype(int)
            for proposal in [p,np.ones(4,int),np.full(4,2),np.full(4,3)]:
                obj=c.witness(x,proposal,self.win,self.loss)
                if obj is not None:return ('profile',*obj)

def measure(c,cx,h,arm):
    cx.interval.cache_clear()
    start=now()
    bs=branches(h,arm)
    reuse=arm.endswith('share')
    impossible=[conflict(c,g) for g in bs]
    live=np.tile(c.pre,(len(bs),1))
    seen=np.zeros(len(c.X),bool)
    for j,p in enumerate(impossible):
        if p:live[j]=False
    screen=now()-start
    sets=[set(pairlist(g)) for g in bs]
    engines=[None if impossible[i] else LP(c,g) for i,g in enumerate(bs)]
    ops=[];tried=0;extra=0;boxes=0;discharged=0
    order=c.order.tolist()
    def record(b,x,it):
        ops.append([now()-start,b,x,*it])
    # Each pivot gets one joint LP per live branch. A checked profile in any
    # branch settles membership in the union. Only the shared arm transfers cuts.
    for x in order:
        if seen[x]:continue
        for i,lp in enumerate(engines):
            if not live[i,x]:continue
            tried+=1
            result=lp.visit(c,x)
            if not result:continue
            if result[0]=='profile':
                seen |= result[1]
                record(i,x,['profile',result[2]])
                break
            _,cut,pi,lam=result
            support={t for t,w in zip(pairlist(bs[i]),lam) if w}
            mask=(c.X<=c.X[cut,np.arange(4)]).all(1)
            for j in range(len(bs)):
                if j==i or reuse and support<=sets[j]:
                    if j!=i:discharged+=int((live[j]&mask).sum())
                    live[j,mask]=False
            assert not live[i,x]
            record(i,x,result)
    pivots_s=now()-start
    refiners=[None if impossible[j] else Refine(c,cx,g) for j,g in enumerate(bs)]
    # First seek witnesses across all branches before spending a refinement
    # budget on any single branch. Every LP and every interval check is timed.
    for x in sorted(np.flatnonzero(live.any(0)&~seen).tolist()):
        for i,solver in enumerate(refiners):
            if not live[i,x]:continue
            extra+=1
            obj=solver.witness(x)
            if obj:
                seen[x]=True
                record(i,x,['w',*obj[2:]])
                break
        if seen[x]:continue
        for i,solver in enumerate(refiners):
            if not live[i,x]:continue
            solver.stats.clear()
            tree=solver.branch(x)
            boxes+=solver.stats['boxes']
            if tree:
                live[i,x]=False
                record(i,x,['e',tree])
    rows=np.flatnonzero(live.any(0)).tolist()
    known=np.flatnonzero(seen).tolist()
    stop=now()-start
    assert set(known)<=set(rows)
    return dict(arm=arm,conflict=impossible,screen=screen,first=pivots_s,seconds=stop,tests=tried,transferred=discharged,
                refinements=extra,boxes=boxes,ops=ops,outer=rows,seen=known)
def initialize(x):
    global c,cx
    c,cx,_,_=v.prepare(x)
    c.expand=True
def run_one(job):
    ident,h,out,j,order=job
    dest=out/'proofs'/(ident+'.gz')
    if dest.exists():return
    data={}
    for arm in order:
        r=measure(c,cx,h,arm);data[arm]=r
        print(j,arm,'time',round(r['seconds'],3),'screen',sum(bool(s) for s in r['conflict']),'tests',r['tests'],'excess',len(r['outer'])-len(r['seen']),'boxes',r['boxes'],flush=True)
    v.s.write(dest,data)
def fresh(out,workers):
    x,_,jobs=inputs()
    out.mkdir(exist_ok=True,parents=True)
    (out/'proofs').mkdir(exist_ok=True)
    paths=['v17/branches/search17.py','v14/nyc/finish.py','v14/nyc/search.py','v14/nyc/finish_check.py','v14/nyc/proof/verify.py','v14/nyc/check.py','v14/batch/verifier.py','cert23/verify23.py','transfer/fixture.json','transfer/interviews.json','v16/robust/measured/profiles.json']
    env=dict(python=sys.version,numpy=np.__version__,scipy=v.s.scipy.__version__,workers=workers,threads=1,cpus=sorted(os.sched_getaffinity(0)),platform=platform.platform(),
             cpu=next(k.split(':',1)[1].strip() for k in Path('/proc/cpuinfo').read_text().splitlines() if k.startswith('model name')),digests={k:sha(ROOT/k) for k in paths})
    p=out/'identity.json'
    if p.exists():assert read(p)==env
    else:p.write_text(json.dumps(env,indent=2))
    todo=[]
    for j,(ident,h) in enumerate(jobs.items()):
        order=ARMS[j%4:]+ARMS[:j%4]
        todo.append((ident,h,out,j,order))
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(x,)) as pool:
        list(pool.map(run_one,todo))
if __name__=='__main__':fresh(Path(sys.argv[1]),int(sys.argv[2]))
