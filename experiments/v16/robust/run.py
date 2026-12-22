"""One-error outer sets. All branch proofs tested over the continuous range."""
from pathlib import Path
import sys,os,hashlib,json,time,subprocess,gzip,csv,statistics,platform,argparse
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
sys.path.insert(0,str(EXP/'v14/batch'))
import verifier as v
import numpy as np, scipy
import ranges
if not __debug__:raise SystemExit("Do not disable assertions")
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,s):
    tmp=p.with_suffix('.part')
    tmp.write_bytes(s)
    tmp.replace(p)
def writecsv(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
X=np.array(load(EXP/'transfer/fixture.json')['X'])
v.PIVOTS=24
def answers(h):
    return [dict(i=i,j=j,answer=a) for i,j,a in h]
def line(h,k):
    return [[i,j,-a if u==k else a] for u,(i,j,a) in enumerate(h)]
def key(h):return hashlib.sha256(json.dumps(h).encode()).hexdigest()
def branches(h):
    return [h]+[line(h,k) for k in range(14)]
def collect(out):
    old=[r for r in load(EXP/'transfer/interviews.json') if r['arm']=='entropy']
    new=load(out/'profiles.json')
    assert len(old)==36 and len(new)==24
    result=[]
    for r in old+new:
        y=np.array(r['scores'])
        if 'w' in r:
            assert np.allclose((X**r['p'])@r['w'],y,atol=1e-12,rtol=0)
        h=r['history']
        g=[(y[i]-y[j])*a for i,j,a in h]
        assert len(g)==14 and min(g)>1e-12
        for label,k in [('clean',None),('last',13),('smallest',int(np.argmin(g))),('largest',int(np.argmax(g)))]:
            hh=h if k is None else line(h,k)
            result.append((r,label,k,hh,None if k is None else g[k]))
    return result
def maskids(m):return np.flatnonzero(m).tolist()
def probe(R,h,pivots):
    # Use exactly the supplied pivots and the same rival set as the original verifier.
    raw=v.proposals
    try:
        v.proposals=lambda x,m:(pivots,raw(x,m)[1])
        return v.verify(X,R,answers(h))
    finally:v.proposals=raw
def trial(j,h,R):
    allh=branches(h)
    tic=time.perf_counter()
    pivots,_=v.proposals(X,R)
    live,certs=probe(R,h,pivots)
    base_s=time.perf_counter()-tic
    base=dict(ids=maskids(live),proofs=certs,n=len(pivots),seconds=base_s)
    out=dict(observed=base)
    for name in (['plain','reuse'] if j%2==0 else ['reuse','plain']):
        t=time.perf_counter()
        proofs=[];union=live.copy();lp=len(pivots)
        if name=='reuse':
            boxes=[np.all(X<=np.array([float.fromhex(x) for x in p['limits']]),axis=1) for p in certs]
        for k,b in enumerate(allh[1:]):
            retained=R.copy()
            if name=='reuse':
                for z,p in zip(boxes,certs):
                    if p['dual'][k]==0: retained &= ~z
            test=pivots[retained[pivots]]
            if len(test):rows,extra=probe(R,b,test)
            else:rows,extra=R,[]
            union |= rows & retained
            proofs.append(extra)
            lp+=len(test)
        dt=base_s+time.perf_counter()-t
        out[name]=dict(ids=maskids(union),proofs=proofs,n=lp,seconds=dt)
    return out
def audit(h,R,record):
    pivots,_=v.proposals(X,R)
    obs=record['observed']
    def replay(a,ps,allowed):
        assert len({p['pivot'] for p in ps})==len(ps)
        assert all(p['pivot'] in allowed for p in ps)
        return v.replay(X,R,answers(a),ps)
    observed=replay(h,obs['proofs'],pivots)
    assert maskids(observed)==obs['ids'] and obs['n']==len(pivots)
    for name in ('plain','reuse'):
        r=record[name]
        assert len(r['proofs'])==14 and r['seconds']>=obs['seconds']>0
        union=observed.copy();n=len(pivots)
        # Replay inherited certificates against the altered constraints, not a mask copy.
        for k,(a,extra) in enumerate(zip(branches(h)[1:],r['proofs'])):
            shared=[p for p in obs['proofs'] if p['dual'][k]==0] if name=='reuse' else []
            possible=replay(a,shared,pivots)
            allowed=pivots[possible[pivots]]
            n+=len(allowed)
            union |= possible & replay(a,extra,allowed)
        assert maskids(union)==r['ids'] and n==r['n']
def job(args):
    j,h,R,path=args
    if path.exists():return
    r=trial(j,h,R)
    save(path,gzip.compress(json.dumps(r,separators=(',',':')).encode(),compresslevel=2,mtime=0))
def generate(out,workers):
    out.mkdir(exist_ok=True,parents=True)
    env=dict(mode='robust-v16',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,workers=workers,
             sources={str(f.relative_to(EXP)):sha(f) for f in [HERE/'profiles.py',HERE/'run.py',HERE/'plan.json',EXP/'transfer/interviews.json',EXP/'transfer/fixture.json',EXP/'v14/batch/verifier.py',EXP/'v14/batch/ranges.py']})
    ep=out/'identity.json'
    if ep.exists():assert load(ep)==env
    else:save(ep,json.dumps(env,indent=2).encode())
    if not (out/'profiles.json').exists():subprocess.run([sys.executable,'-B',str(HERE/'profiles.py'),str(out)],check=True)
    obs=collect(out)
    unique={key(h):h for r,label,k,h,g in obs}
    d=out/'proofs';d.mkdir(exist_ok=True)
    R,records,_=ranges.classify(X)
    save(out/'range.json',json.dumps(records).encode())
    jobs=[(j,h,R,d/(k+'.gz')) for j,(k,h) in enumerate(unique.items())]
    print('Distinct histories',len(jobs),flush=True)
    a=trial(0,jobs[0][1],R);audit(jobs[0][1],R,a)
    print('Preflight',[(m,round(t['seconds'],3),len(t['ids'])) for m,t in a.items()],flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(job,jobs)):
            if (i+1)%10==0:print(i+1,'completed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--run',action='store_true')
    p.add_argument('--workers',type=int,default=1);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.run:
        if not a.out: p.error('Specify an output directory')
        generate(a.out,a.workers)
    if (HERE/'report.py').exists():
        subprocess.run([sys.executable,'-B',str(HERE/'report.py'),str(a.out or HERE/'measured'),'write' if a.run else 'verify'],check=True)
    else:raise SystemExit('Missing reporting module')
