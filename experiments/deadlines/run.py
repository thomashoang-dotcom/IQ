"""Timing of completed updates on all entropy histories, NYC 2023 catalog."""
import argparse, inspect, json, os, platform, sys, time, uuid
from pathlib import Path
HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
sys.path.insert(0,str(ROOT/'cert23'))
import verify23 as v
from verify23 import check, s, np, sha
PLAN=check.load(HOME/'design.json')
MS=PLAN['budgets_ms']
ARMS=PLAN['arms']
assert ARMS==v.ARMS

def sources():
    return {k:sha(ROOT/k) for k in ('deadlines/design.json','deadlines/run.py',
            'cert23/verify23.py','v14/nyc/search.py','v14/nyc/check.py','v14/nyc/proof/verify.py')}

def inputs():
    src=ROOT/'transfer'
    for f,digest in PLAN['sources'].items():
        assert sha(src/f)==digest
    X,rows=v.inputs(src)
    tasks=[(i,r) for i,r in enumerate(rows) if r['arm']=='entropy']
    assert len(tasks)==36 and len(X)==128
    assert {(r['seed'],r['truth']) for i,r in tasks}=={(k,t) for k in range(912001,912019) for t in ['linear','nonlinear']}
    for _,r in tasks:
        h=r['history']
        assert len(h)==len({tuple(sorted((a,b))) for a,b,q in h})==14
        assert all(0<=a<128 and 0<=b<128 and a!=b and q in (-1,1) for a,b,q in h)
    return X,tasks

# Build an instrumented copy in this process only. One timestamp after
# each completed test, including failures. Copy masks for exact ID checks.
def instrument():
    source=inspect.getsource(s.run)
    marker='            if tested in ['
    assert source.count(marker)==1
    ns=dict(vars(s))
    ns['trace']=[]
    code=source.replace(marker,"            trace.append((clock()-begin, name, x, len(objects), kept.copy(), seen.copy()))\n"+marker)
    code=code.replace("    begin=clock()","    begin=clock()\n    trace.append(begin)")
    exec(compile(code,'<recording copy of search.run>','exec'),ns)
    return ns['run'],ns['trace']
timed,trace=instrument()

def prepare(X):
    t=s.clock()
    c=v.SmallCatalog(X)
    k=s.clock()
    stats=c.fit_range()
    stop=s.clock()
    return c,dict(build_s=k-t,range_s=stop-k,setup_s=stop-t,stats=stats,
                  proofs=dict(pre=np.flatnonzero(c.pre).tolist(),masses=c.prelog))

def solve(c,h,tag,arm):
    trace.clear()
    c.expand=arm.startswith('ceiling')
    c.order=np.argsort(c.X.mean(1),kind='stable')
    if arm.endswith('high'): c.order=c.order[::-1]
    stats,objects,kept,seen=timed(c,h,tag,1,True)
    end=s.clock()-trace.pop(0)
    assert stats[-1]['stage']=='joint' and stats[-1]['tested']==len(trace)
    # Timestamps use the internal begin in search.run. Align to the
    # wrapper completion clock by recording that internal begin directly.
    rows=[[dt,name,x,n,np.flatnonzero(l).tolist(),np.flatnonzero(w).tolist()]
          for dt,name,x,n,l,w in trace]
    return dict(seconds=end,events=rows,stats=stats,objects=objects,kept=kept,seen=seen)

def preflight():
    X=np.random.default_rng(65911).random((128,4)).tolist()
    q=np.asarray(X).sum(1)
    h=[[i,i+1,int(np.sign(q[i]-q[i+1]))] for i in range(0,28,2)]
    c,meta=prepare(X)
    reports={}
    for arm in ARMS:
        r=solve(c,h,'synthetic',arm)
        st,objs,kept,seen=s.run(c,h,'synthetic',1,True)
        assert (objs,kept,seen)==(r['objects'],r['kept'],r['seen'])
        assert r['events'][-1][4:]==[kept,seen]
        assert set(np.flatnonzero(1.05*q>=max(q)))<=set(kept)
        reports[arm]=dict(tests=len(r['events']),kept=len(kept),seen=len(seen))
    return reports

def run(out,cpus):
    if hasattr(os,'sched_setaffinity'):
        avail=os.sched_getaffinity(0)
        if cpus is None:cpus=[4,5] if {4,5}<=avail else sorted(avail)[:2]
        os.sched_setaffinity(0,set(cpus))
    elif cpus is not None:raise ValueError('Affinity unsupported')
    allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    out.mkdir(parents=True,exist_ok=True)
    env=dict(python=sys.version,numpy=np.__version__,scipy=s.scipy.__version__,platform=platform.platform(),
             affinity=allowed,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
             code=sources(),inputs=PLAN['sources'],preflight=preflight())
    path=out/'environment.json'
    if path.exists():
        prev=check.load(path)
        for k in env:assert env[k]==prev[k],k
    else:
        assert not list(out.iterdir()),'Choose new destination'
        env['run_id']=uuid.uuid4().hex
        path.write_text(json.dumps(env,indent=2)+'\n')
    X,tasks=inputs()
    # Store each observed catalog setup once with the session batch using it.
    new=[(j,i,r) for j,(i,r) in enumerate(tasks) if not (out/f'case{i:03}.gz').exists()]
    if not new:return
    batch=uuid.uuid4().hex[:12]
    c,setup=prepare(X)
    s.write(out/f'setup_{batch}.gz',setup)
    print('Catalog prepared in %.3f ms'%(setup['setup_s']*1000),flush=True)
    for j,i,r in new:
        order=ARMS[j%4:]+ARMS[:j%4]
        data={a:solve(c,r['history'],r['id'],a) for a in order}
        s.write(out/f'case{i:03}.gz',dict(id=r['id'],batch=batch,arms=data))
        print(j+1,r['id'],*[round(x['seconds']*1e3,1) for x in data.values()],flush=True)
    import subprocess
    subprocess.run([sys.executable,'-B',str(HOME/'check.py'),str(out),'--write'],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--cpus',nargs='+',type=int)
    a=p.parse_args()
    run(a.directory.resolve(),a.cpus)
