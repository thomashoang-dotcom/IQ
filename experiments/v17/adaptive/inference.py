"""Independent measurement of trusting vs protecting the changed adaptive histories."""
from interviews import *
sys.path.insert(0,str(HERE.parent/'branches'))
import search17 as engine
POLICIES=('observed','omit_share')
def stream(out):
    for i in range(36):
        control=reference(i)
        for name in ARMS: yield i,name,'clean',control[name]
        for entry in read(path(out,i)): yield i,entry['arm'],entry['scenario'],entry
def usable(o):
    return [[i,j,y] for i,j,y in o['transcript'] if y is not None]
def cases(out):
    return {key(usable(o)):usable(o) for _,_,_,o in stream(out)}
def fresh_case(job):
    n,digest,h,out=job
    f=out/'proofs'/(digest+'.gz')
    if f.exists():
        assert read(f)['history']==h
        return
    assert len(h) in (13,14) and len(set((i,j) for i,j,v in h))==len(h)
    assert all(0<=i<j<128 and v in (-1,1) for i,j,v in h)
    run={'history':h}
    order=POLICIES if n%2==0 else POLICIES[::-1]
    for policy in order:
        if policy=='observed':
            with patch.object(engine,'branches',lambda g,name:[g]):
                obj=engine.measure(engine.c,engine.cx,h,policy)
        else:
            obj=engine.measure(engine.c,engine.cx,h,policy)
        run[policy]=obj
    save(f,pack(run))
def files(out):
    return {str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in [Path(__file__),Path(engine.__file__),
        ROOT/'v14/batch/verifier.py',ROOT/'v14/nyc/proof/verify.py']}|{'design':sha((out/'design.json').read_bytes())}
def prove(out,workers):
    d=cases(out)
    print(len(d),'distinct histories including clean controls',flush=True)
    ready=dict(inputs=files(out),objective='Weak binary choices. Observed branch alone and all single omissions with sharing. Retain original range mask if observed conflict is proved. 3000 boxes per refinement attempt.',
        jobs=list(d.keys()),workers=workers,platform=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),threads=1,
        cpu=next(i.split(':',1)[1].strip() for i in Path('/proc/cpuinfo').read_text().splitlines() if i.startswith('model name')))
    f=out/'membership.json'
    content=(json.dumps(ready,indent=1,sort_keys=True)+'\n').encode()
    if f.exists():assert f.read_bytes()==content
    else:save(f,content)
    jobs=[(j,k,h,out) for j,(k,h) in enumerate(d.items())]
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=engine.initialize,initargs=(old.fixture['X'],)) as pool:
        start=time.perf_counter()
        for i,_ in enumerate(pool.map(fresh_case,jobs),1):
            if i%10==0 or i==1 or i==len(jobs):print(i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':prove(Path(sys.argv[1]),int(sys.argv[2]))
