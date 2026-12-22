"""Independent full-power search on the 15 branches of the last-answer intervention."""
import os,sys,json,gzip,hashlib,time,platform,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
sys.path.insert(0,str(EXP/'cert23'))
import verify23 as v
import numpy as np
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(h):return hashlib.sha256(json.dumps(h).encode()).hexdigest()
def flip(h,k):
    return [[i,j,-a if l==k else a] for l,(i,j,a) in enumerate(h)]
def inputs():
    x=read(EXP/'transfer/fixture.json')['X']
    rows=[i for i in read(EXP/'transfer/interviews.json') if i['arm']=='entropy']+read(HERE.parent/'robust/measured/profiles.json')
    assert len(rows)==60 and all(len(r['history'])==14 for r in rows)
    assignments={}
    for r in rows:
        h=flip(r['history'],13)
        hs=[h]+[flip(h,k) for k in range(14)]
        assert hs[-1]==r['history']
        assignments[r['id']]=hs
    return x,rows,assignments
def init(x):
    global c,cx
    c,cx,_,_=v.prepare(x)
def solve(job):
    h,p=job
    if p.exists():return
    t=time.perf_counter()
    obj=v.solve(c,cx,h,'branch','ceiling_low')
    obj['online']=time.perf_counter()-t
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),compresslevel=3,mtime=0))
    tmp.replace(p)
def fresh(out,workers):
    out.mkdir(exist_ok=True,parents=True)
    x,rows,assign=inputs()
    env=dict(python=platform.python_version(),workers=workers,numpy=np.__version__,scipy=v.s.scipy.__version__,
             code=sha(HERE/'engine.py'),search=sha(EXP/'cert23/verify23.py'),inputs=sha(HERE.parent/'robust/measured/profiles.json'))
    e=out/'identity.json'
    if e.exists():assert read(e)==env
    else:e.write_text(json.dumps(env,indent=1))
    r=out/'proofs';r.mkdir(exist_ok=True)
    jobs={key(h):h for hs in assign.values() for h in hs}
    print('Unique branches',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(x,)) as pool:
        for j,_ in enumerate(pool.map(solve,[(h,r/(u+'.gz')) for u,h in jobs.items()])):
            if j%40==0:print(j,flush=True)
if __name__=='__main__':fresh(Path(sys.argv[1]),int(sys.argv[2]))
