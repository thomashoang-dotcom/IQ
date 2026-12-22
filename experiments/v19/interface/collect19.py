"""Matched single-thread ordinary filters. Neither verifier sees hidden scores."""
import os, platform, sys, time, hashlib
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from iq19 import ROOT, ordinary, protected, filter_catalog, np
from collect import sessions, CAT, ADAPT, read, save, rows, HARNESS
import scipy
HERE=Path(__file__).resolve().parent
ARMS=('v18','v19')


def digests():
    files=HARNESS+[HERE/'PLAN.md', HERE/'iq19.py', HERE/'collect19.py',Path(protected.__file__)]
    return {str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}


def apply(m,x,h,proof=None):
    assert m in ARMS
    return (filter_catalog if m=='v19' else ordinary.filter_catalog)(x,h,proof,trusted=True)


def measure(out):
    out.mkdir(exist_ok=True,parents=True)
    cpu=max(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    cfg=dict(files=digests(),cpu=cpu,cpu_model=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor()),
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,workers=1,threads=1,trials=2)
    if (out/'identity.json').exists():
        if cfg!=read(out/'identity.json'):
            raise ValueError('Changed runtime. Use a fresh directory.')
    else:
        if any(out.iterdir()):raise ValueError('Use an empty directory')
        save(out/'identity.json',cfg)
    X=np.array(read(CAT)['X'])
    warm=np.array([[1.,0.],[0.,1.],[.25,0.],[0.,9/64],[1.,1.]])
    for m in ARMS:apply(m,warm,[(0,1,'weak'),(3,2,'weak')])
    for j,(key,h) in enumerate(sorted(sessions().items())):
        dest=out/('proof%03d.json.gz'%j)
        if dest.exists():
            assert read(dest)['key']==list(key)
            continue
        logs={};times=[]
        for rep in range(2):
            for rank,m in enumerate(ARMS if (j+rep)%2==0 else ARMS[::-1]):
                start=time.perf_counter_ns()
                mask,log=apply(m,X,h)
                ns=time.perf_counter_ns()-start
                assert (not rep or logs[m]==log) and log['retained']==np.flatnonzero(mask).tolist()
                logs[m]=log
                times.append([rep,rank,m,ns])
        save(dest,dict(key=key,logs=logs,times=times))
        if j%40==0:print('Matched NYC sessions',j+1,'of 324',flush=True)


if __name__=='__main__':
    measure(Path(sys.argv[1]))
