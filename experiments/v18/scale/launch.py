"""Fresh interpreter per plan, paired on one CPU."""
import concurrent.futures, subprocess
from measure import *
def worker(args):
    out,cpu,cases=args
    for case in cases:
        for name,j in trials(case):
            path=out/name
            if path.exists():
                r=v.check.load(path)
                assert r['sources']==fingerprints() and r['environment']==dict(environment(),affinity=[cpu])
                continue
            subprocess.run([sys.executable,'-B',str(HERE/'measure.py'),str(path),*map(str,j),str(cpu)],check=True)
def go(out):
    cpus=sorted(os.sched_getaffinity(0))[:3]
    out.mkdir(exist_ok=True,parents=True)
    jobs=settings()
    if len(cpus)==3:
        split=[jobs[:1],jobs[1:2],jobs[2:]]
    else:split=[jobs[i::len(cpus)] for i in range(len(cpus))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(worker,[(out,cpu,cases) for cpu,cases in zip(cpus,split)]))
if __name__=='__main__':
    go(Path(sys.argv[1]))
