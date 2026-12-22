"""Compare two one-error searches after a shared redundancy rule, using IQ v18 unchanged."""
import os,sys,subprocess,concurrent.futures,time,hashlib,json
from pathlib import Path
if not __debug__:raise RuntimeError("Enable assertions.")
HOME=Path(__file__).resolve().parent
REPO=Path(sys.argv[1]).resolve()
P=REPO/'experiments'/'v18'/'scale'
sys.path.insert(0,str(P))
import measure as m
e=m.e
def jobs(case):
    city,tag,condition,n=case
    for i in range(n):
        arms=['omit','omit_share']
        if i%2:arms.reverse()
        for pos,arm in enumerate(arms):
            yield f'{tag}-{condition}-{arm}-{i}.gz',(city,tag,condition,arm,i,pos)

def measure(path,city,tag,condition,arm,rep,pos,cpu):
    # Each fresh process charges all 14 probes within the v18 search clock.
    raw_measure=e.measure
    def timed(c,cx,h,method):
        log={}
        def reduced(h,method):
            t=time.perf_counter()
            opposite=[e.conflict(c,e.flip(h,k)) for k in range(len(h))]
            live=[k for k,proof in enumerate(opposite) if proof is None] or [0]
            log.update(opposite=opposite,live=live,probe_seconds=time.perf_counter()-t)
            bs=m.ORIGINAL(h,method)
            return [bs[k] for k in live]
        e.branches=reduced
        r=raw_measure(c,cx,h,method)
        r['prune']=log
        r['comparison_code']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return r
    e.measure=timed
    m.one(Path(path),city,tag,condition,arm,rep,pos,cpu)

def worker(args):
    cpu,out,case=args
    for filename,job in jobs(case):
        dest=out/filename
        assert not dest.exists()
        subprocess.run([sys.executable,'-B',__file__,REPO,'trial',dest,*map(str,job),str(cpu)],check=True)

if __name__=='__main__':
    if sys.argv[2]=='trial':
        measure(*sys.argv[3:8],*map(int,sys.argv[8:]))
    else:
        assert sys.argv[2]=='run'
        out=Path(sys.argv[3]).resolve()
        out.mkdir(parents=True,exist_ok=False)
        cases=m.settings()
        cpus=sorted(os.sched_getaffinity(0))[:len(cases)]
        def series(i):
            for case in cases[i::len(cpus)]:worker((cpus[i],out,case))
        with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:
            list(pool.map(series,range(len(cpus))))
