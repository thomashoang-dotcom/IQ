"""Five matched plans on fixed four-attribute rental histories."""
from pathlib import Path
import hashlib
import os
import sys
from time import perf_counter_ns as clock

if not __debug__:
    raise RuntimeError("Use Python with assertions enabled.")
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
D = Path(__file__).resolve().parent
E = D.parents[1]
sys.path[:0] = [str(E/"v19/transfer")]
import study
import solve
m, np = solve.m, solve.np
# The archived reporting and transfer modules each import a local measure.py.
assert sys.modules.pop("measure") is m
sys.path.insert(0, str(E/"v19/delivery"))
import delivery as report
assert report.m is not m
sys.modules["measure"] = m
import importlib.util
spec = importlib.util.spec_from_file_location("kernel20", E/"v20/solver/kernel.py")
kernel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)
assert kernel.m is m

ARMS = ("all","screen","single","omit_share","omit")
CITIES = ("dallas","denver")
def sources():
    code = ["v20/bridge/PLAN.md","v20/bridge/measure_bridge.py","v20/solver/kernel.py",
            "v19/transfer/solve.py","v19/transfer/study.py","v18/scale/run.py"]
    return {**m.fingerprints(), **report.sources(),
            **{n:hashlib.sha256((E/n).read_bytes()).hexdigest() for n in code}}

def ordinary(data):
    x,h = solve.validate(data)
    c = m.g.Catalog(x)
    c.order = np.argsort(c.X.mean(1),kind="stable")
    c.pre = np.ones(len(x),bool)
    cx = m.finish_check.Checker(x,c.sky.tolist())
    m.e.branches = m.branches
    try:
        with kernel.use_enclosures():
            r = m.e.measure(c,cx,h,"single")
    finally:
        m.e.branches = m.ORIGINAL
    r.update(cover=c.sky.tolist(), input_sha=solve.digest(data))
    return r

def run_one(data,X,history,arm,ref):
    """Only visible inputs are used for learning, membership and rendering."""
    default = report.select
    def select(X,matrix,request,arm,cache,first):
        if arm in ("all","screen"):
            return default(X,matrix,request,arm,cache,first)
        proof = ordinary(data) if arm=="single" else kernel.solver(data,arm)
        mask = np.zeros(len(X), bool)
        mask[proof["outer"]] = True
        return mask,proof
    report.select = select
    try:
        t0 = clock()
        fit = report.m.fit(X,history,.5,19)
        t1 = clock()
        mask,payload,_,r = report.render(X,fit,"fixture",arm,{},True)
        t2 = clock()
    finally:
        report.select = default
    ids = np.flatnonzero(mask).tolist()
    assert len(ids)==r["rows"] and payload==b"".join(ref[i] for i in ids)
    r.update(arm=arm,ids=ids,fit=fit,fit_ns=t1-t0,select_render_ns=t2-t1,full_ns=t2-t0)
    return r

def generate(out):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    out.mkdir(parents=True,exist_ok=True)
    env = dict(sources=sources(),environment=m.environment(),plans=list(ARMS))
    identity = out/"identity.json"
    if identity.exists():
        import json
        assert json.loads(identity.read_bytes())==env
    else:
        report.m.store(identity,env)
    for city in CITIES:
        for key,(data,_) in study.make(city).items():
            prefix = city+"-"+key[:10]
            X = np.array(data["X"])
            h = [dict(i=a,j=b,answer=1) for a,b in data["answers"]]
            assert X.shape==(1000,4) and len(h)==14
            ref,_ = report.reference(X,report.m.fit(X,h,.5,19),True)
            for rep in range(-1,len(ARMS)):
                path = out/f"{prefix}-{rep}.gz"
                if rep>=0 and path.exists():
                    continue
                k = max(0,rep)
                batch = [run_one(data,X,h,arm,ref) for arm in ARMS[k:]+ARMS[:k]]
                if rep>=0:
                    report.m.store(path,dict(input_sha=solve.digest(data),rep=rep,batch=batch))
                print(prefix,rep,[(r["arm"],r["rows"],round(r["full_ns"]/1e9,3)) for r in batch],flush=True)
