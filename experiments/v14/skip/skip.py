"""Verified catalog prechecks using only visible features and accepted choices.

Run with Python 3.10+ and NumPy. No optimizer or GPU is required.
"""
from pathlib import Path
from time import perf_counter_ns as clock
from fractions import Fraction
from hashlib import sha256
from statistics import median
import csv, json, argparse, os, resource, platform
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
Q = 1 << 27
S = 1 << 34
T = 1 << 29

def require(cond, label):
    if not cond:
        raise ValueError(label)

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def environment():
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":",1)[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),cpu)
    return dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                system=platform.system(), threads=1, peak_RSS_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def proposal(X, mode):
    """Averaged alternating reflections. Success is merely a proposal."""
    n,d = X.shape
    if d < n: return None
    try:
        right = X.T @ np.linalg.inv(X @ X.T)
    except np.linalg.LinAlgError:
        return None
    target = np.ones((n,1)) if mode == 'rank' else np.ones((n,n)) + np.eye(n)/20
    y = right @ target
    for step in range(1,257):
        a = np.maximum(y, 0.0005)
        z = 2*a - y
        h = z + right @ (target - X @ z)
        if h.min() > 0.00035:
            if not (np.all(np.isfinite(h)) and np.max(h)<16 and np.max(np.abs(right))<16):
                return None
            return step, np.rint(h*S).astype(np.int64), np.rint(right*T).astype(np.int64)
        y += h-a
    return None

def norm_bound(Xfloor, H, scale, target):
    """Enclose Z H/scale minus target using fixed-point outward endpoints.

    Xfloor/Q <= Z <= (Xfloor+1)/Q. Verify the signed 64-bit product
    before evaluating it. Differences and sums after it use Python integers.
    """
    n,d = Xfloor.shape
    require(H.dtype==np.int64 and H.shape[0]==d, "coefficient shape")
    require(-2**45<int(H.min()) and int(H.max())<2**45 and d<2**15, "column safety")
    neg = np.minimum(H,0).sum(axis=0)
    pos = np.maximum(H,0).sum(axis=0)
    require((Q+1)*int((pos-neg).max()) < 2**63, "matrix product safety")
    # Conversion to object yields Python integers; no float residual decisions.
    P = (Xfloor @ H).astype(object)
    require(type(P[0,0]) is int, "arbitrary precision required")
    if target=='rank':
        P[np.diag_indices(n)] -= Q*scale
    else:
        P -= Q*scale
    denom = Q*scale
    lower = P+neg.astype(object)
    upper = P+pos.astype(object)
    if target=='cutoff':
        lower *= 20
        upper *= 20
        lower[np.diag_indices(n)] -= Q*scale
        upper[np.diag_indices(n)] -= Q*scale
        denom *= 20
    return Fraction(int(np.maximum(abs(lower),abs(upper)).sum(1).max()),denom)

def check(X, mode, result):
    require(result is not None, "no numerical proposal")
    count,B,R = result
    n,d = X.shape
    require(mode in ('rank','cutoff') and X.dtype==np.float64 and np.all((0<=X)&(X<=1)), "invalid input")
    require(B.shape==(d,1 if mode=='rank' else n) and R.shape==(d,n) and int(B.min())>0, "candidate")
    floor = (X*Q).astype(np.int64)
    least = Fraction(int(B.min()),S)
    if mode=='rank':
        eta = norm_bound(floor,R,T,'rank')
        rhs = norm_bound(floor,B,S,'constant')
        gain = Fraction(int(np.abs(R).sum(1).max()),T)
    else:
        eta = 40*norm_bound(floor,B,S,'cutoff')
        rhs = eta
        gain = Fraction(int(B.sum(1).max()),S)
    require(eta < 1 and gain*rhs < least*(1-eta), "inconclusive correction")
    return dict(iterations=count,eta=str(eta),minimum=str(least),correction=str(gain*rhs/(1-eta)))

def eligible(X, row, key):
    # Only the listed class of inputs is eligible to use the cache.
    if (row['matrix']!=key or row['opening']!='neutral' or row['volunteered']!=0 or
        row['range_answer']!='All my attribute powers lie between 0.5 and 1.5.'):
        return False
    if not len(row['transcript'])<=14: return False
    remaining = set(range(len(X)))
    edges=[]
    for v in row['transcript']:
        i,j,s = v['i'],v['j'],v['answer']
        if s not in (-1,1) or i not in remaining or j not in remaining: return False
        edges.append((i,j) if s==1 else (j,i))
    while remaining:
        sources = remaining - {j for i,j in edges if i in remaining}
        if not sources: return False
        remaining -= sources
    return True

def preflight():
    eye = np.eye(3)
    for mode in ['rank','cutoff']:
        check(eye,mode,proposal(eye,mode))
        require(proposal(np.ones((3,2)),mode) is None, "rank precondition")
        require(proposal(np.ones((3,3)),mode) is None, "rank deficient")
        try:
            check(eye,mode,proposal(eye*0.1,mode))
        except ValueError:
            continue
        raise ValueError("rejected counterexample expected")

def run(out,repeat):
    preflight()
    index=json.loads((DATA/'index.json').read_text())
    rows=json.loads((DATA/'recorded.json').read_text())
    archived=json.loads((DATA/'archived_outputs.json').read_text())
    require(len(index)==3 and all(len(s)==7 for s in index.values()) and set(rows)==set(archived)=={i for s in index.values() for i in s} and len(rows)==21,'inputs')
    fixtures={}
    for key,cases in index.items():
        with np.load(DATA/(key[:10]+'.npz'),allow_pickle=False) as mat:
            X = mat['X'].copy(order='C')
        require(X.shape==(128,500) and sha256(X.tobytes()).hexdigest()==key, "matrix digest")
        X.setflags(write=False)
        fixtures[key]=X
        for case in cases:
            require(len(rows[case]['transcript'])==14 and rows[case]['returned']==len(X)==archived[case]['returned'] and archived[case]['epsilon']==.05,'archive or budget')
            require(eligible(X,rows[case],key),"invalid transcript")
        for mode in ['rank','cutoff']:
            check(X,mode,proposal(X,mode))
    measurements=[]; details=[]; summaries=[]
    for trial in range(1,repeat+1):
        configs=[('rank','fresh'),('rank','reuse'),('cutoff','fresh'),('cutoff','reuse')]
        step=(trial-1)%len(configs)
        for mode,path in configs[step:]+configs[:step]:
            # Each batch begins with an empty cache. Input hashing and loading
            # were done once above. The key identifies an immutable catalog.
            t0=clock()
            cache={}; local=[]
            for key,cases in index.items():
                for case in cases:
                    t1=clock()
                    X=fixtures[key]
                    build = path=='fresh' or key not in cache
                    if build:
                        proposal_result=proposal(X,mode)
                        t2=clock()
                        cache[key]=check(X,mode,proposal_result)
                        t3=clock()
                        if trial==1 and path=='reuse':
                            details.append(dict(matrix=key,mode=mode,**cache[key]))
                    else:
                        t3=t2=t1
                    require(cache[key] and eligible(X,rows[case],key),"ineligible")
                    result=np.ones(len(X),dtype=np.bool_)
                    t4=clock()
                    local.append(dict(trial=trial,mode=mode,path=path,case=case,matrix=key,built=int(build),
                              search_ns=t2-t1,verify_ns=t3-t2,apply_ns=t4-t3,total_ns=t4-t1,returned=len(result)))
            batch=clock()-t0
            measurements.extend(local)
            total=lambda field:sum(r[field] for r in local)
            summaries.append(dict(trial=trial,mode=mode,path=path,builds=total('built'),batch_ms=batch/1e6,ms_per_interview=batch/21e6,
                            search_ms_per_build=total('search_ns')/total('built')/1e6,verify_ms_per_build=total('verify_ns')/total('built')/1e6,
                            apply_us_per_interview=total('apply_ns')/21e3))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'trials.csv',measurements)
    write_csv(out/'batches.csv',summaries)
    write_csv(out/'certificates.csv',details)
    medians=[]
    for mode,path in [('rank','fresh'),('rank','reuse'),('cutoff','fresh'),('cutoff','reuse')]:
        cells=[r for r in summaries if r['mode']==mode and r['path']==path]
        medians.append(dict(mode=mode,path=path,batches=repeat,**{f:median(r[f] for r in cells) for f in list(cells[0])[3:]}))
    write_csv(out/'medians.csv',medians)
    info=environment()
    info.update(source=sha256(Path(__file__).read_bytes()).hexdigest(),clock='perf_counter_ns',repetitions=repeat)
    (out/'system.json').write_text(json.dumps(info,indent=2)+'\n')
    print((out/'medians.csv').read_text())
    print(info,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('new_skip'))
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    require(args.repeats>=1, "invalid repeats")
    run(args.output,args.repeats)
