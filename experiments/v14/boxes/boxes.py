"""Small data-free tests of the interval refinement result. Python 3.10+."""
import os
for key in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"]:
    os.environ[key]="1"

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from time import perf_counter
from pathlib import Path
import argparse, csv, json, sys, platform, warnings
import numpy as np
import scipy
from scipy.optimize import linprog, OptimizeWarning

# Exact expressions use integer multiples of 1/S. Signed residuals use 1/(20 S).
S=1<<80
C=F(21,20)
ELOW=sum((F(1, f) for f in (1,1,2,6,24,120,720,5040,40320,362880,3628800)),F(0))
TIES=[(0,1),(1,0),(1,2),(2,1),(3,4),(4,3)]
COMMON=[(1,0),(0,1),(F(1,2),F(1,2)),(F(1,2),0),(0,F(1,2))]
assert_msg="Do not use -O or -OO. Exact verification requires assertions."
if not __debug__: raise RuntimeError(assert_msg)


@lru_cache(maxsize=None)
def enc(x,p):
    """Return lower and upper integers for S*x**p, verifying by powering."""
    x,p=F(x),F(p)
    assert F(1,2)<=p<=F(3,2) and 0<=x<=1
    if not x:return (0,0)
    if x==1:return (S,S)
    a,b=p.numerator,p.denominator
    target=(x.numerator**a * S**b)//(x.denominator**a)
    l,h=0,S
    while l+1<h:
        m=(l+h)//2
        if m**b<=target:l=m
        else:h=m
    assert l**b<=target<h**b
    return l, l if (l**b*x.denominator**a==x.numerator**a*S**b) else h


def column(rows,choices,j,p):
    z=[enc(x[j],p) for x in rows]
    xl,xh=z[-1]
    return ([(20*a-21*xh,20*b-21*xl) for a,b in z]+
            [(20*(z[b][0]-z[a][1]),20*(z[b][1]-z[a][0])) for a,b in choices])


def vector(raw):
    """Round to an unnormalized nonnegative rational vector."""
    v=[max(0,round(float(t)*(10**12))) for t in raw]
    assert sum(v)>0
    return v


def enclosure(cols):
    # LP minimizes maximum row of A v. The column player minimizes.
    A=np.array([[(a+b)/(40*S) for a,b in col] for col in cols]).T
    assert A.shape[1]==4
    m=len(A)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
        res=linprog([0.,0.,0.,0.,1.],A_ub=np.c_[A,-np.ones(m)],b_ub=np.zeros(m),
                    A_eq=[[1.,1.,1.,1.,0.]],b_eq=[1.],bounds=[(0,None)]*4+[(None,None)],
                    method="highs-ds",options={"threads":1,"dual_feasibility_tolerance":1e-9,
                                               "primal_feasibility_tolerance":1e-9})
    if not res.success: raise RuntimeError(res.message)
    v=vector(res.x[:4])
    u=vector(-res.ineqlin.marginals)
    lo=F(min(sum(a*w for (a,b),w in zip(col,u)) for col in cols),20*S*sum(u))
    hi=F(max(sum(col[i][1]*w for col,w in zip(cols,v)) for i in range(m)),20*S*sum(v))
    assert lo<=hi
    return lo,hi


def grid(name,rows,choices,k):
    start=perf_counter()
    cache=[[column(rows,choices,j,F(1,2)+F(t,k)) for t in range(k+1)] for j in (0,1)]
    lo=hi=None
    for i,j in product(range(k),repeat=2):
        L,U=enclosure(cache[0][i:i+2]+cache[1][j:j+2])
        lo=L if lo is None else min(L,lo)
        hi=U if hi is None else min(U,hi)
    # e > sum_{r=0}^{10} 1/r!, hence delta_max >= true delta.
    delta_max=2/(ELOW**2*k*k)
    lower,upper=lo-delta_max,hi+C*delta_max
    decision="excluded" if lower>0 else "witness" if upper<0 else "unresolved"
    result=dict(fixture=name,k=k,lp_count=k*k,R_lower=float(lo),R_upper=float(hi),
                delta_upper=float(delta_max),rho_lower=float(lower),rho_upper=float(upper),
                decision=decision,seconds=perf_counter()-start)
    return result


def exact_sharpness(k,rows):
    # Center endpoints p=1-t,1+t. Mixture weights are proportional to 1 and 2**t.
    # f(.5)=.5 algebraically. The remaining condition is membership of row 6.
    t=F(1,2*k)
    assert rows[-1]==(F(4,5),F(16,105)-t*t/20)
    # f(x)= [2**(-t) x**(1-t) + x**(1+t)] / (2**(-t) + 1).
    # Compute a 2*k-th root enclosure for 2**(-t).
    a,b=enc(F(1,2),1+t)
    a,b=2*a,2*b
    L=sum(a*enc(z,1-t)[0]+S*enc(z,1+t)[0] for z in rows[-1])
    # Multiplication by 1/2 for equal feature weights cancels the best utility 1/2.
    slack=F(21*L,20*S*(b+S))-1
    assert slack>0
    # Independent global rho bounds, derived in README. The tie forces R>=0.
    assert max((a+b)/2 for a,b in rows)==F(1,2)
    return dict(k=k,lp_count=k*k,t=float(t),mixture_c_sum_lower_minus_one=float(slack),
                exact_R=0,exact_relaxation_residual=0,
                pure_residual_lower=float(C*t*t/600),pure_residual_upper=float(C*t*t/40),
                lower_div_width_squared=float(C/2400),upper_div_width_squared=float(C/160))


def check_all():
    out=[]; sharp=[]
    for name,rows,choices in [
        ("six_ties",COMMON+[(F(9,10),F(1,25))],TIES),
        ("three_keep",COMMON[:2]+[(F(13,20),F(13,20))],[(0,1)]),
        ("three_drop",COMMON[:2]+[(F(4,25),F(4,25))],[(0,1)])]:
        for k in (1,2,4,8,16,32) if choices==TIES else (1,2,4,8):
            row=grid(name,rows,choices,k)
            out.append(row)
            if name=="three_keep":
                # At p=.5, w=(.55,.45) the candidate wins with positive margin.
                assert row['decision']!="excluded"
            else:assert row['decision']!="witness"
        assert row['decision']==("witness" if name=="three_keep" else "excluded")
    for k in (1,3,5,9,17):
        t=F(1,2*k)
        rows=COMMON+[(F(4,5),F(16,105)-t*t/20)]
        row=grid("moving_candidate",rows,TIES,k)
        sharp.append(exact_sharpness(k,rows))
        assert row['R_lower']<=0<=row['R_upper'] and row['decision']=="unresolved"
        out.append(row)
    return out,sharp


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("rerun"))
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    # Preflight, outside all reported timings.
    warm=grid("preflight",COMMON[:2]+[(F(4,25),F(4,25))],[(0,1)],2)
    assert warm['decision']=='excluded'
    out,sharp=check_all()
    for label,rows in [('grid',out),('sharpness',sharp)]:
        p=args.output/(label+'.csv')
        temp=p.with_suffix('.tmp')
        with temp.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        temp.replace(p)
    cpu='unknown'
    if Path('/proc/cpuinfo').exists():
        cpu=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu)
    meta=dict(python=platform.python_version(),machine=platform.machine(),cpu=cpu,platform=platform.platform(),
              numpy=np.__version__,scipy=scipy.__version__,solver="highs-ds",threads=1,
              grid_lps=sum(r['lp_count'] for r in out),warmup_lps=4,
              seconds=sum(r['seconds'] for r in out),fixtures=len(out))
    (args.output/'environment.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
    for r in out:print(r['fixture'],r['k'],f"{r['R_lower']:.9g}",r['decision'])


if __name__=="__main__":main()
