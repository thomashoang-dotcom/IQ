"""Checked common transcript verifier. No evaluator, fitter, or query policy in this module.
The only supported exponent interval is [1/2, 3/2]. Adapted from the supplied IQ v7
independent_check.py and IQ v7 Proof Reuse Audit replay.py.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import math
from fractions import Fraction
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

M = 2**56
Q = 2**72
PIVOTS = 12
GRID = np.linspace(0.5,1.5,9)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def ratio(eps):
    c = 1 + Fraction(str(eps))
    require(c > 1 and c.numerator<=110, "unsupported epsilon")
    return c.numerator, c.denominator

def lp(*args,**kwargs):
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        return linprog(*args, **kwargs,method="highs",options={"threads":1})

def validate(X):
    require(X.ndim==2 and X.dtype==np.float64 and np.isfinite(X).all()
            and X.min()>=0 and X.max()<=1, "expected binary64 benefits in [0,1]")

def classify(X, eps=0.05):
    """Exact range mask by the endpoint reduction. Fail on any unresolved row.
    No transcripts. Integer dual exclusions and primal witnesses only.
    """
    validate(X)
    b,a=ratio(eps)
    n,d=X.shape
    def lower(x):
        num,den = float(x).as_integer_ratio()
        return math.isqrt((num << 64)//den)
    L=np.fromiter((lower(x) for x in X.flat),dtype=np.int64).reshape(X.shape)
    U=L+1
    def masses(x):
        m=np.maximum(0.,x)
        require(np.isfinite(m).all() and m.sum()>0, "invalid masses")
        v=np.floor(m/m.sum()*(1<<24)).astype(np.int64)
        # 110 * (2^32+1) * (2^24+1) < 2^63
        require(0<int(v.sum())<=2**24+1, "unsafe integer range")
        return v
    yes=(b*L >= a*U.max(axis=0)).any(axis=1)
    no=np.zeros(n,dtype=bool)
    keep=[]
    for k in np.argsort(-X.sum(axis=1),kind='stable'):
        if not keep or not (X[keep]>=X[k]).all(axis=1).any():
            keep.append(k)
    ids=np.array(keep)
    for idx in ids:
        no |= (a*L[idx] > b*U).all(axis=1)
    q=np.sqrt(X[ids])
    count=0
    while True:
        todo=np.flatnonzero(~(yes|no))
        if not len(todo):
            break
        i=todo[len(todo)//2]
        result=lp(np.r_[np.zeros(d),-1.],
            A_ub=np.c_[q-(b/a)*np.sqrt(X[i]),np.ones(len(q))], b_ub=np.zeros(len(q)),
            A_eq=np.r_[np.ones(d),0.][None,:], b_eq=[1.],
            bounds=[(0,None)]*d+[(None,None)])
        require(result.success,"range solver did not propose weights")
        count+=1
        w=masses(result.x[:-1])
        pi=masses(-result.ineqlin.marginals)
        yes |= (b*(L@w) >= a*(U@w).max())
        no |= (a*(pi@L[ids]) > (b*pi.sum())*U).all(axis=1)
        require(yes[i] or no[i],f"inconclusive range certificate on row {i}")
    require(not np.any(yes&no) and np.all(yes|no),"unclassified/conflicting rows")
    return yes,count

def weak(answers,n):
    cuts=[]
    for h in answers:
        i,j,z=h['i'],h['j'],h['answer']
        require(0<=i<n and 0<=j<n and i!=j and z in (-1,0,1),"bad answer")
        if z==1: cuts.append((i,j))
        if z==-1: cuts.append((j,i))
        # An answer coded 0 may be a tolerance tie. Conservatively ignore it.
    return cuts

def proposals(X,mask):
    rows=np.arange(len(X))
    mean=X.mean(axis=1)
    pivots=rows[mask][np.argsort(mean[mask],kind='stable')[:PIVOTS]]
    rivals=list(np.argsort(-mean,kind='stable')[:8])
    for col in X.T:
        rivals.extend(np.lexsort((rows,-mean,-col))[:4])
    return pivots, np.unique(rivals)

def root_bounds(x):
    p,q=float(x).as_integer_ratio()
    for power in (1,3):
        v=math.isqrt((p**power*Q**2)//q**power)
        yield v,v+1

def positive(terms,a):
    """For signed integer coefficients in units of 1/(a*M), prove an entire
    coordinate's residual exceeds 10^-12 via outward dyadic bounds."""
    active=[(x,z) for x,z in terms.items() if x>0 and z]
    if not active: return False
    weights=[z for x,z in active]
    lo,hi=zip(*(tuple(root_bounds(x)) for x,z in active))
    pos=sum(max(0,z) for z in weights)
    def bound(pairs):
        total=sum(z*(l if z>0 else u) for z,(l,u) in zip(weights,pairs))
        return total*10**12-a*M*Q
    # For x in (0,1], d^2/dp^2 x^p <= 16/e^2 < 4. Only positive
    # coefficients can lose lower margin below their endpoint chord.
    stack=[(lo,hi,bound(lo),bound(hi),0)]
    while stack:
        left,right,l,r,depth=stack.pop()
        low=min(l,r)
        if low<=0: return False
        if low*(2*4**depth)>pos*Q*10**12: continue
        if depth>=9: return False
        mid=[(math.isqrt(t*v),math.isqrt(u*w)+1) for (t,u),(v,w) in zip(left,right)]
        m=bound(mid)
        stack.extend([(left,mid,l,m,depth+1),(mid,right,m,r,depth+1)])
    return True

def quantize(sol,rivals):
    if not sol.success or not np.isfinite(sol.x).all() or sol.x[-1]<=0:
        return None
    mix=np.maximum(0.,sol.x[:len(rivals)])
    if mix.sum()<=0: return None
    pi=[round(float(t)*M) for t in mix/mix.sum()]
    pi[np.argmax(mix)]+=M-sum(pi)
    if min(pi)<0: return None
    dual=[max(0,round(float(t)*M)) for t in sol.x[len(rivals):-1]]
    return [(int(i),p) for i,p in zip(rivals,pi) if p],dual

def coefficients(X,mixture,cuts,dual,a):
    require(len(dual)==len(cuts) and all(type(z) is int and z>=0 for z in dual),"bad lambda")
    require(all(0<=i<len(X) and type(p) is int and p>0 for i,p in mixture)
            and sum(p for i,p in mixture)==M,"bad pi")
    support=[(i,a*p) for i,p in mixture]
    for (i,j),v in zip(cuts,dual):
        if v: support.extend([(i,-a*v),(j,a*v)])
    for col in X.T:
        terms={}
        for i,z in support:
            x=col[i]
            terms[x]=terms.get(x,0)+z
        yield terms

def accepted(terms,z,b,a):
    return positive({**terms,z:terms.get(z,0)-b*M},a)

def verify(X,mask,answers,transfer=True,eps=0.05):
    """Map resident matrix, exact range mask and transcript to outer mask and proofs.
    Run one LP for each fixed pivot, including pivots removed by earlier transfers.
    Values 0 in answers impose no constraints. No model-derived bounds are used.
    """
    validate(X)
    require(mask.dtype==bool and mask.shape==(len(X),),"bad mask")
    b,a=ratio(eps)
    cuts=weak(answers,len(X))
    pivots,rivals=proposals(X,mask)
    def lift(ids):
        return np.power(X[ids,:,None], GRID).reshape(len(ids),X.shape[1]*len(GRID))
    lhs=lift(rivals)
    if cuts:
        i,j=np.array(cuts).T
        lhs=np.vstack((lhs,lift(j)-lift(i)))
    m,cols=lhs.shape
    A=np.c_[-lhs.T,np.ones(cols)]
    simplex=np.r_[np.ones(len(rivals)),np.zeros(len(cuts)+1)][None,:]
    obj=np.r_[np.zeros(m),-1.]
    levels=[np.unique(col) for col in X.T] if transfer else None
    out=mask.copy()
    certs=[]
    for pivot,h in zip(pivots,lift(pivots)):
        sol=lp(obj,A_ub=A,b_ub=-(b/a)*h,A_eq=simplex,b_eq=[1.],
               bounds=[(0,None)]*m+[(None,None)])
        proposal=quantize(sol,rivals)
        if proposal is None: continue
        mix,dual=proposal
        terms=list(coefficients(X,mix,cuts,dual,a))
        if not all(accepted(t,x,b,a) for t,x in zip(terms,X[pivot])): continue
        limits=X[pivot].copy()
        if transfer:
            for j,(t,values) in enumerate(zip(terms,levels)):
                lo=int(values.searchsorted(limits[j])); hi=len(values)
                while hi>lo+1:
                    mid=(lo+hi)//2
                    if accepted(t,values[mid],b,a): lo=mid
                    else: hi=mid
                limits[j]=values[lo]
            out &= ~(X<=limits).all(axis=1)
        else:
            out[pivot]=False
        certs.append(dict(pivot=int(pivot),mixture=mix,dual=dual,limits=[x.hex() for x in limits]))
    return out,certs

def replay(X,mask,answers,certs,transfer=True,eps=0.05):
    """Recheck every saved ceiling, including the pivot, without solving any LP."""
    validate(X)
    b,a=ratio(eps)
    cuts=weak(answers,len(X))
    out=mask.copy()
    for p in certs:
        t=p['pivot']
        limits=np.array([float.fromhex(x) for x in p['limits']])
        require(mask[t] and limits.shape==(X.shape[1],) and np.all((X[t]<=limits)&(limits<=1)),"bad limits")
        terms=coefficients(X,p['mixture'],cuts,p['dual'],a)
        require(all(accepted(tj,z,b,a) for tj,z in zip(terms,limits)),"uncertified ceiling")
        if transfer: out &= ~(X<=limits).all(axis=1)
        else: out[t]=False
    return out
