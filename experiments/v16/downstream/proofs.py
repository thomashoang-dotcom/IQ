"""Integer range classification with retained dual and primal proof objects.
Adapted from IQ v14 batch/ranges.py for two lower endpoints and retained uncertainty.
"""
from verifier import validate,np,lp,math
from time import perf_counter_ns as ns


def classify(X, lo, saved=None):
    assert lo in (.5,1.)
    start = ns()
    validate(X)
    n,d = X.shape
    def endpoints(x):
        a,b=float(x).as_integer_ratio()
        if lo==.5:
            v=math.isqrt((a<<64)//b)
            exact=(v*v*b==(a<<64))
        else:
            v=(a<<32)//b
            exact=(v*b==(a<<32))
        return v, v+int(not exact)
    L,U=np.array([endpoints(x) for x in X.flat],dtype=np.int64).T.reshape(2,n,d)
    pending=np.zeros(n,dtype=bool)
    def masses(x):
        m=np.maximum(x,0.)
        assert np.isfinite(m).all() and m.sum()>0
        return np.floor(m/m.sum()*(1<<24)).astype(np.int64)
    yes=(21*L >= 20*U.max(axis=0)).any(axis=1)
    no=np.zeros(n,dtype=bool)
    keep=[]
    # A missing representative is acceptable for a proposal. All checks use all rivals.
    for k in np.argsort(-X.sum(axis=1),kind='stable'):
        if not keep or not (X[keep]>=X[k]).all(axis=1).any():
            keep.append(k)
    ids=np.array(keep)
    for i in ids:
        no |= (20*L[i] > 21*U).all(axis=1)
    q=X[ids]**lo
    begin=ns()
    solve=0
    log=[]
    while True:
        todo=np.flatnonzero(~(yes|no|pending))
        if not len(todo): break
        i=todo[len(todo)//2]
        if saved is None:
            t=ns()
            sol=lp(np.r_[np.zeros(d),-1.],
                A_ub=np.c_[q-1.05*X[i]**lo,np.ones(len(q))],b_ub=np.zeros(len(q)),
                A_eq=np.r_[np.ones(d),0.][None,:],b_eq=[1.],bounds=[(0,None)]*d+[(None,None)])
            assert sol.success
            w=masses(sol.x[:-1])
            pi=masses(-sol.ineqlin.marginals)
            solve+=ns()-t
            sparse=[[int(k),int(pi[k])] for k in np.flatnonzero(pi)]
        else:
            pivot,w,sparse=saved[len(log)]
            assert i==pivot and len(w)==d
            assert all(type(m) is int and m>=0 for m in w)
            w=np.array(w,dtype=np.int64)
            pi=np.zeros(len(ids),dtype=np.int64)
            for k,v in sparse:
                assert type(v) is int and v>0 and 0<=k<len(ids) and not pi[k]
                pi[k]=v
        # The largest possible product is 21(2^24+1)(2^32+1) < 2^63.
        assert 0<sum(map(int,w))<=2**24+1 and 0<sum(map(int,pi))<=2**24+1
        yes |= (21*(L@w) >= 20*(U@w).max())
        no |= (20*(pi@L[ids]) > 21*pi.sum()*U).all(axis=1)
        log.append([int(i),w.tolist(),sparse])
        pending[i]=not (yes[i] or no[i])
    assert not np.any(yes&no) and np.all(yes|no|pending)
    assert saved is None or len(log)==len(saved)
    stop=ns()
    return ~no,log,dict(rows=n,kept=int((~no).sum()),unresolved=int((~(yes|no)).sum()),pivots=len(log),prepare_ns=begin-start,
                        lp_ns=solve,check_update_ns=stop-begin-solve,total_ns=stop-start)

from verifier import M,Q,weak,coefficients,quantize

def root_bounds(x,lo):
    p,q=float(x).as_integer_ratio()
    for power in (int(2*lo),3):
        v=math.isqrt((p**power*Q**2)//q**power)
        yield v,v+int(v*v*q**power!=p**power*Q**2)

def positive(terms,a,lower):
    """For signed integer coefficients in units of 1/(a*M), prove an entire
    coordinate's residual exceeds 10^-12 via outward dyadic bounds."""
    active=[(x,z) for x,z in terms.items() if x>0 and z]
    if not active: return False
    weights=[z for x,z in active]
    lo,hi=zip(*(tuple(root_bounds(x,lower)) for x,z in active))
    pos=sum(max(0,z) for z in weights)
    def bound(pairs):
        total=sum(z*(l if z>0 else u) for z,(l,u) in zip(weights,pairs))
        return total*10**12-a*M*Q
    # For x in (0,1], d^2/dp^2 x^p <= 16/e^2 < 4. Only positive
    # coefficients can lose lower margin below their endpoint chord.
    stack=[(lo,hi,bound(lo),bound(hi),int(lower==1.))]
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

def propose(X,mask,history,lower,limit=12):
    GRID=np.linspace(lower,1.5,9)
    def accepted(t,z,b,a):return positive({**t,z:t.get(z,0)-b*M},a,lower)
    validate(X)
    assert lower in (.5,1.)
    assert mask.dtype==bool and mask.shape==(len(X),)
    cuts=weak(history,len(X))
    rows=np.arange(len(X)); mean=X.mean(1)
    order=rows[mask][np.argsort(mean[mask],kind='stable')]
    rivals=list(np.argsort(-mean,kind='stable')[:8])
    for col in X.T:
        rivals.extend(np.lexsort((rows,-mean,-col))[:4])
    rivals=np.unique(rivals)
    def lift(ids):
        return np.power(X[ids,:,None],GRID).reshape(len(ids),-1)
    R=lift(rivals)
    if cuts:
        i,j=np.array(cuts).T
        diffs=lift(j)-lift(i)
    else:
        diffs=np.empty((0,R.shape[1]))
    L=len(rivals)
    m=L+len(cuts)
    simplex=np.r_[np.ones(L),np.zeros(len(cuts)+1)][None,:]
    obj=np.r_[np.zeros(m),-1.]
    def matrix(rl):
        lhs=np.vstack((rl,diffs))
        return np.c_[-lhs.T,np.ones(lhs.shape[1])]
    A=matrix(R)
    levels=[np.unique(col) for col in X.T]
    out=mask.copy(); support=rivals; proofs=[]; pivots=[]
    for pivot in order:
        if not out[pivot]: continue
        pivots.append(int(pivot))
        sol=lp(obj,A_ub=A,b_ub=-1.05*lift([pivot])[0],A_eq=simplex,b_eq=[1.],
               bounds=[(0,None)]*m+[(None,None)])
        proposal=quantize(sol,support)
        if proposal is not None:
            mix,dual=proposal
            terms=list(coefficients(X,mix,cuts,dual,20))
            if all(accepted(t,x,21,20) for t,x in zip(terms,X[pivot])):
                limits=X[pivot].copy()
                for j,(t,vals) in enumerate(zip(terms,levels)):
                    lo=int(vals.searchsorted(limits[j]))
                    hi=len(vals)
                    while hi>lo+1:
                        mid=(lo+hi)//2
                        if accepted(t,vals[mid],21,20):lo=mid
                        else:hi=mid
                    limits[j]=vals[lo]
                out &= ~(X<=limits).all(axis=1)
                assert not out[pivot]
                proofs.append(dict(step=len(pivots),pivot=int(pivot),mixture=mix,dual=dual,
                                  limits=[x.hex() for x in limits]))
        if len(pivots)==limit:break
    return out,dict(pivots=pivots,proofs=proofs)

def replay(X,mask,history,lower,record):
    """Check every recorded deletion without rerunning search or an LP."""
    assert lower in (.5,1.)
    cuts=weak(history,len(X))
    live=mask.copy()
    order=iter(np.flatnonzero(mask)[np.argsort(X[mask].mean(1),kind='stable')])
    assert len(record['pivots'])==12
    steps={p['step']:p for p in record['proofs']}
    assert len(steps)==len(record['proofs']) and all(1<=t<=12 for t in steps)
    for t,k in enumerate(record['pivots'],1):
        assert k==next(q for q in order if live[q])
        if t not in steps:continue
        p=steps[t]
        assert p['pivot']==k
        z=np.array([float.fromhex(s) for s in p['limits']])
        assert z.shape==X[k].shape and np.all((X[k]<=z)&(z<=1))
        for g,x in zip(coefficients(X,p['mixture'],cuts,p['dual'],20),z):
            assert positive({**g,x:g.get(x,0)-21*M},20,lower)
        live &= ~(X<=z).all(axis=1)
        assert not live[k]
    return live
