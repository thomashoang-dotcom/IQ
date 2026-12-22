"""Integer range classification with retained dual and primal proof objects.
Derived from IQ v10 common/verifier.classify. Input is only the observable matrix.
"""
from verifier import validate,np,lp,math
from time import perf_counter_ns as ns


def classify(X, saved=None):
    start = ns()
    validate(X)
    n,d = X.shape
    def lower(x):
        a,b=float(x).as_integer_ratio()
        return math.isqrt((a<<64)//b)
    L = np.fromiter((lower(x) for x in X.flat),dtype=np.int64).reshape(X.shape)
    U = L+1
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
    q=np.sqrt(X[ids])
    begin=ns()
    solve=0
    log=[]
    while True:
        todo=np.flatnonzero(~(yes|no))
        if not len(todo): break
        i=todo[len(todo)//2]
        if saved is None:
            t=ns()
            sol=lp(np.r_[np.zeros(d),-1.],
                A_ub=np.c_[q-1.05*np.sqrt(X[i]),np.ones(len(q))],b_ub=np.zeros(len(q)),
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
        assert yes[i] or no[i], "Unresolved range decision. Do not label it."
    assert not np.any(yes&no) and np.all(yes|no)
    assert saved is None or len(log)==len(saved)
    stop=ns()
    return yes,log,dict(rows=n,kept=int(yes.sum()),pivots=len(log),prepare_ns=begin-start,
                        lp_ns=solve,check_update_ns=stop-begin-solve,total_ns=stop-start)
