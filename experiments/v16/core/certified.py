"""v17 public range and response interface. Positive powers in [.5,1.5], c=21/20.

The v17 consistency guard is at v17/guard. This version supersedes the rental range checkers in the historical v14 copies.
Search for proposals uses floats. Integer inequalities alone change a status.
"""
import sys,math
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v14'/'batch'))
import verifier as v
from verifier import np
if not __debug__: raise RuntimeError('Run with assertions enabled.')
def interval(x,bits=32):
    a,b=float(x).as_integer_ratio()
    n=a<<(2*bits)
    s=math.isqrt(n//b)
    return s,s+int(s*s*b!=n)
def bounds(X,bits):
    pairs=np.array([interval(x,bits) for x in X.flat],dtype=np.int64 if bits==32 else object)
    return tuple(pairs[:,i].reshape(X.shape) for i in (0,1))
def mass(z):
    t=np.maximum(z,0.)
    if not np.isfinite(t).all() or not 0<t.sum()<np.inf:return None
    return np.floor((t/t.sum())*(1<<24)).astype(np.int64)
def valid(q):
    return all(type(z) is int and z>=0 for z in q) and 0<sum(q)<=2**24+1
def classify(X,saved=None,solver=None):
    """Return outer mask, witnessed mask, ledger. Unknown = outer & ~witnessed."""
    v.validate(X)
    n,d=X.shape
    if not n or not d:raise ValueError('Empty catalog')
    L,U=bounds(X,32)
    yes=(21*L>=20*U.max(axis=0)).any(1)
    no=np.zeros(n,bool)
    deferred=no.copy()
    ids=[]
    for i in np.argsort(-X.sum(1),kind='stable'):
        if not ids or not (X[ids]>=X[i]).all(axis=1).any():ids.append(i)
    ids=np.asarray(ids)
    for i in ids:no |= (20*L[i]>21*U).all(1)
    rivals=np.sqrt(X[ids])
    log=[];fine=None
    while True:
        todo=np.flatnonzero(~(yes|no|deferred))
        if not len(todo):break
        i=int(todo[len(todo)//2])
        if saved is None:
            fn=solver or v.lp
            try:
                sol=fn(np.r_[np.zeros(d),-1.],
                       A_ub=np.c_[rivals-1.05*np.sqrt(X[i]),np.ones(len(ids))],b_ub=np.zeros(len(ids)),
                       A_eq=np.r_[np.ones(d),0.][None,:],b_eq=[1.],bounds=[(0,None)]*d+[(None,None)])
                w=mass(sol.x[:-1]) if sol.success else None
                pi=mass(-sol.ineqlin.marginals) if sol.success else None
            except (ArithmeticError,ValueError,RuntimeError):
                w=pi=None
            if w is None or pi is None or not valid(w.tolist()) or not valid(pi.tolist()):
                log.append([i,None,None]);deferred[i]=True;continue
            sparse=[[int(k),int(pi[k])] for k in np.flatnonzero(pi)]
        else:
            pivot,sw,sparse=saved[len(log)]
            assert type(pivot) is int and pivot==i
            if sw is None:
                assert sparse is None
                log.append([i,None,None]);deferred[i]=True;continue
            assert len(sw)==d and valid(sw)
            w=np.asarray(sw,dtype=np.int64)
            pi=np.zeros(len(ids),dtype=np.int64)
            for k,u in sparse:
                assert type(k) is int and 0<=k<len(ids) and type(u) is int and 0<u<=2**24+1 and pi[k]==0
                pi[k]=u
            assert valid(pi.tolist())
        log.append([i,w.tolist(),sparse])
        # 21(2^24+1)(2^32+1) < 2^63.
        yes |= 21*(L@w)>=20*(U@w).max()
        no |= (20*(pi@L[ids])>21*int(pi.sum())*U).all(1)
        if not (yes[i] or no[i]):
            if fine is None:fine=bounds(X,96)
            lo,up=fine
            ww=w.tolist();pp=pi.tolist()
            yes[i]=21*(lo[i]@ww)>=20*(up@ww).max()
            no[i]=bool((20*(pp@lo[ids])>21*sum(pp)*up[i]).all())
            deferred[i]=True
    assert not np.any(yes&no)
    assert saved is None or len(log)==len(saved)
    return ~no,yes,log

def parse(events,n):
    """Each event (i,j,kind) consumes one turn. First ID wins weak/strict events.
    Exact tie contributes both directions. A near tie is conservatively omitted.
    Numeric votes are never silently converted to equality.
    """
    if len(events)>14:raise ValueError('One range plus up to fourteen comparisons')
    weak=[];strict=[];skipped=[]
    for a,b,kind in events:
        if a==b or not(0<=a<n and 0<=b<n):raise ValueError('Bad pair')
        if kind in ('weak','strict','tie'):weak.append((a,b))
        elif kind in ('abstain','near'):skipped.append((a,b,kind))
        else:raise ValueError('Specify response semantics')
        if kind=='tie':weak.append((b,a))
        if kind=='strict':strict.append((a,b))
    return dict(cuts=weak,strict=strict,omitted=skipped,turns=1+len(events))
sys.path.insert(0,str(ROOT/'v17'/'guard'))
import consistency

def filter_catalog(X,events,record=None,*,hypothetical=False,trusted=True):
    """Return an outer mask and replay ledger on the default range.
    With untrusted features or range, no pruning is safe. For an ordinary
    interview, use answer cuts only after a compatible profile is checked.
    In a hypothetical branch only a proof of conflict can discard the branch.
    Near and abstain contribute no constraints to this interface.
    """
    spec=parse(events,len(X))
    if not trusted:
        info=dict(status='untrusted',turns=spec['turns'],action='keep-all')
        if record is not None and info!=record:raise ValueError('Wrong replay mode')
        return np.ones(len(X),dtype=bool),info
    v.validate(X)
    proof=consistency.check(X,spec,v,None if record is None else record['consistency'])
    status=proof[0]
    info=dict(consistency=proof,status=status,turns=spec['turns'],hypothetical=hypothetical,
              events=[[int(a),int(b),k] for a,b,k in events])
    if status=='inconsistent' and hypothetical:
        info['action']='drop-branch'
        out=np.zeros(len(X),dtype=bool)
    else:
        mask,seen,log=classify(X,None if record is None else record['range'])
        info.update(range=log,range_unknown=np.flatnonzero(mask&~seen).tolist())
        if status!='compatible' or not spec['cuts']:
            info.update(action='range-only',proofs=[])
            out=mask.copy()
        else:
            h=[dict(i=i,j=j,answer=1) for i,j in spec['cuts']]
            if record is None:out,proofs=v.verify(X,mask,h)
            else:
                proofs=record['proofs']
                out=v.replay(X,mask,h,proofs)
            info.update(action='apply',proofs=proofs)
    if record is not None and info!=record:raise ValueError('Transcript or mode changed')
    return out,info

def witness_ok(values,events,near=Fraction(1,10**12)):
    """Exact arithmetic check for an already proven vector of scores."""
    parse(events,len(values))
    for i,j,kind in events:
        gap=Fraction(values[i])-Fraction(values[j])
        if (kind=='strict' and gap<=0) or (kind=='weak' and gap<0) or (kind=='tie' and gap!=0) or (kind=='near' and abs(gap)>near):
            return False
    return True
