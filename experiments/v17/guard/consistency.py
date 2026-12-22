"""Small, replayable consistency screen for the IQ interview. No access to the simulator."""
from collections import defaultdict
from fractions import Fraction as F
import math
import numpy as np

def strict_cycle(spec):
    # An edge a -> b means a ranks at least as high as b. A path b -> a
    # closes a cycle. At most 28 endpoints are present, regardless of n.
    edges=defaultdict(set)
    for a,b in spec['cuts']: edges[a].add(b)
    for a,b in spec['strict']:
        todo=[b]; seen=set()
        while todo:
            node=todo.pop()
            if node==a:return True
            if node in seen:continue
            seen.add(node);todo.extend(edges[node]-seen)
    return False

def enclose(terms):
    """Independent outward dyadic range test on [.5,1.5]. Check strict positivity."""
    Q=1<<96
    def root(x,p):
        a,b=float(x).as_integer_ratio()
        t=math.isqrt((Q*Q*a**p)//b**p)
        return t,t+int(t*t*b**p!=Q*Q*a**p)
    active=[(x,z) for x,z in terms.items() if z and x>0]
    if not active:return False
    stack=[([root(x,1) for x,z in active],[root(x,3) for x,z in active],0)]
    while stack:
        L,H,d=stack.pop()
        if sum(z*(h[0] if z>0 else l[1]) for (x,z),l,h in zip(active,L,H))>0:continue
        if d>=24:return False
        mid=[(math.isqrt(a*c),math.isqrt(b*d1)+1) for (a,b),(c,d1) in zip(L,H)]
        stack.extend(((L,mid,d+1),(mid,H,d+1)))
    return True

def valid_dual(X,cuts,lam,v,independent=False):
    if len(cuts)!=len(lam) or not lam or not all(type(z) is int and 0<=z<=v.M for z in lam) or not sum(lam):return False
    for col in X.T:
        terms=defaultdict(int)
        for (win,lose),q in zip(cuts,lam):
            terms[col[lose]]+=q
            terms[col[win]]-=q
        if not v.positive(terms,1) or (independent and not enclose(terms)):return False
    return True

def propose_dual(X,cuts,v):
    if not cuts:return None
    w,l=np.asarray(cuts).T
    p=np.linspace(.5,1.5,17)
    mat=(X[l,:,None]**p-X[w,:,None]**p).reshape(len(cuts),-1)
    k=len(cuts)
    z=v.lp(np.r_[np.zeros(k),-1.],A_ub=np.c_[-mat.T,np.ones(mat.shape[1])],
           b_ub=np.zeros(mat.shape[1]),A_eq=np.r_[np.ones(k),0.][None,:],
           b_eq=[1.],bounds=[(0,None)]*k+[(None,None)])
    if not z.success or not np.isfinite(z.x).all() or z.x[-1]<1e-8:return None
    lam=[max(0,round(t*v.M)) for t in z.x[:-1]]
    return lam if valid_dual(X,cuts,lam,v) else None

def valid_unit(X,spec,mass):
    if len(mass)!=X.shape[1] or any(type(w) is not int or w<0 for w in mass) or sum(mass)==0:return False
    def gap(i,j):
        return sum(w*(F(float(a))-F(float(b))) for a,b,w in zip(X[i],X[j],mass) if w)
    return all(gap(i,j)>=0 for i,j in spec['cuts']) and all(gap(i,j)>0 for i,j in spec['strict'])

def propose_unit(X,spec,v):
    if not spec['cuts']:return [1]*X.shape[1]
    a,b=np.array(spec['cuts']).T
    d=X.shape[1]
    # First seek a strict interior point. Ties may require zero margin.
    for margin in (np.ones(len(a)),np.array([int(edge in spec['strict']) for edge in spec['cuts']])):
        res=v.lp(np.r_[np.zeros(d),-1.],A_ub=np.c_[X[b]-X[a],margin],
                 b_ub=np.zeros(len(a)),A_eq=np.r_[np.ones(d),0.][None,:],b_eq=[1.],
                 bounds=[(0,None)]*d+[(0,1)])
        if res.success and np.isfinite(res.x).all():
            m=[max(0,round(t*(1<<42))) for t in res.x[:-1]]
            if valid_unit(X,spec,m):return m
    return None

def check(X,spec,v,saved=None):
    cyc=strict_cycle(spec)
    dom=any(np.all(X[a]<=X[b]) for a,b in spec['strict'])
    if cyc: result=['inconsistent','strict-cycle',[]]
    elif dom:result=['inconsistent','monotonicity',[]]
    elif saved is not None:
        status,kind,w=saved
        ok=(status=='undecided' and kind=='none' and w==[]) or (
            status=='compatible' and kind=='unit' and valid_unit(X,spec,w)) or (
            status=='inconsistent' and kind=='dual' and valid_dual(X,spec['cuts'],w,v))
        if not ok:raise ValueError('Invalid consistency evidence')
        result=saved
    else:
        result=['undecided','none',[]]
        try:
            coeff=propose_dual(X,spec['cuts'],v)
            if coeff is not None:result=['inconsistent','dual',coeff]
            else:
                m=propose_unit(X,spec,v)
                if m is not None:result=['compatible','unit',m]
        except (ValueError,RuntimeError,ArithmeticError):
            pass
    if saved is not None and saved!=result:raise ValueError('Record does not match supplied answers')
    return result
