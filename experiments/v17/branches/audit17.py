"""Independent interval replay of branch ledgers. No optimizer runs."""
from search17 import v,pairlist,DEADLINES
from collections import defaultdict
from functools import lru_cache
from finish_check import positive as chord

@lru_cache(maxsize=300000)
def verify_sign(terms):
    # Monotonicity of each term, 112 fractional bits. This differs from
    # both the online 72-bit chord test and the online ceiling check.
    v.check.check_column(dict(terms))

def check_conflict(X,h,lam):
    assert len(h)==len(lam) and all(type(w) is int and w>=0 for w in lam) and sum(lam)>0
    for col in zip(*X):
        terms=defaultdict(int)
        for (win,loss),w in zip(pairlist(h),lam):
            terms[col[loss]]+=w
            terms[col[win]]-=w
        verify_sign(tuple(sorted((a,b) for a,b in terms.items() if b)))

@lru_cache(maxsize=100000)
def verify_ceiling_sign(terms):
    # Reflection under a chord for the row proofs. Independent of the
    # monotonic interval procedure used to discover these ceilings.
    z=[(x,w) for x,w in terms if x and w]
    def endpoint(power):
        vls=[v.check.floor_power(x,power,112) for x,_ in z]
        return [(a,a+1) for a in vls]
    try:chord([w for x,w in z],endpoint(1),endpoint(3),24)
    except AssertionError:verify_sign(terms)

def check_ceiling(X,h,cut,pi,lam):
    assert len(cut)==4 and all(type(i) is int and 0<=i<len(X) for i in cut)
    assert len(lam)==len(h) and all(type(l) is int and l>=0 for l in lam)
    t=tuple(X[i][j] for j,i in enumerate(cut))
    for j,y in enumerate(t):
        terms=defaultdict(int)
        terms[y]-=21*sum(pi.values())
        for i,m in pi.items():terms[X[i][j]]+=20*m
        for (win,loss),m in zip(pairlist(h),lam):
            terms[X[win][j]]-=20*m
            terms[X[loss][j]]+=20*m
        verify_ceiling_sign(tuple(sorted((a,b) for a,b in terms.items() if b)))
    return t

def replay(X,V,cx,prior,bs,r):
    assert bs and len(bs)==len(r['conflict'])
    assert 0<=r['screen']<=r['first']<=r['seconds']
    live=[set(prior) for _ in bs]
    signed=[set(pairlist(g)) for g in bs]
    seen=set()
    checkpoints={}
    def checkpoint(time):
        for t in DEADLINES:
            if t<time and t not in checkpoints:checkpoints[t]=(set.union(*live),seen.copy())
    checkpoint(r['screen'])
    for b,lam in enumerate(r['conflict']):
        if lam is not None:
            check_conflict(X,bs[b],lam)
            live[b].clear()
    last=r['screen']
    transferred=0
    for t,b,x,kind,*data in r['ops']:
        assert 0<=b<len(bs) and x in live[b] and x not in seen
        assert last<=t<=r['seconds']
        assert t<=r['first'] if kind in ('cut','profile') else t>=r['first']
        last=t
        checkpoint(t)
        g=bs[b]
        if kind=='cut':
            cut,pi,lam=data
            corner=check_ceiling(X,g,cut,v.check.masses(pi),lam)
            support={p for p,l in zip(pairlist(g),lam) if l}
            for j,here in enumerate(live):
                if j==b or r['arm'].endswith('share') and support<=signed[j]:
                    removed={a for a in here if all(u<=z for u,z in zip(X[a],corner))}
                    if j!=b:transferred+=len(removed)
                    here.difference_update(removed)
            assert x not in live[b]
        elif kind=='profile':
            known=v.check.witness(data[0],V,g)
            assert x in known and known<=live[b]
            seen.update(known)
        elif kind=='w':
            cx.witness(x,pairlist(g),*data)
            seen.add(x)
        else:
            assert kind=='e'
            cx.exclude(x,pairlist(g),*data)
            live[b].remove(x)
    assert transferred==r['transferred']
    outer=set.union(*live)
    assert seen<=outer<=set(prior)
    assert sorted(seen)==r['seen'] and sorted(outer)==r['outer']
    checkpoint(float('inf'))
    return outer,seen,checkpoints
