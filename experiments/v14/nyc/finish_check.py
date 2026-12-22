"""Check the supplemental NYC closure proofs. Run after the base ledger audit.

The new proof types use only the standard library and integer intervals.
They condition on the verified kept and witnessed sets from the box ledger.
"""
import argparse, csv, json, gzip, hashlib
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from math import isqrt
from proof.verify import power_bounds, INPUT_SHA

if not __debug__:
    raise RuntimeError('Assertions required')
HERE=Path(__file__).resolve().parent
HSHA='91289f012a7a70558ccff653d522e2a06c9987d4ac83954041bdfcebeb34256a'
Q=1<<16
ROOT=((0,Q),)*4
def read(name,digest):
    payload=(HERE/name).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==digest
    return json.loads(payload)
def inputs():
    X=read('proof/catalog.json',INPUT_SHA)['X']
    H=read('histories.json',HSHA)
    assert len(X)==17167 and all(len(row)==4 and all(type(v) is float and 0<=v<=1 for v in row) for row in X)
    assert len(H)==7
    return X,H
def pairs(history):
    assert len(history)==14 and all(0<=i<17167 and 0<=j<17167 and s in (1,-1) for i,j,s in history)
    return [(i,j) if s==1 else (j,i) for i,j,s in history]
def readbox(directory,tag):
    data=gzip.decompress((directory/(tag+'_box.json.gz')).read_bytes())
    rec=json.loads(data)
    kept=set(rec['kept'])
    seen=set(rec['witnessed'])
    assert seen<=kept<=set(range(17167))
    return kept,seen
def midpoint(L,R):
    return isqrt(L[0]*R[0]),isqrt(L[1]*R[1])+1

def positive(c,A,B,depth=24):
    # Lower bound sum c_i x_i^p on [l,r]. Each x_i^p is convex in p.
    # For c_i>0 use f(t)>=2f(mid)-f(l+r-t) and a chord at l+r-t.
    # For c_i<0 use the chord at t. Their sum is affine. Check both ends.
    M=[midpoint(a,b) for a,b in zip(A,B)]
    left=right=0
    for v,a,b,m in zip(c,A,B,M):
        if v>0:
            left+=v*(2*m[0]-b[1])
            right+=v*(2*m[0]-a[1])
        else:
            left+=v*a[1]
            right+=v*b[1]
    if min(left,right)>0: return 1
    assert depth>0 and sum(v*(a[0] if v>0 else a[1]) for v,a in zip(c,A))>0
    assert sum(v*(b[0] if v>0 else b[1]) for v,b in zip(c,B))>0
    return positive(c,A,M,depth-1)+positive(c,M,B,depth-1)

def split(box,j):
    assert type(j) is int and 0<=j<4
    l,r=box[j]
    assert r-l>=2 and (r-l)%2==0
    m=(l+r)//2
    return [box[:j]+((a,b),)+box[j+1:] for a,b in [(l,m),(m,r)]]

class Checker:
    def __init__(self,X,cover):
        # Every row must weakly trail a cover row on every coordinate.
        assert cover and len(set(cover))==len(cover)
        assert all(type(i) is int and 0<=i<len(X) for i in cover)
        self.X=X
        self.cover=cover
        points=[X[i] for i in cover]
        for a,b,c,d in X:
            assert any(a<=e and b<=f and c<=g and d<=h for e,f,g,h in points)
    @lru_cache(maxsize=250000)
    def interval(self,i,j,k):
        # k represents p = 1/2 + k / 65536. A full denominator is used
        # even for coarser dyadics. No logarithms or floating powers.
        if k in (0,Q):return power_bounds(self.X[i][j])[2 if k else 0]
        step=k&-k
        return midpoint(self.interval(i,j,k-step),self.interval(i,j,k+step))
    def witness(self,x,choices,p,w):
        assert len(p)==len(w)==4 and all(type(k) is int and Q//2<=k<=3*Q//2 for k in p)
        assert all(type(v) is int and v>=0 for v in w) and sum(w)>0
        def score(i,side):
            return sum(v*self.interval(i,j,k-Q//2)[side] for j,(v,k) in enumerate(zip(w,p)) if v)
        assert all(score(i,0)>score(k,1) for i,k in choices)
        assert 21*score(x,0)>20*max(score(i,1) for i in self.cover)
    def mixture(self,x,choices,mass):
        assert len(mass)==17*4 and all(type(v) is int and v>=0 for v in mass)
        nz=[(k%4,(k//4)*(Q//16),v) for k,v in enumerate(mass) if v]
        assert nz and len({j for j,k,v in nz})<len(nz)
        def score(i,side):
            return sum(v*self.interval(i,j,k)[side] for j,k,v in nz)
        signed=min(score(i,0)-score(k,1) for i,k in choices)
        gap=21*score(x,0)-20*max(score(i,1) for i in self.cover)
        margin=min(20*signed,gap)
        assert margin>0
        return margin,20*(1<<96)*sum(mass)
    def leaf(self,x,choices,box,pi,lam):
        assert pi and len(lam)==len(choices)
        assert all(type(a) is int and 0<=a<len(self.X) and type(b) is int and b>0 for a,b in pi)
        assert all(type(v) is int and v>=0 for v in lam)
        c={x:-21*sum(b for a,b in pi)}
        for i,v in pi: c[i]=c.get(i,0)+20*v
        for (i,k),v in zip(choices,lam):
            c[i]=c.get(i,0)-20*v
            c[k]=c.get(k,0)+20*v
        ids=[i for i,v in c.items() if v]
        vals=[c[i] for i in ids]
        return sum(positive(vals,[self.interval(i,j,l) for i in ids],[self.interval(i,j,r) for i in ids])
                   for j,(l,r) in enumerate(box))
    def exclude(self,x,choices,tree,box=ROOT):
        if tree[0]=='leaf':
            _,pi,lam=tree
            return 1,self.leaf(x,choices,box,pi,lam)
        label,j,u,v=tree
        assert label=='split'
        left,right=split(box,j)
        a,b=self.exclude(x,choices,u,left)
        c,d=self.exclude(x,choices,v,right)
        return a+c,b+d

def verify(data,folder):
    start=perf_counter()
    X,histories=inputs()
    proof=json.loads(gzip.decompress((folder/'proofs.json.gz').read_bytes()))
    check=Checker(X,proof['cover'])
    cases=proof['cases']
    assert set(cases)=={k for k in histories if k.startswith('73')}
    totals={}
    for tag,items in cases.items():
        choices=pairs(histories[tag])
        kept,seen=readbox(data,tag)
        left=kept-seen
        stats=[0,0,0,0]
        for item in items:
            t,x=item[:2]
            assert type(x) is int and x in left
            if t=='w':
                check.witness(x,choices,*item[2:])
                seen.add(x)
                stats[0]+=1
            else:
                assert t=='e' and len(item)==3
                a,b=check.exclude(x,choices,item[2])
                kept.remove(x)
                stats[1]+=1
                stats[2]+=a
                stats[3]+=b
            left.remove(x)
        assert seen<=kept and left==kept-seen
        assert sorted(kept)==proof['sets'][tag]['kept'] and sorted(seen)==proof['sets'][tag]['witnessed']
        mixed=set()
        margins=[]
        for x,mass in proof['relaxations'][tag]:
            assert x in {i[1] for i in items if i[0]=='e'} and x not in mixed
            mixed.add(x)
            a,b=check.mixture(x,choices,mass)
            margins.append(a/b)
        if mixed: print(tag,'relaxed-only certificates',len(mixed),'minimum margin',min(margins))
        assert sorted(seen|mixed)==proof['sets'][tag]['relaxed_witnessed']
        totals[tag]=(len(seen),len(kept),len(left),*stats)
        print(tag,'witnessed, kept, open, new witnesses, new exclusions, leaves, scalar intervals',totals[tag])
    # A short, separate mixed witness for a paper example. The negative
    # control reverses the recorded winners and must invalidate that witness.
    tag='73141-linear'
    choices=pairs(histories[tag])
    mass=[0]*68
    mass[0],mass[64],mass[3]=2,9,9
    a,b=check.mixture(1024,choices,mass)
    assert 10**8*a>20484*b
    assert 1024 in proof['sets'][tag]['relaxed_witnessed'] and 1024 not in proof['sets'][tag]['kept']
    print('Row 1024, relaxed weights (2,9,9)/20, certified minimum margin',a/b)
    try: check.mixture(1024,[(j,i) for i,j in choices],mass)
    except AssertionError: pass
    else: raise AssertionError('Reversed answers passed')
    print('Verified supplemental proofs, elapsed seconds' ,round(perf_counter()-start,3))
    return totals

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=HERE/'results')
    ap.add_argument('--output',type=Path,default=HERE/'finish')
    args=ap.parse_args()
    verify(args.data,args.output)
