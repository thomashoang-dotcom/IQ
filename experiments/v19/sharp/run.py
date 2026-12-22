"""Exact-arithmetic stress tests for a full interview, Proposition 3.10."""
import math,csv,io,argparse,json
from fractions import Fraction as F
from pathlib import Path
if not __debug__:raise RuntimeError("Enable assertions")
D=1<<192
def bounds(x):
    r=math.isqrt((x.numerator*D*D)//x.denominator)
    return F(r,D),F(r+1,D)
def check(j,m):
    d=F(1,1<<j)
    assert 0<d<=F(1,32) and m>=28
    ts=[F(0),F(1)]+[F(i,8*(m-2)) for i in range(1,m-1)]
    X=[(1-t*d,F(1,4)+t*d/32) for t in ts]+[(F(0),F(1))]
    assert len(X)==len(set(X))==m+1
    Z=sorted(X)
    assert all(a<c and b>f for (a,b),(c,f) in zip(Z,Z[1:]))
    honest=[(2*x+y)/3 for x,y in X]
    assert all(honest[i]==F(3,4)-21*t*d/32 for i,t in enumerate(ts))
    assert {i for i,s in enumerate(honest) if 21*s>=20*max(honest)}==set(range(m))
    # Alternate weights proportional to (1,48-6d), powers (3/2,1).
    rho=48-6*d
    intervals=[tuple((x*s+rho*y)/(1+rho) for s in bounds(x)) for x,y in X]
    assert all(21*b<20*intervals[m][0] for a,b in intervals[:-1])
    truthful=[(2*i,2*i+1) for i in range(14)]
    obs=[(1,0)]+truthful[1:]
    assert len({i for pair in obs for i in pair})==28
    assert all(honest[i]>honest[k] for i,k in truthful)
    margins=[intervals[i][0]-intervals[k][1] for i,k in obs]
    assert min(margins)>0 and 21*honest[1]>20*honest[0]
    assert all(21*intervals[k][0]>20*intervals[i][1] for i,k in obs)
    # Every allowed profile respecting B over A has w1 <= 3 w2 / 16.
    # Bound for all segment scores, including the largest second coordinate.
    assert F(1,4)+d/32<F(51,100)**2
    assert F(21,20)*(F(3,16)+F(51,100))<1
    return dict(exponent=j,catalog=m+1,comparisons=14,range_turns=1,distinct_pairs=14,
       original_targets=m,ordinary_kept_targets=0,protected_kept_targets=m,
       ordinary_size=1,protected_size=m+1,ordinary_recall=0,protected_recall=1,
       alternate_protected_precision=str(F(1,m+1)),original_pair_gap=str(honest[0]-honest[1]),
       alternate_min_gap_lower=float(min(margins)))
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    base=a.out or Path(__file__).parent/'measured'
    if a.run:
        assert a.out
        base.mkdir(parents=True,exist_ok=True)
    rows=[check(j,m) for m in [28,1001] for j in [5,8,12,14,16,22,32,42]]
    b=io.StringIO()
    f=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    f.writeheader();f.writerows(rows)
    path=base/'summary.csv'
    if a.run:
        with path.open('xb') as h:h.write(b.getvalue().encode())
    else:assert path.read_bytes()==b.getvalue().encode()
    print('Passed',len(rows),'rational catalogs with 14 distinct, disjoint comparisons each.')
if __name__=='__main__':main()
