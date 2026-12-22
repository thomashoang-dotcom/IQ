"""Exact rational witnesses for rare but costly close-pair reversals.

This standalone construction tests the query definition. It uses exact scores
and comparison signs, so no tolerance or floating solver enters the check.
"""
from fractions import Fraction as Q

def dyadic_cube_root(value,bits):
    d=1<<bits
    lo,hi=0,d
    while hi-lo>1:
        mid=(lo+hi)//2
        if Q(mid,d)**3<=value:lo=mid
        else:hi=mid
    return Q(lo,d)

def examples():
    e=Q(1,20)
    c=1+e
    for j in (0,5,10,20,40):
        # j=0 denotes the simple three-row example.
        r=Q(26,25) if not j else 1+Q(1,2**j)
        q=Q(10,27) if not j else dyadic_cube_root(e*(1+r)/2,j+10)
        a=q**3
        # We suppress the common true-score divisor r+1.
        assert 1<r<c and 0<q<1 and e<a<e*r
        # B has score 1. The sole favorite D has score r+a.
        assert r+a>c and r+a>r
        for m in ([1] if not j else [1,10,100,1000]):
            d=1<<(j+22)
            # Distinct x_i=((1-i/d)^2,0) include A at i=0.
            all_x=[Q(d-i,d) for i in range(m)]
            assert len(set(all_x))==m and min(all_x)>0
            # x_i^(3/2) is an exact rational cube. Every x_i qualifies.
            assert all(c*r*u**3>r+a for u in all_x)
            # For w_B >= w_A, D >= w_A+a*w_B > c*w_A. Verify strict
            # positivity of the linear residual at the two extreme weights.
            margins=[(1-w)+a*w-c*(1-w) for w in (Q(1,2),Q(1))]
            assert min(margins)>0
            # D itself is witnessed by the equal-weight tie.
            assert (1+a)/2>Q(1,2)
            yield dict(kind='three_row' if not j else 'dyadic',j=j if j else None,
                m=m,r=str(r),q=str(q),z=str(q*q),a=str(a),spacing_denominator=d,
                normalized_pair_gap=str((r-1)/r),minimum_margin=str(min(margins)),
                true_targets=m+1,lost=m,observed_recall=str(Q(1,m+1)),protected_recall='1')
if __name__=='__main__':
    for rec in examples():print(rec)
