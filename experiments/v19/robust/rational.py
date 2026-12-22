"""Zero recall with a reversed weak reply. Adapted from the supplied v18 review."""
from fractions import Fraction as F

def construction(k,m):
    # m equally spaced intervals yield m+1 targets, all nondominated.
    assert type(k) is int and k>=5 and type(m) is int and m>=1
    delta=F(1,2**k)
    A=(F(1),F(1,4))
    B=(1-delta,F(1,4)+delta/32)
    C=(F(0),F(1))
    segment=[(1-i*delta/m,F(1,4)+i*delta/(32*m)) for i in range(m+1)]
    assert segment[0]==A and segment[-1]==B
    rows=segment+[C]
    assert all(x>u and y<v for (x,y),(u,v) in zip(rows,rows[1:]))
    truth=[(2*x+y)/3 for x,y in rows]
    other=[(x+39*y)/40 for x,y in rows]
    assert truth[0]-truth[m]==21*delta/32
    assert other[m]-other[0]==7*delta/1280
    best=max(truth); alternate=max(other)
    assert [i for i,t in enumerate(truth) if 21*t>=20*best]==list(range(m+1))
    assert [i for i,t in enumerate(other) if 21*t>=20*alternate]==[m+1]
    # Over [1/4,1], p*x^(p-1) lies between 1/2 and 3 for all allowed p.
    ratio=(3*delta/32)/(delta/2)
    assert ratio==F(3,16)
    assert B[1] < F(51,100)**2
    assert 21*(ratio+F(51,100))<20
    return dict(k=k,delta=str(delta),relative_gap=str((truth[0]-truth[m])/truth[m]),
                rows=m+2,targets=m+1,ordinary_rows=1,ordinary_kept=0,
                protected_rows=m+2,protected_kept=m+1,turns=2)

def rational_rows():
    return [construction(k,m) for m in (1,1000) for k in [5,8,12,14,16,22,32,42]]
