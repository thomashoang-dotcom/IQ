"""Check the paper's extremal family using rational coordinates and the measured tree builder."""
import sys
sys.dont_write_bytecode=True
from fractions import Fraction as F
import bench

def check(m,leaf):
    c=F(21,20)
    t=1/c**2
    r=F(1,100*m)
    delta=r/(100*m)
    X=[(F(1),F(0)),(1-delta,F(2,5))]
    for i in range(1,m+1):
        y=F(92,100)+i*r
        X.extend([(t+r/8,y-r/2),(t-r*i/(4*m),y)])
    assert all(0<=v<=1 for row in X for v in row)
    excluded=set(range(3,len(X),2))
    possible=set(range(len(X)))-excluded
    assert len(excluded)==m
    # Before answers, each cloud point qualifies at w2=1, p2=.5.
    assert all(row[1]>t for row in X[2:])
    # All feasible points have a common witness. Squaring c*sqrt(x1)>1
    # reduces the test to x1>t. The witness selects A strictly.
    assert X[0][0]>X[1][0] and X[0][1]<X[1][1]
    assert possible=={k for k,row in enumerate(X) if row[0]>t}
    # Unit mass on A, answer multiplier 5 and the upper corner z.
    z=(t-r/(4*m),F(1))
    assert all(X[k][0]<=z[0] and X[k][1]<=z[1] for k in excluded)
    assert z[0]==X[3][0]
    # 1-c*sqrt(z1) >= (1-c^2*z1)/2 and 1-(1-delta)^p <= 3*delta/2.
    assert (1-c*c*z[0])/2 == c*c*r/(8*m) > 5*F(3,2)*delta
    # 5*(2/5)^(3/2)>c.
    assert 25*F(2,5)**3>c*c
    # Along the excluded rows, strict order reverses between dimensions.
    assert all(X[k][0]>X[k+2][0] and X[k][1]<X[k+2][1] for k in sorted(excluded)[:-1])
    assert max(p[0] for p in X[2:])-min(p[0] for p in X[2:])<=3*r/8
    assert all(q[1]-p[1]>=r/2 for p,q in zip(X,X[1:]))
    assert all({k,k+1}&possible for k in range(len(X)-1))
    # Reconstruct the measured builder's layout independently using rational arithmetic.
    np=bench.np
    array=np.asarray(X,dtype=float)
    old=bench.LEAF
    try:
        bench.LEAF=leaf
        tree=bench.make_tree(array,np.ones(len(X),dtype=bool))
    finally:bench.LEAF=old
    seen=set()
    def visit(indices,key):
        seen.add(key)
        ids,corner,split=tree[key]
        assert ids.tolist()==indices and split==(len(indices)>leaf)
        assert indices==list(range(indices[0],indices[-1]+1))
        top=[max(indices,key=lambda k:X[k][j]) for j in range(2)]
        assert top==corner
        if len(indices)>=2:
            assert possible.intersection(indices)
            dx=max(X[k][0] for k in indices)-min(X[k][0] for k in indices)
            dy=X[indices[-1]][1]-X[indices[0]][1]
            assert dy>dx
        if split:
            mid=len(indices)//2
            visit(indices[mid:],key*2+1)
            visit(indices[:mid],key*2)
    visit(list(range(len(X))),1)
    assert seen==set(tree)
    return len(tree)

def test():
    rows=[]
    for m in [1,2,3,8,17,64,127,511,1024]:
        for leaf in [1,2,8,32,128]:
            nodes=check(m,leaf)
            rows.append(dict(m=m,leaf=leaf,catalog_rows=2*m+2,nodes=nodes,static_minimum=m,checked_ceiling=1))
    return rows
if __name__=='__main__':print(len(test()),'rational construction checks passed')
