"""Exact simplex witnesses for weak replies. No numerical optimization."""
from itertools import combinations
from math import gcd
from fractions import Fraction


def cycles(answers):
    """Forced equality within each directed cycle, if these edges all hold."""
    nodes = sorted({u for edge in answers for u in edge})
    reach = {u: {u} for u in nodes}
    for i, j in answers:
        reach[i].add(j)
    for k in nodes:
        for u in nodes:
            if k in reach[u]:
                reach[u].update(reach[k])
    return [sorted(v for v in reach[u] if u in reach[v]) for u in nodes
            if any(v > u and u in reach[v] for v in reach[u])
            and not any(v < u and u in reach[v] for v in reach[u])]


def unit_uniform(rows, answers):
    """A single exact linear witness can settle every row at once."""
    # 1 lies inside the trusted range. The common factor 1/4 cancels.
    scores = [sum(map(Fraction, row)) for row in rows]
    return (sum(scores[i] < scores[j] for i,j in answers) <= 1
            and 21 * min(scores) >= 20 * max(scores))


def det(a,b,c,d,e,f,g,h,i):
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)


def rays(inequalities):
    """Nonnegative candidate vertices of the 4-weight normalized simplex slice."""
    for (a,b,c,d),(e,f,g,h),(i,j,k,l) in combinations(inequalities,3):
        # Cofactors of the three tight homogeneous constraints.
        w = (det(b,c,d,f,g,h,j,k,l), -det(a,c,d,e,g,h,i,k,l),
             det(a,b,d,e,f,h,i,j,l), -det(a,b,c,e,f,g,i,j,k))
        if max(w) <= 0:
            w = tuple(-z for z in w)
        if min(w) < 0 or not any(w):
            continue
        t = gcd(*w)
        yield tuple(z//t for z in w)


def dot(w,x):
    return w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + w[3]*x[3]


def closed_binary(rows, answers):
    """Enumerate independent active triples only when a witness is missing.

    All powers act identically on binary benefits. At most 16 distinct
    feature vectors exist. No decision depends on row storage order.
    """
    assert all(z in (0.,1.) for row in rows for z in row)
    X = [tuple(map(int,row)) for row in rows]
    vectors = sorted(set(X))
    basis = {(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)}
    edges = [tuple(a-b for a,b in zip(X[i],X[j])) for i,j in answers]
    # Constraints implied by coordinate nonnegativity may be discarded.
    branches = set()
    for k in range(len(edges)):
        required = set(v for j,v in enumerate(edges) if j != k and min(v)<0)
        branches.add(tuple(sorted(required)))
    known = set()
    witnesses = []
    checked = 0
    for y in vectors:
        if y in known:
            continue
        target = {tuple(21*a-20*b for a,b in zip(y,x)) for x in vectors}
        target = {v for v in target if min(v)<0}
        for branch in sorted(branches):
            A = sorted(basis | target | set(branch))
            for w in rays(A):
                checked += 1
                if all(dot(w,v)>=0 for v in A):
                    witnesses.append(list(w))
                    best = max(dot(w,x) for x in vectors)
                    known.update(x for x in vectors if 21*dot(w,x)>=20*best)
                    assert y in known
                    break
            if y in known:
                break
    return dict(outer=[i for i,x in enumerate(X) if x in known],
                witnesses=witnesses, candidates=checked)


def check_binary(rows,answers,record):
    """Evaluate original catalog inequalities and replay exhaustion for exclusions."""
    X = [tuple(map(int,row)) for row in rows]
    assert rows == [list(row) for row in X] and all(z in (0,1) for row in X for z in row)
    keep = set()
    for w in record['witnesses']:
        assert len(w)==4 and all(type(z) is int and z>=0 for z in w) and sum(w)>0
        scores = [sum(z*u for z,u in zip(row,w)) for row in X]
        assert sum(scores[i] < scores[j] for i,j in answers)<=1
        bound = 20*max(scores)
        keep.update(i for i,y in enumerate(scores) if 21*y>=bound)
    assert sorted(keep)==record['outer']
    # A proper subset, or an empty one, needs a nonmembership proof too.
    exhaustive = closed_binary(rows,answers)
    assert all(exhaustive[k]==record[k] for k in exhaustive)
    return sorted(keep)
