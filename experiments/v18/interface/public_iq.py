"""Bounded IQ outer filter for normalized binary64 features at c = 21/20.

Explicit trust in both the range and the catalog is required. No evaluator or
prior preference is used. See README.md for the separate full search.
"""
import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'v16/core'))
import certified as old
from certified import np, v, consistency as ck

BITS = 96
Q = 1 << BITS
HALF_GRID_CAP = 80


def square_bound(x, k):
    """Return integers enclosing Q*x**(k/2) for a float x and k=1,2,3."""
    a, b = float(x).as_integer_ratio()
    a, b = Q * Q * a**k, b**k
    lo = math.isqrt(a // b)
    return lo, lo + int(lo*lo*b != a)


def check_profile(X, spec, powers2, weights, box):
    """Check a single power per feature. Cancel identical terms before rounding."""
    d = X.shape[1]
    if (len(powers2) != d or len(weights) != d or
            any(type(k) is not int or k not in (1, 2, 3) or
                not box[0] <= k/2 <= box[1] for k in powers2) or
            any(type(w) is not int or not 0 <= w <= 1 << 42 for w in weights)
            or not sum(weights)):
        return False
    for i, j in spec['cuts']:
        terms = {}
        for x, y, k, w in zip(X[i], X[j], powers2, weights):
            terms[x,k] = terms.get((x,k), 0) + w
            terms[y,k] = terms.get((y,k), 0) - w
        low = sum(z * square_bound(x,k)[int(z < 0)]
                  for (x,k),z in terms.items() if z)
        if low < 0 or (low == 0 and (i,j) in spec['strict']):
            return False
    return True


def suggest(X, spec, box):
    d = X.shape[1]
    grid = [k for k in (1,3,2) if box[0] <= k/2 <= box[1]]
    if not grid:
        return None
    if not spec['cuts']:
        return [[grid[0]]*d, [1]*d]
    a, b = np.asarray(spec['cuts']).T
    # Try common powers and then combinations in increasing number of changes
    # from the lower end. The hard cap does not depend on dimension.
    def candidates():
        for k in grid:
            yield [k]*d
        for r in range(1,d+1):
            if len(grid) == 1:
                break
            for changed in itertools.combinations(range(d),r):
                for alternatives in itertools.product(grid[1:],repeat=r):
                    p = [grid[0]]*d
                    for j, k in zip(changed,alternatives):
                        p[j] = k
                    if len(set(p)) > 1:
                        yield p
    margin = np.ones(len(a))
    pairs = set(spec['cuts'])
    for n, edge in enumerate(spec['cuts']):
        if edge[::-1] in pairs:
            margin[n] = 0
    attempts = 0
    for p in candidates():
        if all(k==2 for k in p):
            continue   # exact unit-power checks already attempted
        if attempts >= HALF_GRID_CAP:
            break
        attempts += 1
        powers = np.asarray(p)/2
        sol = v.lp(np.r_[np.zeros(d), -1.0],
                   A_ub=np.c_[X[b]**powers - X[a]**powers, margin],
                   b_ub=np.zeros(len(a)), A_eq=np.r_[np.ones(d), 0.0][None,:],
                   b_eq=[1.0], bounds=[(0,None)]*d+[(0,1)])
        if sol.success and np.isfinite(sol.x).all():
            w = [max(0,round(float(z)*(1<<42))) for z in sol.x[:-1]]
            if check_profile(X, spec, p, w, box):
                return [p,w]
    return None


def screen(X, spec, box, saved):
    """Check contradictions on a superset of the declared range."""
    if saved is not None:
        status, kind, proof = saved
        if kind == 'nonlinear':
            if status != 'compatible' or not check_profile(X, spec, *proof, box):
                raise ValueError('Invalid nonlinear witness')
            return saved
        if kind == 'unit' and not box[0] <= 1 <= box[1]:
            raise ValueError('Unit power outside confirmed range')
        return ck.check(X, spec, v, saved)
    initial = ck.check(X, spec, v)
    if initial[0] == 'inconsistent' or (initial[0] == 'compatible' and box[0] <= 1 <= box[1]):
        return initial
    try:
        proof = suggest(X, spec, box)
        if proof:
            return ['compatible','nonlinear',proof]
    except (ArithmeticError, ValueError, RuntimeError):
        pass
    return ['undecided','none',[]]


def interval_info(interval):
    if interval is None:
        return None, 'unsure-range'
    try:
        a,b = interval
    except (ValueError, TypeError):
        return None, 'invalid-range'
    if (any(isinstance(t,bool) or not isinstance(t,Real) for t in (a,b)) or
            not 0 < a < b or not math.isfinite(float(b))):
        return None, 'invalid-range'
    if not .5 <= a < b <= 1.5:
        return None, 'unsupported-range'
    if float(a) != a or float(b) != b:
        return None, 'unsupported-precision'
    return [float(a),float(b)], None


def filter_catalog(X, events, record=None, *, trusted=False, interval=(.5,1.5),
                   hypothetical=False):
    """Return (boolean retention mask, JSON-compatible replay record).

    Each (winner, loser, label) costs one turn. The supported labels are
    weak, strict, tie, abstain and near. The last two supply no constraint.
    Only set trusted=True when both feature values and interval are trusted.
    On ordinary conflicts or unverified feasibility, return the prior mask.
    Only hypothetical corrections with proved contradictions contribute no rows.
    """
    if type(trusted) is not bool or type(hypothetical) is not bool:
        raise ValueError('Trust and hypothetical flags require explicit booleans')
    if not isinstance(X,np.ndarray) or X.ndim != 2 or min(X.shape)==0 or X.dtype != np.float64:
        raise ValueError('Supply a nonempty binary64 benefit matrix')
    ev = []
    for i,j,k in events:
        if any(isinstance(u,bool) or not isinstance(u,Integral) for u in (i,j)) or type(k) is not str:
            raise ValueError('Use integer row IDs and explicit response labels')
        ev.append([int(i),int(j),k])
    spec = old.parse(ev,len(X))
    box, issue = interval_info(interval)
    header = dict(version=18, shape=list(X.shape), catalog=hashlib.sha256(X.astype('<f8',copy=False).tobytes()).hexdigest(),
                  turns=spec['turns'], events=ev, trusted=trusted, interval=box,
                  interval_issue=issue, hypothetical=hypothetical)
    if record is not None and record.get('input') != header:
        raise ValueError('Replay input changed')
    info = dict(input=header, turns=spec['turns'], proofs=[])
    if issue or not trusted:
        info.update(status='untrusted',reason=issue or 'untrusted-input',action='keep-all')
        result = np.ones(len(X),dtype=bool)
    else:
        v.validate(X)
        proof = screen(X,spec,box,None if record is None else record['consistency'])
        status,kind,_ = proof
        reason = 'feasibility-unresolved' if status=='undecided' else kind
        info.update(status=status,reason=reason,consistency=proof)
        if status == 'inconsistent' and hypothetical:
            result = np.zeros(len(X),dtype=bool)
            info.update(action='drop-branch')
        else:
            # All exclusion proofs, including any used for narrower requests,
            # remain valid throughout the full original interval [.5,1.5].
            mask, seen, log = old.classify(X,None if record is None else record['range'])
            info.update(range=log,range_unknown=np.flatnonzero(mask & ~seen).tolist(),
                        action='range-only')
            result = mask
            if status == 'compatible' and spec['cuts']:
                h = [dict(i=i,j=j,answer=1) for i,j in spec['cuts']]
                if record is None:
                    try:
                        result, proofs = v.verify(X,mask,h)
                    except (RuntimeError,ValueError,ArithmeticError):
                        info.update(reason='exclusion-search-failed')
                    else:
                        info.update(proofs=json.loads(json.dumps(proofs)),action='apply')
                elif record['reason'] == 'exclusion-search-failed':
                    info.update(reason='exclusion-search-failed')
                else:
                    result = v.replay(X,mask,h,record['proofs'])
                    info.update(proofs=record['proofs'],action='apply')
            elif not spec['cuts'] and status=='compatible':
                info.update(reason='no-usable-answers')
    info['retained'] = np.flatnonzero(result).tolist()
    if record is not None and record != info:
        raise ValueError('Replay proof or decision changed')
    return result,info
