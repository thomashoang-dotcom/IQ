"""Bounded IQ with canonical storage order and replay bound to a score scale."""
from pathlib import Path
from numbers import Integral
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'v19/interface'))
from iq19 import np, ordinary, protected, original_profile

if not __debug__:
    raise RuntimeError('Enable Python assertions for proof checks')


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _schema(normalization, d):
    """Bind all scaling metadata, including parameters not derivable from the array."""
    if normalization is None:
        normalization = [{'source': 'normalized', 'zero': 0, 'one': 1} for _ in range(d)]
    if (not isinstance(normalization, (list, tuple)) or len(normalization) != d or
            any(not isinstance(entry, dict) or not {'zero', 'one'} <= entry.keys()
                or entry['zero'] == entry['one'] for entry in normalization)):
        raise ValueError('Specify a normalization dictionary with distinct zero and one for each feature')
    try:
        serialized = json.dumps(normalization, allow_nan=False, sort_keys=True, separators=(',', ':'))
    except (TypeError, ValueError) as error:
        raise ValueError('Supply JSON-compatible scaling metadata') from error
    if list(normalization) != json.loads(serialized):
        raise ValueError('Use string keys and JSON values for the normalization record')
    return _hash(serialized.encode('utf-8'))


def _events(events, n, mode):
    ev = []
    for a, b, kind in events:
        if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in (a, b))
                or type(kind) is not str):
            raise ValueError('Use integer indices and explicit labels')
        if mode == 'protected' and kind not in ('weak', 'abstain', 'near'):
            raise ValueError('Protection requires weak answers, abstentions or near replies')
        ev.append([int(a), int(b), kind])
    ordinary.old.parse(ev, n)
    return ev


def canonical(X, ev):
    """Return ordered matrix, ordered events and maps from solver to caller.

    The primary column signature depends only on the chronological interview.
    Compare sorted column values only inside tied signatures. Ties left between
    different column vectors give no canonical order, so do not prune.
    """
    n, d = X.shape
    used = list(dict.fromkeys(i for a, b, _ in ev for i in (a, b)))
    active = set(used)
    rows = used.copy()
    signatures = {}
    for j in range(d):
        signatures.setdefault(tuple(X[used, j]), []).append(j)
    cols = []
    for key in sorted(signatures):
        group = signatures[key]
        if len(group) == 1:
            cols.extend(group)
            continue
        ties = {}
        for j in group:
            ties.setdefault(tuple(np.sort(X[:, j])), []).append(j)
        for values in sorted(ties):
            equivalent = ties[values]
            if any(not np.array_equal(X[:, j], X[:, equivalent[0]]) for j in equivalent[1:]):
                return None
            cols.extend(equivalent)
    rows.extend(sorted((i for i in range(n) if i not in active), key=lambda i: tuple(X[i, cols])))
    pos = {v: i for i, v in enumerate(used)}
    answers = [[pos[a], pos[b], k] for a, b, k in ev]
    A = np.ascontiguousarray(X[np.ix_(rows, cols)])
    A[A == 0] = 0.0
    return A, answers, rows, cols


def _restore(mask, rows, X):
    """Identical vectors admit the same score. Keep the whole class if any copy remains."""
    out = np.empty(len(rows), dtype=bool)
    out[rows] = mask
    if out.any() and not out.all():
        retained = {tuple(row) for row in X[out]}
        for i in np.flatnonzero(~out):
            out[i] = tuple(X[i]) in retained
    return out


def _run(X, events, record, mode, trusted, interval, normalization):
    if type(trusted) is not bool:
        raise ValueError('Use an explicit Boolean trust flag')
    if not isinstance(X, np.ndarray) or X.ndim != 2 or min(X.shape) == 0 or X.dtype != np.float64:
        raise ValueError('Expected nonempty binary64 matrix')
    ev = _events(events, len(X), mode)
    box, issue = ordinary.interval_info(interval)
    header = dict(version=20, mode=mode, shape=list(X.shape),
                  catalog=_hash(X.astype('<f8', copy=False).tobytes()),
                  normalization_sha256=_schema(normalization, X.shape[1]),
                  origin=0, ratio=[21, 20], interval=box, issue=issue,
                  events=ev, trusted=trusted)
    if record is not None and (not isinstance(record, dict) or record.get('input') != header):
        raise ValueError('Changed catalog, normalization, trust, interval, answers or policy')
    replay = record is not None

    def finish(out, status, reason, action, ledger=None, profiles=None, rows=None, cols=None):
        audit = dict(input=header, turns=1 + len(ev), retained=np.flatnonzero(out).tolist(),
                     status=status, reason=reason, action=action, canonical=ledger,
                     profiles=profiles or [], rows=rows, columns=cols)
        if replay and audit != record:
            raise ValueError('Changed replay record')
        return out, audit

    def full(reason):
        return finish(np.ones(len(X), dtype=bool), 'fallback', reason, 'keep-all')

    if issue or not trusted:
        return full(issue or 'untrusted-input')
    ordinary.v.validate(X)
    layout = canonical(X, ev)
    if layout is None:
        return full('ambiguous-column-signatures')
    A, h, rows, cols = layout
    if replay and record.get('reason') == 'arithmetic-fallback':
        return full('arithmetic-fallback')
    if replay and not isinstance(record.get('canonical'), dict):
        raise ValueError('Missing proof')
    prior = record['canonical'] if replay else None
    fn = ordinary.filter_catalog if mode == 'ordinary' else protected.protect_catalog
    try:
        mask, ledger = fn(A, h, prior, trusted=True, interval=box)
    except (ArithmeticError, AssertionError, RuntimeError, ValueError) as error:
        if replay:
            raise ValueError('Failed to replay bounded evidence') from error
        return full('arithmetic-fallback')
    profiles = [original_profile(r, cols) for r in ([ledger] if mode == 'ordinary' else ledger['branches'])]
    result = _restore(mask, rows, X)
    return finish(result, ledger.get('status', ledger['action']), ledger['reason'],
                  ledger['action'], ledger, profiles, rows, cols)


def filter_catalog(X, events, record=None, *, trusted=False, interval=(.5, 1.5), normalization=None):
    """Return an ordinary conservative mask and its replay log."""
    return _run(X, events, record, 'ordinary', trusted, interval, normalization)


def protect_catalog(X, events, record=None, *, trusted=False, interval=(.5, 1.5), normalization=None):
    """Union of bounded masks, omitting one weak binary reply in each branch."""
    return _run(X, events, record, 'protected', trusted, interval, normalization)
