"""Geometric lower bound for exclusions by catalog pivots on NYC 2024.

Run python -B frontier.py for read-only validation. For a full search replay
first run nycorders/check_orders.py FRESH --write and then run
python -B frontier.py --orders FRESH --write --out FRESH/frontier.csv

On R minus the exact possible set, a maximal vector can only be removed by
ordinary downward transfer from an equal excluded vector, or individually.
Each such action handles at most one distinct maximal vector. The resulting
bound concerns these actions only. It does not count LPs, branch leaves or time.
"""
from pathlib import Path
import argparse, csv, io, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
NYC = ROOT / 'v14' / 'nyc'
sys.path.insert(0, str(NYC))
from check import load, read_csv, masses, check_cut
from finish_check import pairs, Checker, inputs

if not __debug__:
    raise RuntimeError('Enable assertions.')


def covered(points, ceilings):
    """Boolean matrix with entry i,j true if points[i] <= ceilings[j]."""
    mat = points[:, None, 0] <= ceilings[None, :, 0]
    for j in range(1, points.shape[1]):
        mat &= points[:, None, j] <= ceilings[None, :, j]
    return mat


def frontier(U, prior, kept):
    assert kept < prior
    vectors = np.unique(U[sorted(prior-kept)], axis=0)
    # Unique rows are in lexicographic order. Only earlier rows in the
    # descending scan can dominate the current row. Use exact saved floats.
    M = np.empty_like(vectors)
    n = 0
    for v in vectors[::-1]:
        if n == 0 or not np.all(M[:n] >= v, axis=1).any():
            M[n] = v
            n += 1
    M = M[:n]
    # Verify by complete coordinate comparisons, independent of the scan.
    assert np.all(covered(vectors, M).any(axis=1))
    assert np.all(covered(M, vectors).sum(axis=1) == 1)
    assert np.array_equal(covered(M, M), np.eye(n, dtype=bool))
    assert not covered(U[sorted(kept)], M).any()
    return len(vectors), n


def count_actions(folder, audit, tag, arm, X, U, prior, kept, history, checker):
    saved = load(folder / f'{tag}_{arm}.json.gz')
    assert set(saved['end']) == set(saved['end_witnessed']) == kept
    live = np.array(sorted(prior))
    actions = final = 0
    for kind, pivot, *payload in saved['objects']:
        if kind == 'witness':
            continue
        assert kind == 'exclude' and pivot in live
        cut, pi, lam = payload
        if arm == 'dominance':
            assert cut == [pivot] * 4
        bound = check_cut(X, history, cut, masses(pi), lam)
        mask = np.all(U[live] <= bound, axis=1)
        assert pivot in live[mask]
        live = live[~mask]
        actions += 1
    assert live.tolist() == saved['kept']
    left = set(live.tolist())
    for kind, pivot, *payload in saved['finish']:
        if kind == 'w':
            continue
        assert kind == 'e' and pivot in left
        checker.exclude(pivot, pairs(history), payload[0])
        left.remove(pivot)
        final += 1
    assert left == kept
    a, = [r for r in audit if r['history'] == tag and r['arm'] == arm]
    assert a['exact'] == '1' and int(a['retained']) == len(kept)
    assert int(a['tested_exclusions']) == actions and int(a['finished_exclusions']) == final
    return actions, final


def compute(orders, development):
    if not (orders / 'proof_audit.csv').exists():
        orders = orders / 'measured'
    audit = read_csv(orders / 'proof_audit.csv')
    dev = read_csv(development / 'checked.csv')
    X, h = inputs()
    U = np.asarray(X)
    assert U.shape == (17167, 4) and np.isfinite(U).all()
    prior = set(load(NYC / 'results/range.json.gz',
        'd9e62080d2934858c6ca29c2221d8f176adf0a6252f12cf8b12319e394c7dbc8')['pre'])
    data = load(NYC / 'finish/proofs.json.gz',
        '77fbab3c9847f09cdc67ad68b31fe3489608881d6a27b386e703bc04b0e3126b')
    checker = Checker(X, data['cover'])
    exact = data['sets']
    assert h['73141-linear'] == h['73141-nonlinear']
    assert exact['73141-linear'] == exact['73141-nonlinear']
    del exact['73141-nonlinear']
    assert len(exact) == len({str(h[k]) for k in exact}) == 5
    exact['s84031'] = load(NYC / 'results/s84031_box.json.gz',
        '56dc75504b7e0b5593551df375effb2b088285fed3f077f8a4207d35b4fd00af')
    rows = []
    for tag, record in sorted(exact.items()):
        assert record['kept'] == record['witnessed']
        kept = set(record['kept'])
        unique, M = frontier(U, prior, kept)
        r = dict(history=tag, scope='development' if tag == 's84031' else 'paired',
                 range_rows=len(prior), kept=len(kept), excluded=len(prior-kept),
                 distinct_excluded=unique, maximal=M)
        for arm in ('dominance', 'ceiling'):
            if tag == 's84031':
                # The standalone development script verified proofs in memory.
                # It saved counts and hashes rather than the high-first traces.
                old, = [v for v in dev if v['mean_order']=='down' and v['arm']==arm]
                assert old['exact_ids'] == 'True' and int(old['kept']) == len(kept)
                assert sum(int(old[k]) for k in ('at_pivot','other_below_or_equal',
                                  'other_above','other_incomparable')) == len(prior-kept)
                actions, final = int(old['at_pivot']), 0
            else:
                actions, final = count_actions(orders, audit, tag, arm, X, U, prior, kept, h[tag], checker)
            r[arm+'_groups'] = actions
            r[arm+'_individual'] = final
            r[arm+'_total'] = actions+final
        assert r['dominance_total'] >= M
        r['below_bound'] = M-r['ceiling_total']
        print(tag, 'maximal', M, 'dominance', r['dominance_total'], 'ceiling', r['ceiling_total'])
        rows.append(r)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orders', type=Path, default=ROOT / 'nycorders' / 'measured')
    p.add_argument('--development', type=Path, default=ROOT / 'nycorders' / 'development' / 'run')
    p.add_argument('--out', type=Path, default=ROOT / 'frontier.csv')
    p.add_argument('--write', action='store_true')
    args = p.parse_args()
    result = compute(args.orders, args.development)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=result[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(result)
    if args.write:
        args.out.write_text(text.getvalue())
    assert args.out.read_text() == text.getvalue()
    print('Verified maximality, exclusion coverage and counts in', args.out.name)
