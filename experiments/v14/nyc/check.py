"""Replay NYC proofs and masks, without the LP solver or search code.

Run python3 -B check.py for the full archived run. For a fresh output use
--results DIRECTORY and add --smoke if the search used --smoke.
Only the first repetition stores proofs. Timings are outside the proof.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import isqrt
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O and -OO.")
BASE = Path(__file__).resolve().parent
ROWS = range(17167)
ATTR = range(4)


def load(path, digest=None):
    raw = path.read_bytes()
    if digest:
        assert hashlib.sha256(raw).hexdigest() == digest, path
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def read_csv(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def row(i):
    return type(i) is int and i in ROWS


def masses(data):
    assert isinstance(data, dict) and data
    assert all(str(int(k)) == k and row(int(k)) and type(m) is int and m > 0
               for k, m in data.items())
    return {int(k): m for k, m in data.items()}


def weights(w):
    assert len(w) == 4 and all(type(v) is int and v >= 0 for v in w) and sum(w) > 0
    return w


@lru_cache(None)
def floor_power(z, k, bits):
    # floor(2^bits z^(k/2)) directly from the catalog's exact binary64 value.
    a, b = z.as_integer_ratio()
    return isqrt((a**k << (2*bits)) // b**k)


def scores(values, w):
    a, b, c, d = weights(w)
    return [a*x + b*y + c*z + d*t for x, y, z, t in values]


def range_mask(record, V, rival):
    # A low-power witness suffices for inclusion. Exclusions use the
    # range-only endpoint theorem with a strict rival mixture in all columns.
    lower = [tuple(col[0] for col in vector) for vector in V]
    ceilings = [max(col)+1 for col in zip(*lower)]
    retained = set()
    extras = record["masses"].copy()
    for x, low in enumerate(lower):
        if any(21*low[j] > 20*ceilings[j] for j in ATTR):
            retained.add(x)
        elif all(20*lower[rival][j] > 21*(low[j]+1) for j in ATTR):
            continue
        else:
            proof = extras.pop(str(x))
            if isinstance(proof, list):
                s = scores(lower, proof)
                assert 21*s[x] > 20*(max(s)+sum(proof)), x
                retained.add(x)
            else:
                pi = masses(proof)
                for j in ATTR:
                    lhs = sum(m*lower[i][j] for i, m in pi.items())
                    assert 20*lhs > 21*sum(pi.values())*(low[j]+1), (x, j)
    assert not extras and sorted(retained) == record["pre"]
    return retained


def witness(profile, V, history):
    p, w = profile
    assert len(p) == 4 and all(type(v) is int and 1 <= v <= 3 for v in p)
    a, b, c, d = (i-1 for i in p)
    v = ((r[0][a], r[1][b], r[2][c], r[3][d]) for r in V)
    s = scores(v, w)
    error = sum(w)
    for i, j, sign in history:
        assert sign*(s[i]-s[j]) > error, (i, j, sign)
    limit = 20*(max(s)+error)
    return {x for x in ROWS if 21*s[x] > limit}


def check_column(coefficients):
    # The net coefficient of each equal base is exact. Enclose each
    # monotone term on [1/2, 3/2] with 112 fractional bits. At a midpoint
    # the exact value is the geometric mean of the endpoint values.
    terms = [(z, m) for z, m in coefficients.items() if m and z]
    assert terms
    def endpoint(k):
        v = [floor_power(z, k, 112) for z, _ in terms]
        return [(q, q+1) for q in v]
    stack = [(endpoint(1), endpoint(3), 0)]
    while stack:
        left, right, depth = stack.pop()
        bound = sum(m*(right[i][0] if m > 0 else left[i][1])
                    for i, (_, m) in enumerate(terms))
        if bound > 0:
            continue
        assert depth < 28, "Strict positivity was not established"
        mid = [(isqrt(a*c), isqrt(b*d)+1) for (a,b), (c,d) in zip(left, right)]
        stack.extend(((left, mid, depth+1), (mid, right, depth+1)))


def check_cut(X, history, cut, pi, lam):
    assert len(cut) == 4 and all(map(row, cut))
    assert len(lam) == 14 and all(type(v) is int and v >= 0 for v in lam)
    ceiling = tuple(X[cut[j]][j] for j in ATTR)
    for j, z in enumerate(ceiling):
        coef = defaultdict(int)
        coef[z] -= 21*sum(pi.values())
        for r, m in pi.items():
            coef[X[r][j]] += 20*m
        for (a, b, sign), m in zip(history, lam):
            coef[X[a][j]] -= 20*sign*m
            coef[X[b][j]] += 20*sign*m
        check_column(coef)
    return ceiling


def replay(X, V, history, method, pre, rival, record, log):
    assert len(history) == 14 and all(row(i) and row(j) and s in (-1, 1)
                                      for i, j, s in history)
    first = [r for r in log if int(r["rep"]) == 1]
    single, = [r for r in first if r["stage"] == "single"]
    kept, seen = set(pre), set()
    proofs = profiles = 0
    states = [(len(kept), 0, len(kept), 0, 0)]
    for n, (kind, x, *payload) in enumerate(record["objects"], 1):
        assert row(x) and x in kept and x not in seen, (n, x)
        if kind == "witness":
            obj, = payload
            members = witness(obj, V, history)
            assert x in members and members <= kept, (n, x)
            seen.update(members)
            profiles += 1
        else:
            assert kind == "exclude"
            cut, allocation, lam = payload
            pi = masses(allocation)
            if n <= int(single["proofs"])+int(single["profiles"]):
                assert set(pi) == {rival}
            a, b, c, d = check_cut(X, history, cut, pi, lam)
            if method == "row":
                assert cut == [x]*4
                kept.remove(x)
            else:
                # All coordinates have positive powers, so membership in
                # this closed lower box transfers the same strict exclusion.
                kept = {i for i in kept if X[i][0] > a or X[i][1] > b
                        or X[i][2] > c or X[i][3] > d}
            assert x not in kept and seen <= kept, (n, x)
            proofs += 1
        states.append((len(kept), len(seen), len(kept)-len(seen), proofs, profiles))
    assert sorted(kept) == record["kept"] and sorted(seen) == record["witnessed"]
    fields = ("kept", "witnessed", "unresolved", "proofs", "profiles")
    assert first[0]["stage"] == "range" and first[-1]["stage"] == "joint"
    for r in first:
        values = tuple(int(r[k]) for k in fields)
        assert states[values[3]+values[4]] == values, r
    for r in log:
        if r["stage"] == "joint":
            assert tuple(int(r[k]) for k in fields[:3]) == states[-1][:3], r
    assert len(record["objects"]) == int(first[-1]["proofs"])+int(first[-1]["profiles"])
    return kept, seen, proofs, profiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=BASE/"results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = args.results
    data = load(BASE/"proof/catalog.json",
                "da4abe889d28fd21571d347fb24f01a6242b0a384deccb2554fa1815ee2c8f90")
    h = load(BASE/"histories.json",
             "91289f012a7a70558ccff653d522e2a06c9987d4ac83954041bdfcebeb34256a")
    X = data["X"]
    assert h["s84031"] == data["history"] and len(X) == len(ROWS)
    assert all(len(r) == 4 and all(type(z) is float and 0 <= z <= 1 for z in r) for r in X)
    rival = max(ROWS, key=lambda i: min(X[i]))
    V = [[tuple(floor_power(z, k, 32) for k in (1,2,3)) for z in r] for r in X]
    record = load(out/"range.json.gz")
    pre = range_mask(record, V, rival)
    for r in read_csv(out/"preprocess.csv"):
        assert int(r["range_kept"]) == int(r["range_possible"]) == len(pre)
        assert int(r["exceptional_proofs"]) == len(record["masses"])
    print("Range-only possible:", len(pre), "of", len(ROWS), flush=True)
    jobs = [("s84031", "box")]
    if not args.smoke:
        jobs += [("s84031", "row")] + [(tag, "box") for tag in h if tag != "s84031"]
    log = read_csv(out/"times.csv")
    masks = {}
    for tag, method in jobs:
        name = tag+"_"+method
        rows = [r for r in log if (r["history"], r["method"]) == (tag, method)]
        result = replay(X, V, h[tag], method, pre, rival, load(out/(name+".json.gz")), rows)
        kept, seen, proofs, profiles = result
        masks[name] = (kept, seen)
        print(f"{name}: kept={len(kept)} witnessed={len(seen)} unresolved={len(kept-seen)} "
              f"exclusions={proofs} profiles={profiles}", flush=True)

    # Compare with independent saved s84031 labels and check archived target
    # containment only after replay. Neither source guided the certificates.
    ref = read_csv(BASE/"proof/nyc_rows.csv")
    assert pre == {int(r["row_index"]) for r in ref if r["range_possible"] == "1"}
    possible = {int(r["row_index"]) for r in ref if r["classification"] == "possible"}
    for name in masks:
        if name.startswith("s84031_"):
            assert masks[name] == (possible, possible)
    evaluation = load(BASE/"evaluation.json",
                      "af50237bb0161a84ab95d19f16db1baccef1d3dff29ce0997834f628cc2640c8")
    count = 0
    for case in evaluation.values():
        name = case["history"]+"_box"
        if name in masks:
            assert set(case["targets"]) <= masks[name][0], name
            count += 1
    assert count == (5 if args.smoke else 11)
    print(f"Verified first-run proofs and masks. Archived targets retained in {count} cases.")


if __name__ == "__main__":
    main()
