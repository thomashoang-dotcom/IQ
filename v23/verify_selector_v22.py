#!/usr/bin/env python3
"""Reproduce the NYC 2023 selector diagnostic from the IQ repository.

    python3 verify_selector_v22.py /path/to/IQ

Python standard library only. Work counts refer to the v17 adaptive verifier,
with one visit per (candidate, live branch) before refinement. A visit solves
one joint LP. This excludes screening, auxiliary witness LPs and refinement.
Rows are checked against the follow-up records. Each distinct ordered history
is solved once in the archive and weighted once per matching session here.
For a numerical proof audit run experiments/v17/adaptive/run.py --verify
with the repository's pinned environment. This script checks the accounting.
"""
import csv, gzip, hashlib, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path

if not __debug__ or len(sys.argv) != 2:
    raise SystemExit("Usage: python3 verify_selector_v22.py /path/to/IQ")
root = Path(sys.argv[1]).resolve()
exp = root / "experiments"
db = exp / "v17/adaptive/measured"
arms = ("random", "reinforce", "entropy")
checksums = {k: h for h,k in (s.split("  ",1) for s in (root/"SHA256SUMS").read_text().splitlines())}

def read(path):
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == checksums[path.relative_to(root).as_posix()], path
    if path.suffix == ".csv":
        return list(csv.DictReader(b.decode().splitlines()))
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)

X = read(exp/"transfer/fixture.json")["X"]
order = sorted(range(len(X)), key=lambda i: sum(X[i])/4)
prior = set(read(exp/"cert23/measured/range.gz")["proofs"]["pre"])
assert len(prior) == 63 and len(X) == 128

def lower(x,k):
    a,b = x.as_integer_ratio()
    return math.isqrt((a**k << 64) // b**k)

V = [[{k: lower(x,k) for k in (1,2,3)} for x in row] for row in X]

def count(H,r):
    # Reconstruct pivot visits, including those returning no cut or witness.
    assert r["arm"] == "omit_share" and not any(r["conflict"])
    branches = [H[:i] + H[i+1:] for i in range(len(H))]
    live = [prior.copy() for _ in H]
    seen = set()
    ops = iter(z[1:] for z in r["ops"] if z[3] in ("cut","profile"))
    op = next(ops,None)
    tests = cuts = 0
    for x in order:
        if x in seen:
            continue
        for i,B in enumerate(branches):
            if x not in live[i]:
                continue
            tests += 1
            if not op or op[:2] != [i,x]:
                continue
            if op[2] == "profile":
                powers,w = op[3]
                score = [sum(a[p]*t for a,p,t in zip(row,powers,w)) for row in V]
                assert all(s*(score[a]-score[b]) > sum(w) for a,b,s in B)
                seen.update(j for j,v in enumerate(score) if 21*v > 20*(max(score)+sum(w)))
                assert x in seen
                op = next(ops,None)
                break
            cuts += 1
            corner,_,lam = op[3:]
            support = [h for h,t in zip(B,lam) if t]
            mask = {a for a in prior if all(X[a][k] <= X[j][k] for k,j in enumerate(corner))}
            assert x in mask
            for j,h in enumerate(H):
                if h not in support:
                    live[j] -= mask
            op = next(ops,None)
    assert op is None and tests == r["tests"]
    assert seen <= set(r["seen"]) <= set(r["outer"]) <= set.union(*live)
    return tests,cuts

def sessions(name):
    rows = [r for r in read(db/name) if r["condition"] == "clean" and r["output"] == "protected"]
    assert len(rows) == 108
    return {(r["truth"],r["seed"],r["arm"]):r for r in rows}

primary, final = sessions("cases.csv"), sessions("secondary_cases.csv")
assert primary.keys() == final.keys() and len(primary) == 108
records, cache = defaultdict(dict), {}
for (truth,seed,arm),row in sorted(primary.items()):
    assert row["dataset"] == "NYC_2023" and row["full"] == "1"
    ref = read(exp/f"v16/selector/measured/adaptive/i{int(row['index']):02d}.json.gz")
    assert (ref["truth"],str(ref["seed"])) == (truth,seed)
    z, = [z for z in ref["records"] if z["arm"] == arm and z["cap"] == 80]
    assert [z[k] for k in ("charged_turns","range_questions","comparisons","ties","abstentions","volunteered")] == [15,1,14,0,0,0]
    h = row["history"]
    assert h == hashlib.sha256(json.dumps(z["transcript"],separators=(",",":")).encode()).hexdigest()
    if h not in cache:
        proof = read(db/f"proofs/{h}.gz")
        assert proof["history"] == z["transcript"]
        r = proof["omit_share"]
        cache[h] = r["outer"],count(proof["history"],r)
    ids,(tests,cuts) = cache[h]
    closed = final[truth,seed,arm]
    assert closed["history"] == h and closed["exact"] == closed["full"] == "1"
    assert row["ids"] == closed["ids"] == " ".join(map(str,ids))
    records[truth,seed][arm] = len(ids),tests,cuts
assert len(cache) == 76 and len(records) == 36
assert all(set(v) == set(arms) for v in records.values())
assert sum(int(r["unresolved"]) for r in primary.values()) == 1
assert {s for t,s in records if t=="linear"} == {s for t,s in records if t=="nonlinear"}
print(f"{len(records)} paired sessions, {len(cache)} distinct histories. One later witness, no changed IDs.")
for family in ("linear","nonlinear","both"):
    block = [v for (t,s),v in records.items() if family in (t,"both")]
    print(f"\n{family}   n={len(block)}   mean protected rows, candidate LPs, accepted cuts")
    for a in arms:
        print(f"  {a:12s}", *(f"{statistics.mean(r[a][j] for r in block):7.2f}" for j in range(3)))
    for a,b in (("entropy","reinforce"),("entropy","random"),("reinforce","random")):
        print(f"  {a} vs {b}   fewer rows AND more LPs:",
              sum(r[a][0]<r[b][0] and r[a][1]>r[b][1] for r in block))
