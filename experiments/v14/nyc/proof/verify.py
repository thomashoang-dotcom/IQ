"""Verify the retrospective NYC classification for IQ v13, section 7.1.

Python 3.10+, standard library only. Run python verify.py --csv rows.csv
to write the row classification to a new file. Optionally add --archive PATH
to compare the included inputs with the original three-experiment ZIP.
"""
from pathlib import Path
from collections import Counter
from math import isqrt
import argparse, base64, csv, gzip, hashlib, json, sys, zipfile

if not __debug__:
    raise SystemExit("Assertions must be enabled. Omit -O and -OO.")
ROOT = Path(__file__).resolve().parent
SCALE = 1 << 96
N = 17167
D = set(range(N))
FEATURES = range(4)
RAW_SHA = "9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3"
INPUT_SHA = "da4abe889d28fd21571d347fb24f01a6242b0a384deccb2554fa1815ee2c8f90"
PROOF_SHA = "34878649f5ffea55c6782445acf0e8f657f41a0d9148c251299db8ab63882ed2"


def load(name, expected):
    data = (ROOT / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected, name
    return json.loads(data)


def compare_archive(path, data):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == RAW_SHA, "Expected the original three-experiment export."
    with zipfile.ZipFile(path) as archive:
        for label in ("linear", "mild", "strong_concave", "strong_convex", "mixed"):
            prefix = f"raw/stress_nyc_s84031_{label}/"

            def fetch(name):
                envelope = gzip.decompress(archive.read(prefix + name + ".json.gz"))
                return json.loads(envelope.split(b"\n", 1)[1])

            case, result = fetch("inputs"), fetch("IQ-Full")
            assert case["key"] == result["input_key"]
            assert case["case"]["opening"] == "neutral" and case["case"]["trusted"]
            assert case["range_answer"] == "All of my attribute powers lie between 0.5 and 1.5."
            assert case["features"] == data["X"]
            arm = result["arm"]
            assert [[t["i"], t["j"], t["answer"]] for t in arm["transcript"]] == data["history"]
            snap = arm["snapshots"]["15"]
            row = next(obj for obj in snap["rows"] if obj["output"] == "point")
            assert row["epsilon"] == 0.05 and row["charged_turns"] == 15
            assert row["range_questions"] == 1 and row["comparisons"] == 14
            assert row["volunteered"] == row["abstentions"] == row["ties"] == row["clarifications"] == 0
            assert snap["ranked10"][0] == 1157 and row["top1_exact"]
            for key in ("outer", "point"):
                bits = base64.b64decode(snap["packed"][key], validate=True)
                assert [i for i in range(N) if (bits[i//8] >> (i%8)) & 1] == data[key]
    print("All five stored NYC interviews match the supplied catalog, choices and masks.")


def power_bounds(x):
    # Each interval encloses SCALE times a value at p = 1/2, 1 or 3/2.
    assert type(x) is float and 0 <= x <= 1
    a, b = x.as_integer_ratio()
    assert SCALE % b == 0
    v = a * (SCALE // b)
    half = isqrt(v * SCALE)
    three = isqrt((v**3) // SCALE)
    return ((half, half + 1), (v, v), (three, three + 1))


def scores(profile, bounds, choices):
    # Scale and total weight cancel out of each inequality.
    powers, mass = profile
    assert len(powers) == len(mass) == 4
    assert all(type(p) is int and 1 <= p <= 3 for p in powers)
    assert all(type(w) is int and w >= 0 for w in mass) and sum(mass) > 0
    lo, hi = [], []
    for row in bounds:
        terms = [row[j][powers[j]-1] for j in FEATURES]
        lo.append(sum(mass[j] * terms[j][0] for j in FEATURES))
        hi.append(sum(mass[j] * terms[j][1] for j in FEATURES))
    assert all(lo[a] > hi[b] for a, b in choices), "Inconsistent witness"
    return lo, hi


def positive(coef, left, right, depth=32):
    # A feature in [0,1] decreases or stays constant as its power increases.
    lower = sum(c * (r[0] if c > 0 else l[1]) for c, l, r in zip(coef, left, right))
    if lower > 0:
        return
    assert depth > 0, "Power interval unresolved"
    mid = [(isqrt(l[0]*r[0]), isqrt(l[1]*r[1])+1) for l, r in zip(left, right)]
    positive(coef, left, mid, depth-1)
    positive(coef, mid, right, depth-1)


def exclusion(x, proof, bounds, choices):
    # Both sets of multipliers have common denominator sum(pi.values()).
    pi, lam = ({int(k): v for k, v in group.items()} for group in proof)
    assert pi and set(pi) <= D and set(lam) <= set(range(len(choices)))
    assert all(type(v) is int and v > 0 for v in [*pi.values(), *lam.values()])
    signed = Counter({q: 20 * v for q, v in pi.items()})
    signed[x] -= 21 * sum(pi.values())
    for t, value in lam.items():
        a, b = choices[t]
        signed[a] -= 20 * value
        signed[b] += 20 * value
    ids = [k for k in signed if signed[k] != 0]
    coef = [signed[k] for k in ids]
    for j in FEATURES:
        start = [bounds[k][j][0] for k in ids]
        end = [bounds[k][j][2] for k in ids]
        positive(coef, start, end)
    return len(pi)


def range_membership(bounds, q):
    """Theorem 2.4. Check both sides at the lower power, without answers."""
    saved = load("range.json", "22ba3fe7ee1ef2d918609d6b75ff30e949e5ca5a4b449c04839fb18434b2073d")
    low = [[z[0][0] for z in row] for row in bounds]
    high = [[z[0][1] for z in row] for row in bounds]
    maxima = [max(row[j] for row in high) for j in FEATURES]
    pre = set()
    assert set(map(int, saved)) <= D
    for x in D:
        if str(x) not in saved:
            if any(21 * low[x][j] > 20 * maxima[j] for j in FEATURES):
                pre.add(x)
            else:
                assert all(20 * low[q][j] > 21 * high[x][j] for j in FEATURES)
            continue
        proposal = saved[str(x)]
        if isinstance(proposal, list):
            a,b,c,d = proposal
            assert all(type(v) is int and v >= 0 for v in proposal) and sum(proposal) > 0
            upper = max(a*u + b*v + c*w + d*y for u,v,w,y in high)
            assert 21*sum(k*w for k,w in zip(low[x], proposal)) > 20*upper
            pre.add(x)
        else:
            pi = {int(k): v for k,v in proposal.items()}
            assert pi and set(pi) <= D and all(type(m) is int and m > 0 for m in pi.values())
            for j in FEATURES:
                assert 20*sum(m*low[k][j] for k,m in pi.items()) > 21*sum(pi.values())*high[x][j]
    return pre


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    data = load("catalog.json", INPUT_SHA)
    if args.archive:
        compare_archive(args.archive, data)
    objects = load("proofs.json", PROOF_SHA)
    assert len(data["X"]) == N and all(len(r) == 4 for r in data["X"])
    bounds = [[power_bounds(x) for x in row] for row in data["X"]]
    assert all(a in D and b in D and sign in (1, -1) for a, b, sign in data["history"])
    choices = [(a,b) if s > 0 else (b,a) for a,b,s in data["history"]]
    assert len(choices) == 14
    outer, point = set(data["outer"]), set(data["point"])
    assert outer <= D and len(outer) == 5970 and len(point) == 5
    profiles = objects["witnesses"]
    assert profiles[0] == [[1,1,1,1],[5,2000,1,300]]
    witnessed = {}
    checked = []
    for idx, profile in enumerate(profiles):
        lo, hi = scores(profile, bounds, choices)
        checked.append((lo, hi))
        best_hi, best_lo = max(hi), max(lo)
        targets = {x for x in D if 21 * lo[x] > 20 * best_hi}
        assert all(21 * hi[x] < 20 * best_lo for x in D - targets)
        if idx == 0:
            assert lo[1157] > max(hi[x] for x in D if x != 1157)
            assert len(targets) == 649
            print("First witness has 649 qualifying rows and unique favorite 1157.")
        for x in targets:
            witnessed.setdefault(x, idx)
    possible = set(witnessed)
    print(f"{len(profiles)} compatible profiles witness {len(possible):,} distinct rows.")
    single, mixed = set(), set()
    excluded = {int(k): v for k, v in objects["exclusions"].items()}
    assert set(excluded) <= D - possible
    q = objects["simple_rival"]
    assert q in D
    for x in sorted(D - possible):
        if x in excluded:
            try:
                nr = exclusion(x, excluded[x], bounds, choices)
            except AssertionError as exc:
                raise AssertionError(f"Exclusion of row {x} failed") from exc
            (single if nr == 1 else mixed).add(x)
        else:
            # This competitor wins even if each coordinate uses its worst endpoint.
            assert all(20*bounds[q][j][2][0] > 21*bounds[x][j][0][1] for j in FEATURES)
            single.add(x)
    assert single | mixed == D - possible and not single & mixed
    assert possible <= outer
    print(f"Single-rival proofs exclude {len(single):,} rows. Mixtures exclude {len(mixed)} more.")
    assert set(map(int, objects["counterexamples"])) == mixed
    maxima = [max(row[j][0][1] for row in bounds) for j in FEATURES]
    for x in mixed:
        # At least one coordinate alone at p = 1/2 suffices before comparisons.
        assert any(21*bounds[x][j][0][0] > 20*maxima[j] for j in FEATURES)
        unresolved = D.copy()
        for lo, hi in checked + [scores(v, bounds, choices) for v in objects["counterexamples"][str(x)]]:
            unresolved = {r for r in unresolved if 20 * hi[r] >= 21 * lo[x]}
        assert not unresolved, (x, unresolved)
    pre = range_membership(bounds, q)
    assert possible | mixed <= pre
    assert mixed <= outer
    print(f"Range only: {len(pre):,} possible. After all answers: {len(possible):,} possible.")
    print(f"Online intersection with range-possible: {len(outer & pre):,}.")
    print(f"Range alone rejects {len(outer - pre)} online survivors. Among the rest,")
    print(f"{len(outer & pre & single):,} have one-rival exclusions and {len(outer & mixed)} need several.")
    print("For every mixture row, all individual rivals have verified counterexamples.")
    print(f"Of {len(outer):,} online survivors, {len(outer - possible):,} are impossible.")
    print(f"Breakdown: {len(single & outer):,} admit one rival, {len(mixed & outer)} require more.")
    print(f"Point set: {len(point & possible)} possible rows of {len(point)}.")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row_index","online_outer","point","range_possible","classification","witness_index"])
            for x in range(N):
                label = "possible" if x in possible else "single_rival" if x in single else "multiple_rivals"
                writer.writerow([x,int(x in outer),int(x in point),int(x in pre),label,witnessed.get(x,"")])
    print("Verified. This is a fixed-transcript audit, with no online timing claim.")


if __name__ == "__main__":
    main()
