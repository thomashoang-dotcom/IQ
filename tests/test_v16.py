"""Independent checks of the recorded v16 studies. Only the standard library is needed."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
import unittest

EXP = Path(__file__).resolve().parents[1] / "experiments"
V16 = EXP / "v16"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def group(records, *fields):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[f] for f in fields)].append(row)
    return result


def direction(a, b):
    return "tie" if abs(a - b) <= 1e-12 else "lower" if a < b else "higher"


class StudyTests(unittest.TestCase):
    def check_alpha(self, summary, eligible, joint, tie="tie", means=("left_mean", "right_mean")):
        self.assertEqual((int(summary["eligible"]), int(summary["joint"])), (eligible, len(joint)))
        counts = Counter(direction(a, b) for a, b in joint)
        for name in ("lower", "tie", "higher"):
            self.assertEqual(int(summary[tie if name == "tie" else name]), counts[name])
        for i, name in enumerate(means):
            if joint:
                self.assertAlmostEqual(float(summary[name]), fmean(p[i] for p in joint), 12)
            else:
                self.assertEqual(summary[name], "")

    def test_core_distinct_orders_and_range(self):
        root = V16 / "core/measured"
        records = json.loads((EXP / "v14/batch/data/histories.json").read_bytes())
        ids = {r["case_id"]: (r["matrix"], json.dumps(r["history"], sort_keys=True))
               for r in records}
        fractions = defaultdict(dict)
        selected = set()
        for r in rows(EXP / "orders/measured/cases.csv"):
            if r["unit"] == "LP" and r["budget"] == "36":
                self.assertEqual(r["misses"], "0")
                selected.add(r["case_id"])
                by_arm = fractions[ids[r["case_id"]]]
                value = float(r["fraction"])
                self.assertEqual(by_arm.setdefault(r["arm"], value), value)
        self.assertEqual((len(selected), len(fractions)), (54, 36))
        comparisons = rows(root / "orders.csv")
        self.assertEqual(len(comparisons), 3)
        for s in comparisons:
            pairs = [(a[s["ceilings"]], a[s["dominance"]]) for a in fractions.values()]
            self.assertEqual(int(s["distinct"]), len(pairs))
            self.assertAlmostEqual(float(s["mean_left"]), fmean(x for x, y in pairs))
            self.assertAlmostEqual(float(s["mean_right"]), fmean(y for x, y in pairs))
            counts = Counter(direction(x, y) for x, y in pairs)
            for k in ("lower", "tie", "higher"):
                self.assertEqual(int(s[k]), counts[k])
        ranges = rows(root / "range.csv")
        # The range audit includes the extra controlled synthetic fixture.
        self.assertEqual(len(ranges), 28)
        self.assertEqual({r["matrix"] for r in ranges}, {m for m, h in ids.values()})
        for r in ranges:
            self.assertEqual((r["unknown"], r["changes"]), ("0", "0"))

    def test_tree_construction(self):
        data = rows(V16 / "tree/measured/construction.csv")
        self.assertEqual(len({(r["m"], r["leaf"]) for r in data}), 45)
        for r in data:
            self.assertEqual(int(r["catalog_rows"]), 2 * int(r["m"]) + 2)
            self.assertEqual((r["static_minimum"], r["checked_ceiling"]), (r["m"], "1"))

    def test_tree_quality_by_case_cost_by_history(self):
        for folder, n, distinct, arms in (("", 6, 5, 6), ("pilot", 36, 31, 3)):
            root = V16 / "tree/measured" / folder
            quality = rows(root / "quality.csv")
            cases = group(quality, "case")
            self.assertEqual((len(cases), len(group(quality, "history"))), (n, distinct))
            for g in cases.values():
                self.assertEqual(len({r["arm"] for r in g}), arms)
                self.assertEqual(len({(r["retained"], r["alpha"]) for r in g}), 1)
                for r in g:
                    self.assertEqual((r["range_responses"], r["comparisons"], r["turns"]),
                                     ("1", "14", "15"))
                    self.assertEqual((r["misses"], r["joint"]), ("0", "1"))
            for s in rows(root / "paired_alpha.csv"):
                values = [float(g[0]["alpha"]) for g in cases.values() if g[0]["truth"] == s["truth"]]
                self.assertEqual(len(values), n // 2)
                self.assertEqual([int(s[k]) for k in ("eligible", "joint", "tie")], [n // 2] * 3)
                self.assertAlmostEqual(float(s["common_alpha"]), fmean(values), 12)
            trials = group(rows(root / "trials.csv"), "arm", "history")
            self.assertEqual(len(trials), 3 * distinct)
            for s in rows(root / "totals.csv"):
                if s.get("batch") == "sensitivity":
                    continue
                groups = [g for (arm, _), g in trials.items() if arm == s["arm"]]
                self.assertEqual(len(groups), distinct)
                for g in groups:
                    self.assertEqual(len(g), 3)
                    for r in g:
                        self.assertEqual(r["unresolved"], "0")
                        self.assertEqual(int(r["node_tests"]), int(r["node_cuts"]) + int(r["node_failed"]))
                total = sum(median(float(r["cached_s"]) for r in g) for g in groups)
                self.assertAlmostEqual(float(s["cached_s"]), total, 10)

    def test_selector_fixed_and_adaptive(self):
        root = V16 / "selector/measured"
        data = rows(root / "cases.csv")
        self.assertEqual(len(data), 1080)
        for r in data:
            self.assertEqual(r["turns"], "15")
            self.assertEqual(int(r["full"]), int(r["misses"] == "0"))
        fixed = [r for r in data if r["phase"] == "fixed"]
        for cap, failures in (("12", 792), ("80", 0)):
            points = [r for r in fixed if r["output"] == "point" and r["cap"] == cap]
            self.assertEqual(len(points), 108)
            self.assertEqual(sum(int(r["final_aux_fail"]) for r in points), failures)
            self.assertTrue(all(r["set_changed_12"] == "0" for r in points))
        self.assertEqual(sum(int(r["set_changed_12"]) for r in fixed if r["cap"] == "80"), 4)
        adaptive = [r for r in data if r["output"] == "verified"]
        self.assertEqual(len(adaptive), 216)
        self.assertEqual(len(group(adaptive, "history")), 98)
        experiments = group(adaptive, "seed", "truth", "arm")
        self.assertEqual(len(experiments), 108)
        changed = Counter()
        for (_, _, arm), g in experiments.items():
            self.assertEqual(sorted(r["cap"] for r in g), ["12", "80"])
            changed[arm] += g[0]["history"] != g[1]["history"]
        self.assertEqual(changed["entropy"], 14)
        features = json.loads((EXP / "transfer/fixture.json").read_bytes())["X"]
        profiles = json.loads((EXP / "transfer/interviews.json").read_bytes())
        scores = {(str(p["seed"]), p["truth"]): p["scores"] for p in profiles}
        for (digest,), g in group(adaptive, "history").items():
            entry = json.loads(gzip.decompress((root / "proofs" / (digest + ".json.gz")).read_bytes()))
            h = entry["transcript"]
            self.assertEqual(hashlib.sha256(json.dumps(h, separators=(",", ":")).encode()).hexdigest(), digest)
            self.assertEqual((len(h), len({tuple(sorted((i, j))) for i, j, _ in h})), (14, 14))
            for i, j, _ in h:
                delta = [x - y for x, y in zip(features[i], features[j])]
                self.assertTrue(any(delta) and min(delta) <= 1e-7 and max(delta) >= -1e-7)
            kept = set(entry["record"]["kept"])
            self.assertEqual(kept, set(entry["record"]["seen"]))
            for r in g:
                y = scores[r["seed"], r["truth"]]
                targets = {k for k, v in enumerate(y) if 1.05 * v >= max(y) - 1e-12}
                self.assertTrue(targets <= kept)
                self.assertEqual((int(r["size"]), r["misses"], r["unresolved"]), (len(kept), "0", "0"))

    def test_selector_joint_alpha_only(self):
        root = V16 / "selector/measured"
        fields = ("dataset", "phase", "truth", "output", "left", "left_cap", "right", "right_cap")
        pairs = group(rows(root / "pairs.csv"), *fields)
        self.assertEqual(len(pairs), 90)
        for s in rows(root / "paired_alpha.csv"):
            g = pairs.pop(tuple(s[k] for k in fields))
            self.assertEqual((len(g), len({r["seed"] for r in g})), (18, 18))
            joint = []
            for r in g:
                covered = r["left_misses"] == r["right_misses"] == "0"
                self.assertEqual((r["eligible"], int(r["joint"])), ("1", int(covered)))
                if covered:
                    a, b = float(r["left_alpha"]), float(r["right_alpha"])
                    joint.append((a, b))
                    self.assertEqual(r["comparison"], direction(a, b))
                else:
                    self.assertEqual((r["left_alpha"], r["right_alpha"], r["comparison"]), ("", "", ""))
            self.check_alpha(s, len(g), joint, means=("left_alpha", "right_alpha"))
        self.assertFalse(pairs)

    def test_reversals_and_joint_coverage(self):
        for name, method, misses, count in (("robust", "arm", "missed", 720),
                                             ("refined", "method", "misses", 180)):
            root = V16 / name / "measured"
            data = rows(root / "cases.csv")
            self.assertEqual(len(data), count)
            for r in data:
                self.assertEqual(r["turns"], "15")
                self.assertEqual(bool(r["alpha"]), r[misses] == "0")
                self.assertEqual(int(r["full"]), int(r[misses] == "0"))
                if r[method] in ("reuse", "plain", "union", "clean"):
                    self.assertEqual(r[misses], "0")
                if name == "refined":
                    self.assertEqual(int(r["retained"]), int(r["verified"]) + int(r["unresolved"]))
                    self.assertEqual(int(r["exact"]), int(r["unresolved"] == "0"))
            bad = [r for r in data if r["cohort"] == "archive" and r.get("condition", r[method]) == "last"
                   and r[misses] != "0"]
            digest = "case_digest" if name == "robust" else "history"
            self.assertEqual((len(bad), len(group(bad, digest))), (2, 1))
            self.assertEqual(sum(int(r[misses]) for r in bad), 5 if name == "robust" else 9)
            for s in rows(root / "paired_alpha.csv"):
                g = [r for r in data if (r["cohort"], r["truth"], r.get("condition")) ==
                     (s["cohort"], s["truth"], s.get("condition"))]
                sessions = group(g, "session")
                self.assertEqual(len(sessions), 18 if s["cohort"] == "archive" else 12)
                joint = []
                for records in sessions.values():
                    values = {r[method]: r["alpha"] for r in records}
                    a, b = values[s["left"]], values[s["right"]]
                    if a and b:
                        joint.append((float(a), float(b)))
                self.check_alpha(s, len(sessions), joint, tie="tied")

    def test_robust_timing_counts_unique_histories(self):
        for folder, key, calls, total, n in (("", "case_digest", "calls", "lp_count", 206),
                                             ("cap", "digest", "lp", "total_lp", 88)):
            root = V16 / "robust/measured" / folder
            data = rows(root / "cases.csv")
            for s in rows(root / "cost.csv"):
                histories = group([r for r in data if r["arm"] == s["arm"]], key)
                self.assertEqual(len(histories), n)
                for g in histories.values():
                    self.assertEqual(len({(r[calls], r["seconds"]) for r in g}), 1)
                self.assertEqual(int(s[total]), sum(int(g[0][calls]) for g in histories.values()))
                self.assertAlmostEqual(float(s["total_s"]), sum(float(g[0]["seconds"])
                                                               for g in histories.values()), 9)

    def test_downstream_plans_and_cache(self):
        root = V16 / "downstream/measured"
        data = rows(root / "trials.csv")
        self.assertEqual(len(data), 288)
        for r in data:
            self.assertEqual((r["turns"], r["misses"]), ("15", "0"))
            self.assertTrue(r["alpha"])
            self.assertAlmostEqual(float(r["total_ms"]), int(r["total_ns"]) / 1e6)
        deterministic = [r for r in data if r["arm"] != "adaptive"]
        results = group(deterministic, "stage", "seed", "arm")
        for g in results.values():
            self.assertEqual(len(g), 6)
            self.assertEqual(len({(r["mask"], r["distances"], r["alpha"]) for r in g}), 1)
        for s in rows(root / "paired_alpha.csv"):
            joint = []
            for (stage, seed, arm), g in results.items():
                if stage == s["stage"] and arm == s["left"]:
                    left, right = g[0], results[stage, seed, s["right"]][0]
                    self.assertEqual(left["truth"], s["truth"])
                    joint.append((float(left["alpha"]), float(right["alpha"])))
            self.check_alpha(s, 3, joint)
        for s in rows(root / "summary.csv"):
            stage = s["stage"]
            subset = [r for r in data if r["arm"] == s["arm"] and r["plan"] == s["plan"]
                      and (r["stage"] == stage or (stage == "new_distinct" and
                           r["stage"] == "new" and r["cache"] != "answer"))]
            by_seed = group(subset, "seed")
            self.assertEqual(len(by_seed), 2 if stage == "new_distinct" else 3)
            self.assertEqual(len(subset), int(s["trials"]))
            # Cache hits count inputs, whereas verifications count individual trials.
            for g in by_seed.values():
                self.assertEqual(len({r["cache"] for r in g}), 1)
            hits = sum(g[0]["cache"] == "answer" for g in by_seed.values())
            self.assertEqual(int(s["answer_cache_hits"]), hits)
            self.assertEqual(int(s["verifications"]), sum(int(r["verify_used"] or 0) for r in subset))
            total = sum(median(float(r["total_ms"]) for r in g) for g in by_seed.values())
            self.assertAlmostEqual(float(s["sum_median_ms"]), total, 9)


if __name__ == "__main__":
    unittest.main()
