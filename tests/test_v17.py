"""Independent, standard-library checks of the v17 result and proof records."""
import csv
import gzip
import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


BASE = Path(__file__).resolve().parents[1] / "experiments/v17"


def table(study, name, folder=""):
    with (BASE / study / "measured" / folder / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def group(records, *fields):
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in fields)].append(r)
    return groups


class RevisionTests(unittest.TestCase):
    def alpha(self, summary, pairs, names=("left_mean", "right_mean")):
        valid = [(float(a), float(b)) for a, b in pairs if a and b]
        self.assertEqual(int(summary["eligible"]), len(pairs))
        self.assertEqual(int(summary["joint"]), len(valid))
        delta = [a - b for a, b in valid]
        self.assertEqual(int(summary["lower"]), sum(d < -1e-12 for d in delta))
        self.assertEqual(int(summary.get("tied", summary.get("tie"))), sum(abs(d) <= 1e-12 for d in delta))
        self.assertEqual(int(summary["higher"]), sum(d > 1e-12 for d in delta))
        for i, name in enumerate(names):
            if valid:
                self.assertAlmostEqual(float(summary[name]), fmean(x[i] for x in valid), 12)
            else:
                self.assertEqual(summary[name], "")

    def test_guard_thresholds_and_contradictions(self):
        data = table("guard", "threshold")
        self.assertEqual((len(data), sum(int(r["rows"]) for r in data)), (150, 413785))
        for r in data:
            self.assertEqual((r["changed"], r["rounded_changes"], r["tolerance_changes"]), ("0", "0", "0"))
            self.assertEqual(r["exact"], r["evaluator"])
            self.assertGreater(float(r["min_abs_gap"]), 1e-12)
        certs = json.loads((BASE / "guard/measured/contradictions.json").read_bytes())
        checks = group(table("branches", "conflicts"), "form")
        for form, n, impossible in (("reverse", 793, 204), ("omit", 741, 22)):
            g = checks[form,]
            self.assertEqual(len({r["branch"] for r in g}), n)
            rejected = {r["branch"] for r in g if int(r["impossible"])}
            self.assertEqual(len(rejected), impossible)
            if form == "reverse":
                self.assertEqual(rejected, set(certs))
                self.assertEqual(sum(int(r["old_open"]) > 0 for r in g if r["branch"] not in rejected), 12)
        for digest, obj in certs.items():
            self.assertEqual(hashlib.sha256(json.dumps(obj["history"]).encode()).hexdigest(), digest)
            m = obj["integer_multipliers"]
            self.assertEqual(len(m), 14)
            self.assertTrue(min(m) >= 0 and sum(m) > 0)

    def test_guard_union_and_new_search_ids(self):
        unions = table("guard", "unions")
        self.assertEqual((len(unions), sum(int(r["exact_old"]) for r in unions)), (60, 31))
        for s in table("guard", "summary"):
            rows = [r for r in unions if (r["cohort"], r["truth"]) == (s["cohort"], s["truth"])]
            self.alpha(s, [(r["alpha_new"], r["alpha_old"]) for r in rows], ("alpha_new", "alpha_old"))
            self.assertEqual(int(s["after_exact"]), len(rows))
            for key in ("old", "after"):
                self.assertAlmostEqual(float(s[key]), fmean(int(r[key]) for r in rows))
        truth = {r["buyer"]: set(r["final_ids"].split()) for r in unions}
        cases = table("branches", "cases")
        self.assertEqual(len(cases), 60 * 4 * 3 * 4)
        for r in cases:
            ids, seen = set(r["ids"].split()), set(r["witness_ids"].split())
            self.assertTrue(seen <= truth[r["session"]] <= ids)
            self.assertEqual((r["turns"], r["misses"]), ("15", "0"))
            self.assertEqual(int(r["exact"]), int(seen == ids))
            if r["limit"] == "finish":
                self.assertEqual(seen, ids)
        by = group(cases, "cohort", "arm", "limit")
        for s in table("branches", "deadlines"):
            g = by.pop((s["cohort"], s["arm"], s["limit"]))
            self.assertEqual(int(s["records"]), 3 * int(s["sessions"]))
            self.assertEqual(len(g), int(s["records"]))
            self.assertEqual(sum(int(r["exact"]) for r in g), int(s["exact"]))
            self.assertAlmostEqual(fmean(int(r["rows"]) for r in g), float(s["mean_rows"]))
        self.assertFalse(by)

    def test_time_to_exact_union(self):
        times = group(table("branches", "times"), "cohort", "arm")
        for s in table("branches", "summary"):
            histories = group(times.pop((s["cohort"], s["arm"])), "history")
            self.assertEqual(len(histories), 31 if s["cohort"] == "archive" else 22)
            self.assertEqual(len(histories), int(s["exact"]))
            for g in histories.values():
                self.assertEqual(sorted(int(r["trial"]) for r in g), [1, 2, 3])
                self.assertTrue(all(r["exact"] == "1" for r in g))
            values = [median(float(r["seconds"]) for r in g) for g in histories.values()]
            self.assertAlmostEqual(float(s["sum_s"]), sum(values), 9)
            self.assertAlmostEqual(float(s["median_s"]), median(values), 9)
            self.assertEqual(int(s["sum_tests"]), sum(median(int(r["tests"]) for r in g) for g in histories.values()))
        self.assertFalse(times)

    def test_narrower_interval_and_combined_cost(self):
        trials = table("cache", "trials")
        self.assertEqual(len(trials), 108)
        pairs = group(trials, "seed", "arm", "rep")
        for s in table("cache", "sequences"):
            runs = pairs.pop((s["seed"], s["arm"], s["rep"]))
            self.assertEqual({r["stage"] for r in runs}, {"first", "narrow"})
            self.assertEqual({r["rows"] for r in runs}, {s["rows"]})
            for r in runs:
                self.assertEqual((r["misses"], r["coverage"]), ("0", "1"))
                self.assertAlmostEqual(float(s[r["stage"]]), float(r["total_ms"]))
            cost = sum(float(r["total_ms"]) for r in runs)
            self.assertAlmostEqual(float(s["combined"]), cost)
            self.assertAlmostEqual(float(s["both_with_fit"]), cost + sum(float(r["fit_ms"]) for r in runs))
        self.assertFalse(pairs)
        for s in table("cache", "summary"):
            g = group([r for r in table("cache", "sequences") if r["arm"] == s["arm"]], "seed")
            self.assertEqual(len(g), 3)
            for k in ("rows", "first", "narrow", "combined", "both_with_fit"):
                self.assertAlmostEqual(float(s[k]), sum(median(float(r[k]) for r in v) for v in g.values()), 8)
        g = group(trials, "seed")
        for s in table("cache", "paired_alpha"):
            values = [{r["arm"]: r["alpha"] for r in items if r["stage"] == "narrow"} for items in g.values()]
            self.alpha(s, [(v[s["left"]], v[s["right"]]) for v in values], ("alpha_left", "alpha_right"))

    def test_adaptive_questions(self):
        questions = table("adaptive", "questions")
        self.assertEqual(len(questions), 36 * 3 * 3 * 14)
        for (_, _, scenario), q in group(questions, "index", "arm", "condition").items():
            self.assertEqual(sorted(int(r["question"]) for r in q), list(range(1, 15)))
            self.assertEqual(len({(r["a"], r["b"]) for r in q}), 14)
            for r in q:
                expected = r["truthful"]
                if r["question"] == "3" and scenario != "clean":
                    expected = "" if scenario == "abstain" else str(-int(expected))
                self.assertEqual(r["recorded"], expected)
                self.assertEqual(int(r["close"]), int(float(r["gap"]) <= 1 - 1 / 1.05))
        for s in table("adaptive", "gaps"):
            q = [r for r in questions if r["condition"] == s["condition"] and r["arm"] == s["arm"]
                 and s["truth"] in ("both", r["truth"])]
            self.assertEqual(len(q), int(s["pairs"]))
            self.assertEqual(sum(int(r["close"]) for r in q), int(s["close"]))
            self.assertAlmostEqual(median(float(r["gap"]) for r in q), float(s["median_gap"]))

    def test_adaptive_coverage_and_paired_alpha(self):
        for prefix, alpha_name in (("", "paired_alpha"), ("secondary_", "secondary_alpha")):
            data = table("adaptive", prefix + "cases")
            self.assertEqual(len(data), 36 * 3 * 3 * 4)
            by = defaultdict(dict)
            for r in data:
                self.assertEqual(int(r["signed_replies"]) + int(r["abstentions"]), 14)
                self.assertEqual(r["turns"], "15")
                self.assertEqual(bool(r["alpha"]), r["misses"] == "0")
                self.assertEqual(len(r["ids"].split()), int(r["size"]))
                if r["output"] == "protected":
                    self.assertEqual(r["misses"], "0")
                    if prefix:
                        self.assertEqual(r["exact"], "1")
                if r["output"] in ("point", "empirical"):
                    self.assertEqual(r["exact"], "")
                else:
                    self.assertEqual(int(r["witnessed"]) + int(r["unresolved"]), int(r["size"]))
                label = "_".join(r[k] for k in ("condition", "arm", "output"))
                by[r["truth"], r["seed"]][label] = r["alpha"]
            self.assertEqual(len(by), 36)
            for s in table("adaptive", alpha_name):
                pairs = [(d[s["left"]], d[s["right"]]) for (truth, _), d in by.items() if truth == s["truth"]]
                self.assertEqual(len(pairs), 18)
                self.alpha(s, pairs)
            for s in table("adaptive", prefix + "summary"):
                g = [r for r in data if s["truth"] in ("both", r["truth"]) and all(
                    s[k] == r[k] for k in ("condition", "arm", "output"))]
                self.assertEqual(len(g), int(s["sessions"]))
                self.assertEqual(len({r["history"] for r in g}), int(s["histories"]))
                self.assertEqual(sum(int(r["misses"]) for r in g), int(s["misses"]))
                self.assertAlmostEqual(fmean(int(r["size"]) for r in g), float(s["mean_size"]))

    def test_tree_tuning_and_probe_counts(self):
        probes = table("groups", "frozen_probes")
        self.assertEqual(len(probes), 5)
        for name, count in (("profiles", 90), ("probes", 972), ("failed", 747), ("blocked", 578),
                            ("tree", 34), ("dominance", 34), ("ceiling", 34)):
            self.assertEqual(sum(int(r[name]) for r in probes), count)
        for r in table("groups", "construction"):
            self.assertEqual(int(r["rows"]), 2 * int(r["m"]) + 2)
            self.assertEqual((r["median_minimum"], r["threshold_minimum"], r["ceiling_minimum"]), (r["m"], "1", "1"))
        for city in ("London", "NYC"):
            records = table("groups", "trials", city)
            train = [r for r in records if r["phase"] == "tune"]
            test = [r for r in records if r["phase"] == "test"]
            self.assertTrue({r["tag"] for r in train}.isdisjoint({r["tag"] for r in test}))
            for method in ("median", "threshold"):
                g = group([r for r in train if r["method"] == method], "leaf")
                self.assertEqual({leaf for leaf, in g}, {"8", "32", "128"})
                self.assertEqual({len(r) for r in g.values()}, {3})
                chosen, = min(g, key=lambda k: median(float(r["cached_s"]) for r in g[k]))
                self.assertEqual({r["leaf"] for r in test if r["method"] == method}, {chosen})
                if city == "NYC":
                    extra = table("groups", "trials", "additional")
                    self.assertEqual({r["leaf"] for r in extra if r["method"] == method}, {chosen})

    def test_group_ledger_identity_and_table_sums(self):
        summary = table("groups", "summary")
        totals = table("groups", "totals")
        quality = table("groups", "quality")
        self.assertEqual(len(totals), 12)
        for city, sessions, count in (("NYC", 6, 5), ("London", 6, 4), ("additional", 12, 11)):
            records = [r for r in table("groups", "trials", city) if r["phase"] == "test"]
            trials = group(records, "tag", "method")
            self.assertEqual(len(trials), 4 * count)
            buyers = [r for r in quality if r["cohort"] == city]
            self.assertEqual(len(group(buyers, "case")), sessions)
            self.assertEqual(len(group(buyers, "history")), count)
            banks, final = {}, {}
            for s in summary:
                if s["cohort"] != city:
                    continue
                tag, method, leaf = s["history"], s["method"], s["leaf"]
                g = trials.pop((tag, method))
                self.assertEqual(sorted(int(x["position"]) for x in g), [0, 1, 2, 3])
                p = BASE / "groups/measured" / city / f"{tag}_{method}{leaf}.gz"
                proof = json.loads(gzip.decompress(p.read_bytes()))
                digest = hashlib.sha256(json.dumps(proof, separators=(",", ":")).encode()).hexdigest()
                self.assertEqual({r["proof"] for r in g}, {digest})
                self.assertEqual(banks.setdefault(tag, proof["bank"]), proof["bank"])
                self.assertEqual(final.setdefault(tag, set(proof["end"])), set(proof["end"]))
                self.assertEqual(set(proof["end"]), set(proof["end_witnessed"]))
                self.assertEqual(len(proof["end"]), int(s["size"]))
                self.assertEqual(int(s["node_tests"]), int(s["node_failed"]) + int(s["node_cuts"]))
                for col in ("cached_s", "prepared_s", "profile_s"):
                    self.assertAlmostEqual(float(s[col]), median(float(x[col]) for x in g), 9)
            self.assertFalse(trials)
            for s in totals:
                if s["cohort"] == city:
                    g = [r for r in summary if r["cohort"] == city and r["method"] == s["method"]]
                    self.assertEqual((len(g), int(s["exact"])), (count, count))
                    for col in ("row_tests", "node_tests", "node_failed", "cached_s", "prepared_s", "profile_s"):
                        self.assertAlmostEqual(float(s[col]), sum(float(x[col]) for x in g), 9)
            for r in buyers:
                self.assertEqual((r["turns"], r["volunteered"], r["tolerance_changed"]), ("15", "0", "0"))
                self.assertEqual((r["misses"], r["unresolved"], r["joint"]), ("0", "0", "1"))
                self.assertEqual(int(r["retained"]), len(final[r["history"]]))
            for s in table("groups", "paired_alpha"):
                if s["cohort"] == city:
                    by_case = group([r for r in buyers if r["truth"] == s["truth"]], "case")
                    values = [{r["method"]: r["alpha"] for r in g} for g in by_case.values()]
                    self.alpha(s, [(v[s["left"]], v[s["right"]]) for v in values])


if __name__ == "__main__":
    unittest.main()
