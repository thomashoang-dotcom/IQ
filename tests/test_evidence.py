"""Small independent cross-checks of the paper's archived data, with no extra packages."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
import unittest

EXP = Path(__file__).resolve().parents[1] / "experiments"
ARCHIVE = EXP / "v14/archive"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class EvidenceTests(unittest.TestCase):
    def test_archived_nyc24_frontier(self):
        frontier = {r["history"]: r for r in rows(EXP / "frontier.csv")
                    if r["scope"] == "paired"}
        data = rows(EXP / "nycorders/measured/summary.csv")
        self.assertEqual(len(data), 5)
        self.assertEqual(set(frontier), {r["history"] for r in data})
        self.assertEqual(len(frontier), 5)
        for r in data:
            counts = frontier[r["history"]]
            for method in ("dominance", "ceiling"):
                self.assertEqual(counts["kept"], r[method + "_size"])
                self.assertEqual(r[method + "_unresolved"], "0")
            self.assertLess(int(counts["ceiling_total"]), int(counts["maximal"]))
        self.assertEqual(sum(int(r["dominance_tests"]) for r in data), 1396)
        self.assertEqual(sum(int(r["ceiling_tests"]) for r in data), 570)

    def test_transfer_budget_and_coverage(self):
        counts = Counter()
        cases = sorted((EXP / "transfer/cases").glob("i*.json"))
        self.assertEqual(len(cases), 36)
        for case in cases:
            x = json.loads(case.read_bytes())
            scores = x["scores"]
            target = {i for i, s in enumerate(scores) if 1.05 * s >= max(scores)}
            self.assertEqual(set(x["results"]), {"entropy", "reinforce", "random"})
            for method, record in x["results"].items():
                counts[x["truth"], method] += 1
                self.assertEqual(record["range_questions"], 1)
                self.assertEqual(len(record["transcript"]), record["comparisons"])
                self.assertEqual(record["charged_turns"], 1 + record["comparisons"])
                self.assertLessEqual(record["charged_turns"], 15)
                self.assertEqual(record["target_size"], len(target))
                for kind in ("point", "empirical"):
                    output = record[kind]
                    missed = target.difference(output["ids"])
                    self.assertEqual(output["misses"], len(missed))
                    self.assertEqual(output["full"], not missed)
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {18})

    def test_archived_nyc23_exactness_counts(self):
        data = rows(EXP / "cert23/measured/operations.csv")
        for unit, n in [("session", 108), ("distinct_history", 82)]:
            subset = [r for r in data if r["unit"] == unit]
            self.assertEqual(len(subset), 4)
            self.assertEqual(len({r["configuration"] for r in subset}), 4)
            for r in subset:
                self.assertEqual((int(r["n"]), int(r["exact"]), int(r["unresolved"])),
                                 (n, n, 0))

    def test_serial_pairing(self):
        # Recover each reported denominator, mean and direction from its own cases.
        root = ARCHIVE / "provenance_serial"
        def key(r):
            return tuple(r[k] for k in ("view", "output", "ref", "ref_effective_responses",
                                        "city", "truth"))
        grouped = defaultdict(list)
        for r in rows(root / "serial_pairs.csv"):
            self.assertEqual((r["iq_turns"], r["iq_comparisons"]), ("15", "14"))
            if r["ref"] == "AMPLe":
                expected = {"equal_turns": "15", "equal_AB": "14"}[r["view"]]
                self.assertEqual(r["ref_effective_responses"], expected)
            grouped[key(r)].append(r)
        summary = rows(root / "serial_alpha_by_group.csv")
        self.assertEqual(len(summary), len(grouped))
        self.assertEqual({key(r) for r in summary}, set(grouped))
        for s in summary:
            group = grouped[key(s)]
            self.assertEqual(len(group), len({r["case_id"] for r in group}))
            eligible, joint, wins = len(group), [], Counter()
            for r in group:
                covered = int(r["iq_missed_targets"]) == int(r["ref_missed_targets"]) == 0
                self.assertEqual(r["joint"], str(covered))
                if not covered:
                    self.assertEqual((r["iq_alpha"], r["ref_alpha"], r["alpha_order"]), ("", "", ""))
                    continue
                diff = float(r["iq_alpha"]) - float(r["ref_alpha"])
                order = "tied" if abs(diff) <= 1e-12 else ("lower" if diff < 0 else "higher")
                self.assertEqual(order, r["alpha_order"])
                joint.append(r)
                wins[order] += 1
            self.assertEqual((eligible, len(joint)), (int(s["eligible"]), int(s["joint"])))
            for name in ("iq_alpha", "ref_alpha"):
                if joint:
                    self.assertAlmostEqual(fmean(float(r[name]) for r in joint), float(s[name]), 12)
                else:
                    self.assertEqual(s[name], "")
            if joint:
                for field in ("lower", "tied", "higher"):
                    self.assertEqual(wins[field], int(s[field]))

    def test_iod_budgets_reuse_one_iq_run(self):
        for name, n in (("L4_IOD_nonlinear", 9), ("T4_IOD_linear", 6)):
            histories = defaultdict(list)
            for r in rows(ARCHIVE / "provenance_gpu" / (name + ".csv")):
                histories[r["case_id"]].append(r)
                self.assertEqual(int(r["iq_charged_turns"]), 1 + int(r["iq_comparisons"]))
                self.assertLessEqual(int(r["iq_charged_turns"]), 15)
                self.assertLessEqual(int(r["iod_comparisons"]), int(r["requested_iod_adaptive"]))
            self.assertEqual(len(histories), n)
            for group in histories.values():
                self.assertEqual(sorted(int(r["requested_iod_adaptive"]) for r in group), [0, 5, 15, 30])
                self.assertEqual(len({(r["iq_size"], r["iq_seconds"]) for r in group}), 1)


if __name__ == "__main__":
    unittest.main()
