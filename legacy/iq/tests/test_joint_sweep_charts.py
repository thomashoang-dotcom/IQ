"""Budget comparisons preserve paired seeds without fake new-system repeats."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from utility_compare.joint_charts import NEW_METHOD, IOD_METHOD
from utility_compare.joint_sweep_charts import (summarize_joint_sweep,
    write_joint_sweep_summaries, plot_joint_sweep, sweep_comparison_diagnostics)


def fixture():
    rows = []
    for budget in (0, 4, 12):
        for seed in (42, 43):
            for method in (NEW_METHOD, IOD_METHOD):
                is_new = method == NEW_METHOD
                rows.append(dict(n=24, d=3, seed=seed, method=method, status="ok", completed=True,
                    iod_adaptive_budget=budget, iod_requested_total_questions=5 + budget,
                    shared_new_run=is_new, source_new_run_id=f"case_n24_d3_seed{seed}", expected_runs=2,
                    formal_alpha=.1 + .01 * (seed - 42) + (0.02 if is_new else budget / 1000),
                    coverage_valid=True, false_negative=0, precision=.5, recall=1., set_size=12,
                    system_run_seconds=1. if is_new else 2. + budget,
                    questions_total=15 if is_new else 5 + budget,
                    range_questions=1, adaptive_questions=14 if is_new else budget,
                    weight_l1=.3, power_mae=.2 if is_new else np.nan,
                    power_rmse=.25 if is_new else np.nan))
    return pd.DataFrame(rows)


class JointSweepChartTests(unittest.TestCase):
    def test_each_budget_has_two_seed_pairs_and_one_shared_reference(self):
        method, paired = summarize_joint_sweep(fixture(), expected_seeds=[42, 43])
        means = []
        for budget in (0, 4, 12):
            row = method.loc[method.iod_adaptive_budget.eq(budget) & method.method.eq(NEW_METHOD)
                & method.metric.eq("formal_alpha") & method.scope.eq("available_anytime")].iloc[0]
            self.assertEqual(row["count"], 2)
            self.assertTrue(row.new_system_run_reused_across_budgets)
            means.append(row["mean"])
            pair = paired.loc[paired.iod_adaptive_budget.eq(budget) & paired.metric.eq("formal_alpha")
                & paired.scope.eq("completed_only")].iloc[0]
            self.assertEqual(pair.n_pairs, 2)
            self.assertAlmostEqual(pair["mean"], .02 - budget / 1000)
        self.assertEqual(len(set(means)), 1)

    def test_actual_total_and_adaptive_budget_are_not_interchangeable(self):
        frame = fixture()
        mask = frame.method.eq(IOD_METHOD) & frame.iod_adaptive_budget.eq(12)
        frame.loc[mask, ["questions_total", "adaptive_questions", "status", "completed"]] = [8, 3, "time_limited", False]
        method, _ = summarize_joint_sweep(frame)
        row = method.loc[method.iod_adaptive_budget.eq(12) & method.method.eq(IOD_METHOD)
            & method.metric.eq("questions_total") & method.scope.eq("available_anytime")].iloc[0]
        self.assertEqual(row["mean"], 8)
        self.assertEqual(row.iod_requested_total_questions, 17)
        self.assertEqual(row.anytime_runs, 2)

    def test_reused_rows_must_have_identical_measurements_and_source(self):
        for column, value in (("system_run_seconds", 9.), ("formal_alpha", .9), ("source_new_run_id", "another_run")):
            frame = fixture()
            index = frame.index[frame.method.eq(NEW_METHOD) & frame.iod_adaptive_budget.eq(12)][0]
            frame.loc[index, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "Shared|source_new_run_id"):
                summarize_joint_sweep(frame)

    def test_invalid_caps_duplicates_and_share_flags_are_rejected(self):
        frame = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_joint_sweep(pd.concat([frame, frame.iloc[:1]]))
        frame = fixture(); frame.loc[0, "iod_requested_total_questions"] = 4
        with self.assertRaisesRegex(ValueError, "initialization"):
            summarize_joint_sweep(frame)
        frame = fixture(); frame.loc[0, "shared_new_run"] = False
        with self.assertRaisesRegex(ValueError, "shared_new_run"):
            summarize_joint_sweep(frame)

    def test_invalid_alpha_is_missing_within_its_budget(self):
        frame = fixture()
        mask = frame.method.eq(IOD_METHOD) & frame.iod_adaptive_budget.eq(4) & frame.seed.eq(42)
        frame.loc[mask, ["false_negative", "coverage_valid", "formal_alpha"]] = [1, False, 0.]
        method, _ = summarize_joint_sweep(frame)
        row = method.loc[method.iod_adaptive_budget.eq(4) & method.method.eq(IOD_METHOD)
            & method.metric.eq("formal_alpha") & method.scope.eq("available_anytime")].iloc[0]
        self.assertEqual(row["count"], 1)
        self.assertGreater(row["mean"], 0)

    def test_goal_diagnostics_require_coverage_and_measured_positive_runtime(self):
        frame = fixture()
        diagnostics = sweep_comparison_diagnostics(frame)
        self.assertEqual(len(diagnostics), 6)
        self.assertTrue(diagnostics.alpha_comparison_available.all())
        self.assertFalse(diagnostics.alpha_goal_met.any())
        self.assertAlmostEqual(diagnostics.loc[diagnostics.iod_adaptive_budget.eq(4), "speedup_iod_over_new"].iloc[0], 6.)
        improved = frame.copy()
        improved.loc[improved.method.eq(IOD_METHOD), "formal_alpha"] = .2
        self.assertTrue(sweep_comparison_diagnostics(improved).alpha_goal_met.all())
        bad = frame.method.eq(IOD_METHOD) & frame.iod_adaptive_budget.eq(4)
        frame.loc[bad, ["coverage_valid", "false_negative", "formal_alpha", "system_run_seconds"]] = [False, 1, 0., np.nan]
        invalid = sweep_comparison_diagnostics(frame).loc[lambda x: x.iod_adaptive_budget.eq(4)]
        self.assertFalse(invalid.alpha_comparison_available.any())
        self.assertTrue(invalid.alpha_goal_met.isna().all())
        self.assertTrue(invalid.speedup_iod_over_new.isna().all())
        frame = fixture(); frame.loc[frame.method.eq(NEW_METHOD), "system_run_seconds"] = 0.
        self.assertTrue(sweep_comparison_diagnostics(frame).speedup_iod_over_new.isna().all())

    def test_writes_plots_summaries_and_deduplicated_new_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / "all_budget_results.csv"
            fixture().to_csv(source, index=False)
            paths = plot_joint_sweep(source, root / "charts")
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.exists() and path.stat().st_size > 1000 for path in paths))
            summaries = write_joint_sweep_summaries(source, root, expected_seeds=[42, 43])
            self.assertEqual(len(summaries), 4)
            unique = pd.read_csv(root / "sweep_unique_new_runs.csv")
            self.assertEqual(len(unique), 2)
            self.assertNotIn("iod_adaptive_budget", unique)


if __name__ == "__main__":
    unittest.main()
