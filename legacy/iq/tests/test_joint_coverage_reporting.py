"""Certified primary answers do not hide empirical omissions or trivial recall."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from utility_compare.joint_charts import (NEW_METHOD,IOD_METHOD,METHOD_LABELS,
    _method_label,new_coverage_diagnostics,write_joint_summaries)
from utility_compare.joint_sweep_charts import (write_joint_sweep_summaries,
    sweep_comparison_diagnostics)


def fixture():
    rows=[]
    for seed in (42,43):
        for method in (NEW_METHOD,IOD_METHOD):
            new=method==NEW_METHOD
            row=dict(n=10,d=3,seed=seed,method=method,status="ok",completed=True,
                expected_runs=2,formal_alpha=.3,coverage_valid=True,alpha_defined=True,
                false_negative=0,precision=.4,recall=1.,set_size=10 if new else 8,
                system_run_seconds=1.,questions_total=15 if new else 5,
                range_questions=1,adaptive_questions=14 if new else 0,
                membership_scope="continuous_range_feedback_outer" if new else "certified_pairwise_offgrid_outer",
                membership_certified=True)
            if new:
                row.update(empirical_formal_alpha=0.,empirical_bounded_spill=.02,
                    empirical_alpha_defined=False,empirical_coverage_valid=False,
                    empirical_precision=.5,empirical_recall=.5,empirical_false_negative=2,
                    empirical_set_size=4,envelope_set_size=10,envelope_formal_alpha=.3,
                    envelope_precision=.4,envelope_recall=1.,envelope_coverage_valid=True,
                    certificate_excluded_count=0,certificate_candidates_checked=2,
                    certificate_unresolved_count=2,certificate_time_exhausted=True,
                    certificate_fallback_reason="time budget exhausted; unresolved candidates retained",
                    certificate_uses_feedback=True,returns_all=True)
            rows.append(row)
    return pd.DataFrame(rows)


def sweep_fixture():
    copies=[]
    for budget in (0,4):
        frame=fixture()
        frame["iod_adaptive_budget"]=budget
        frame["iod_requested_total_questions"]=5+budget
        frame["shared_new_run"]=frame.method.eq(NEW_METHOD)
        frame["source_new_run_id"]=[f"case_{seed}" for seed in frame.seed]
        old=frame.method.eq(IOD_METHOD)
        frame.loc[old,"questions_total"]=5+budget
        frame.loc[old,"adaptive_questions"]=budget
        copies.append(frame)
    return pd.concat(copies,ignore_index=True)


class CoverageReportingTests(unittest.TestCase):
    def test_primary_and_empirical_alpha_have_separate_validity(self):
        result=new_coverage_diagnostics(fixture())
        self.assertEqual(len(result),2)
        self.assertTrue(result.formal_alpha.eq(.3).all())
        self.assertTrue(result.recall.eq(1.).all())
        self.assertTrue(result.empirical_formal_alpha.isna().all())
        self.assertTrue(result.empirical_bounded_spill.eq(.02).all())
        self.assertTrue(result.empirical_false_negative.eq(2).all())
        self.assertTrue(result.empirical_recall.eq(.5).all())
        self.assertTrue(result.empirical_returned_fraction.eq(.4).all())

    def test_full_catalog_retention_is_explicit_and_missing_sizes_stay_unknown(self):
        frame=fixture()
        missing=frame.method.eq(NEW_METHOD)&frame.seed.eq(43)
        frame.loc[missing,["status","set_size","recall","formal_alpha"]]=["failed",np.nan,np.nan,np.nan]
        result=new_coverage_diagnostics(frame).set_index("seed")
        self.assertTrue(result.loc[42,"returns_all"])
        self.assertEqual(result.loc[42,"primary_excluded_count"],0)
        self.assertIn("FULL CATALOG",result.loc[42,"coverage_selectivity_note"])
        self.assertEqual(result.loc[42,"exclusions_beyond_range_envelope"],0)
        self.assertTrue(pd.isna(result.loc[43,"returns_all"]))
        self.assertTrue(pd.isna(result.loc[43,"recall"]))
        self.assertTrue(pd.isna(result.loc[43,"formal_alpha"]))
        self.assertEqual(result.loc[43,"coverage_selectivity_note"],"No returned-set measurement available")

    def test_legacy_ensemble_scope_is_never_relabeled_as_a_certificate(self):
        frame=fixture()
        self.assertEqual(_method_label(NEW_METHOD,frame),METHOD_LABELS[NEW_METHOD])
        new=frame.method.eq(NEW_METHOD)
        frame.loc[new,"membership_scope"]="finite_ensemble_possible_not_certified"
        frame.loc[new,"membership_certified"]=False
        self.assertEqual(_method_label(NEW_METHOD,frame),"New: finite ensemble (uncertified)")
        frame=frame.drop(columns=["membership_scope"])
        self.assertEqual(_method_label(NEW_METHOD,frame),"New: reported answer (scope unavailable)")

    def test_sweep_goal_table_flags_full_catalog_and_keeps_empirical_spill_descriptive(self):
        result=sweep_comparison_diagnostics(sweep_fixture())
        self.assertEqual(len(result),4)
        self.assertTrue(result.alpha_comparison_available.all())
        self.assertTrue(result.new_returns_all.all())
        self.assertTrue(result.new_empirical_formal_alpha.isna().all())
        self.assertTrue(result.new_empirical_bounded_spill.eq(.02).all())
        self.assertTrue(result.new_selectivity_warning.str.contains("FULL CATALOG").all())

    def test_written_diagnostics_count_actual_new_runs_once_across_budgets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            ordinary=root/"joint.csv";fixture().to_csv(ordinary,index=False)
            self.assertEqual(len(write_joint_summaries(ordinary,root/"ordinary")),2)
            ordinary_diagnostics=pd.read_csv(root/"ordinary"/"new_coverage_diagnostics.csv")
            self.assertEqual(len(ordinary_diagnostics),2)
            sweep=root/"sweep.csv";sweep_fixture().to_csv(sweep,index=False)
            self.assertEqual(len(write_joint_sweep_summaries(sweep,root/"sweep")),4)
            diagnostics=pd.read_csv(root/"sweep"/"new_coverage_diagnostics.csv")
            self.assertEqual(len(diagnostics),2)
            self.assertNotIn("iod_adaptive_budget",diagnostics)
            self.assertTrue(diagnostics.empirical_formal_alpha.isna().all())


if __name__=="__main__":unittest.main()
