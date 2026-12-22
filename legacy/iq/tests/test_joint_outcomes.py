import unittest
import pandas as pd
from utility_compare.joint_outcomes import row_outcomes,build_claims


class OutcomeTests(unittest.TestCase):
    def test_finite_alpha_full_catalog_cannot_pass_discovery(self):
        r=row_outcomes(dict(n=100,set_size=100,formal_alpha=.01,coverage_valid=True,status="ok",completed=True))
        self.assertEqual(r["selectivity_status"],"uninformative_full_catalog")
        self.assertFalse(r["discovery_quality_passed"])

    def test_no_improvement_beyond_envelope_is_visible(self):
        r=row_outcomes(dict(n=100,set_size=40,envelope_set_size=40,coverage_valid=True))
        self.assertFalse(r["discovery_quality_passed"])
        self.assertEqual(r["exclusions_beyond_range_envelope"],0)

    def test_time_limited_faster_comparison_cannot_pass_completed_claim(self):
        common=dict(n=100,d=3,seed=42,formal_alpha=.1,coverage_valid=True,completed=True,status="ok")
        new=dict(common,method="ContextJointUtility_estimated",set_size=10,envelope_set_size=40,questions_total=15,system_run_seconds=1.)
        base=dict(common,method="IOD_offgrid_paper_extension",questions_total=20,system_run_seconds=2.,iod_adaptive_budget=30,status="time_limited",completed=False)
        out=build_claims(pd.DataFrame([new,new,base]))
        self.assertEqual(len(out),1)
        self.assertTrue(out.iloc[0].runtime_goal_met)
        self.assertFalse(out.iloc[0].complete_numeric_comparison_goal_met)
        self.assertEqual(out.iloc[0].comparison_scope,"anytime_or_incomplete")

    def test_missing_alpha_and_invalid_coverage_never_pass(self):
        common=dict(n=100,d=3,seed=42,completed=True,status="ok",questions_total=15,system_run_seconds=1.)
        new=dict(common,method="ContextJointUtility_estimated",formal_alpha=float("nan"),coverage_valid=False,set_size=10)
        base=dict(common,method="IOD_offgrid_paper_extension",formal_alpha=.1,coverage_valid=True,iod_adaptive_budget=0)
        row=build_claims(pd.DataFrame([new,base])).iloc[0]
        self.assertFalse(row.alpha_goal_met)
        self.assertFalse(row.complete_numeric_comparison_goal_met)


if __name__=="__main__":unittest.main()
