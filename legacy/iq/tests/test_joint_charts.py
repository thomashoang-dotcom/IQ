import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from utility_compare.joint_charts import (NEW_METHOD,IOD_METHOD,sample_statistics,
    summarize_joint_results,write_joint_summaries,plot_joint_results)


def fixture(seeds=(42,43)):
    rows=[]
    for seed in seeds:
        for method in (NEW_METHOD,IOD_METHOD):
            rows.append(dict(n=24,d=3,seed=seed,method=method,status="ok",completed=True,
                expected_runs=100,formal_alpha=.1+(seed-42)*.02+(method==NEW_METHOD)*.01,
                coverage_valid=True,false_negative=0,precision=.5,recall=1.,set_size=12,
                system_run_seconds=1.+(method==IOD_METHOD),questions_total=15 if method==NEW_METHOD else 20,
                range_questions=1,adaptive_questions=14 if method==NEW_METHOD else 19,
                weight_l1=.3,power_mae=.2 if method==NEW_METHOD else np.nan,
                power_rmse=.25 if method==NEW_METHOD else np.nan,prior_weight_l1=.5,prior_power_mae=.3,
                point_regret=.01,utility_rmse=.02,envelope_set_size=24,envelope_precision=.25,envelope_recall=1.))
    return pd.DataFrame(rows)


class JointChartTests(unittest.TestCase):
    def test_sample_statistics_and_singleton(self):
        s=sample_statistics([1.,2.,3.])
        self.assertEqual(s["mean"],2.)
        self.assertEqual(s["std"],1.)
        self.assertLess(s["ci95_low"],2.)
        self.assertGreater(s["ci95_high"],2.)
        self.assertTrue(np.isnan(sample_statistics([1.])["std"]))
        self.assertTrue(np.isnan(sample_statistics([1.])["ci95_low"]))

    def test_paired_differences_match_same_seeds(self):
        method,paired=summarize_joint_results(fixture())
        row=paired.loc[(paired.metric=="formal_alpha")&(paired.scope=="completed_only")].iloc[0]
        self.assertEqual(row.n_pairs,2)
        self.assertAlmostEqual(row["mean"],.01)
        self.assertEqual(row.expected_pairs,100)
        self.assertEqual(set(method.expected_runs),{100})
        power=paired.loc[(paired.metric=="power_mae")&(paired.scope=="completed_only")].iloc[0]
        self.assertEqual(power.n_pairs,0)
        self.assertTrue(np.isnan(power["mean"]))

    def test_missing_coverage_invalid_alpha_is_not_perfect(self):
        frame=fixture();frame.loc[0,"false_negative"]=1;frame.loc[0,"formal_alpha"]=0.
        method,_=summarize_joint_results(frame)
        row=method.loc[(method.method==NEW_METHOD)&(method.metric=="formal_alpha")&(method.scope=="available_anytime")].iloc[0]
        self.assertEqual(row["count"],1)
        self.assertGreater(row["mean"],0)

    def test_anytime_and_completed_scopes_are_separate(self):
        frame=fixture();frame.loc[1,["status","completed"]]=["time_limited",False]
        method,paired=summarize_joint_results(frame)
        available=method.loc[(method.method==IOD_METHOD)&(method.metric=="formal_alpha")&(method.scope=="available_anytime")].iloc[0]
        completed=method.loc[(method.method==IOD_METHOD)&(method.metric=="formal_alpha")&(method.scope=="completed_only")].iloc[0]
        self.assertEqual(available["count"],2);self.assertEqual(completed["count"],1)
        self.assertEqual(available.anytime_runs,1)
        self.assertEqual(available.completed_runs,1)

    def test_duplicate_legacy_and_fabricated_power_results_are_rejected(self):
        frame=fixture()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            summarize_joint_results(pd.concat([frame,frame.iloc[:1]]))
        old=frame.copy();old.loc[0,"method"]="ContextUtility_scalable"
        with self.assertRaisesRegex(ValueError,"old fixed-dictionary"):
            summarize_joint_results(old)
        invented=frame.copy();invented.loc[1,"power_mae"]=0.
        with self.assertRaisesRegex(ValueError,"no unique"):
            summarize_joint_results(invented)

    def test_question_cap_and_range_accounting(self):
        frame=fixture();frame.loc[0,"questions_total"]=16
        with self.assertRaisesRegex(ValueError,"15-question"):
            summarize_joint_results(frame)
        frame=fixture();frame.loc[0,"adaptive_questions"]=15
        with self.assertRaisesRegex(ValueError,"must include"):
            summarize_joint_results(frame)

    def test_writes_scoped_charts_and_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);csv=root/"joint_results.csv"
            frame=fixture();frame.loc[1,["status","completed"]]=["time_limited",False]
            frame.to_csv(csv,index=False)
            paths=plot_joint_results(csv,root/"charts")
            self.assertEqual(len(paths),6)
            self.assertTrue(all(path.is_file() and path.stat().st_size>1000 for path in paths))
            summaries=write_joint_summaries(csv,root,expected_seeds=[42,43])
            self.assertEqual(len(summaries),2)
            self.assertTrue(all(path.exists() for path in summaries))


if __name__=="__main__":unittest.main()
