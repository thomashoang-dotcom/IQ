"""Certified primary answers stay separate from empirical membership errors."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from utility_compare import joint_experiment as engine
from utility_compare import joint_sweep as sweep
from utility_compare.joint_evaluation import evaluate_joint_result,joint_scores
from utility_compare.joint_data import render_paragraph


def fake_empirical(X,learner,epsilon):
    return {"selected":np.zeros(len(X),dtype=bool),"point_scores":learner.predict(X),
        "membership_scope":"finite_ensemble_possible_not_certified","seconds":.01,
        "certified_envelope_selected":np.ones(len(X),dtype=bool),
        "envelope":{"membership_scope":"certified_range_simplex_envelope"}}


def declared_mask(X,*args,**kwargs):
    return {"selected":np.ones(len(X),dtype=bool),"membership_certified":True,"exact_membership":False,
        "membership_scope":"continuous_range_feedback_outer","uses_feedback":True,
        "seconds":.002,"candidates_checked":0,"unresolved_count":len(X),"time_exhausted":False,
        "certificate_fallback_reason":"test fixture: all unresolved retained","certificate_assumptions":"fixture"}


class PrimaryCoverageIntegrationTests(unittest.TestCase):
    def command(self,root):
        return ["--attributes","3","--tuples","6","--seeds","42","--backend","template",
            "--train-d","3","--train-episodes","2","--particles","2","--fit-steps","5","--ensemble-steps","1",
            "--iod-question-budgets","0","--iod-grid-size","3","--iod-pair-pool","3","--iod-timeout","10",
            "--iod-membership-lp-candidates","1","--iod-membership-seconds","1",
            "--new-certify-seconds",".25","--new-certify-candidates","2","--new-certify-anchors","1",
            "--output",str(root/"results"),"--work-dir",str(root/"work")]

    def suppress_figures(self,stack):
        stack.enter_context(patch("utility_compare.joint_charts.plot_joint_results",return_value=[]))
        stack.enter_context(patch("utility_compare.joint_sweep_charts.plot_joint_sweep",return_value=[]))

    def test_primary_exports_valid_alpha_while_empirical_missing_members_stay_explicit(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            root=Path(temporary);self.suppress_figures(stack)
            stack.enter_context(patch.object(engine,"empirical_joint_membership",side_effect=fake_empirical))
            classify=stack.enter_context(patch.object(engine,"certified_joint_membership",side_effect=declared_mask))
            self.assertEqual(sweep.main(self.command(root)),0)
            frame=pd.read_csv(root/"results/all_budget_results.csv")
            row=frame.loc[frame.method.eq(engine.NEW_METHOD)].iloc[0]
            self.assertTrue(row.coverage_valid)
            self.assertTrue(np.isfinite(row.formal_alpha))
            self.assertEqual(row.false_negative,0)
            self.assertEqual(row.membership_scope,"continuous_range_feedback_outer")
            self.assertTrue(row.membership_certified)
            self.assertFalse(row.exact_membership)
            self.assertTrue(row.returns_all)
            self.assertEqual(row.empirical_recall,0.)
            self.assertGreater(row.empirical_false_negative,0)
            self.assertTrue(pd.isna(row.empirical_formal_alpha))
            self.assertTrue(np.isfinite(row.empirical_bounded_spill))
            self.assertEqual(row.questions_total,15)
            self.assertTrue(np.isfinite(row.weight_l1) and np.isfinite(row.power_rmse))
            args,kwargs=classify.call_args
            self.assertEqual(len(args[3]),14)
            self.assertEqual(kwargs["time_limit_seconds"],.25)
            self.assertEqual(kwargs["max_lp_candidates"],2)
            self.assertEqual(kwargs["anchor_count"],1)
            self.assertTrue(set(kwargs).isdisjoint({"truth","true_weights","true_powers","oracle"}))
            case=root/"results/case_n6_d3_seed42"
            with np.load(case/"new_estimates.npz",allow_pickle=False) as state:
                self.assertTrue(state["selected"].all())
                self.assertFalse(state["empirical_selected"].any())
            exported=json.loads((case/"new_state.json").read_text())
            self.assertEqual(exported["quality_gate"]["status"],"passed")

    def test_coverage_failure_is_saved_then_stops_before_baseline_and_stays_failed_on_resume(self):
        def broken_classifier(X,*args,**kwargs):
            return {**declared_mask(X),"selected":np.zeros(len(X),dtype=bool)}
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            root=Path(temporary);self.suppress_figures(stack)
            stack.enter_context(patch.object(engine,"certified_joint_membership",side_effect=broken_classifier))
            baseline=stack.enter_context(patch.object(engine,"launch_iod",side_effect=AssertionError("Do not run baselines after failed primary coverage")))
            with self.assertRaisesRegex(engine.PrimaryCoverageError,"missed a true"):
                sweep.main(self.command(root))
            baseline.assert_not_called()
            case=root/"results/case_n6_d3_seed42"
            metric=json.loads((case/"metrics.json").read_text())["rows"][0]
            self.assertEqual(metric["status"],"quality_failure")
            self.assertFalse(metric["coverage_valid"])
            self.assertFalse(metric["completed"])
            self.assertGreater(metric["false_negative"],0)
            self.assertTrue((case/"quality_failure.json").is_file())
            with np.load(case/"new_estimates.npz",allow_pickle=False) as saved:
                self.assertFalse(saved["selected"].any())
            with patch.object(engine,"ensure_joint_policy",side_effect=AssertionError("Do not prepare a policy for failed completed output")), \
                 patch.object(engine,"prepare_case_model",side_effect=AssertionError("Do not load CUDA for failed completed output")):
                with self.assertRaisesRegex(engine.PrimaryCoverageError,"Cached primary"):
                    sweep.main(self.command(root)+["--resume"])
            progress=json.loads((root/"results/session_progress.json").read_text())
            self.assertEqual(progress["status"],"quality_failure")
            self.assertFalse(progress["all_done"])
            self.assertEqual(progress["quality_failure_cases"],[case.name])

    def test_timeout_retains_range_envelope_without_more_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            checkpoint=engine.ensure_joint_policy(root/"policy.json",episodes=2,training_seed=2026,train_d=3,horizon=14,epsilon=.05)
            X=np.array([[.1,.8,.4],[.9,.2,.3],[.7,.6,.5],[.3,.4,.9],[.5,.9,.6],[.8,.7,.2]])
            catalog=SimpleNamespace(X=X,n=6,d=3,names=[f"attribute_{i:05d}" for i in range(3)],
                read_paragraph=lambda i:render_paragraph(i,X[i]))
            catalog.attribute_names=catalog.names
            calls=[]
            def compare(i,j):calls.append((i,j));return 1 if X[i].sum()>=X[j].sum() else -1
            with patch.object(engine,"empirical_joint_membership",side_effect=fake_empirical), \
                 patch.object(engine,"certified_joint_membership",side_effect=TimeoutError("deadline")):
                result=engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,compare,checkpoint=checkpoint,
                    seed=42,particles=2,fit_steps=5,ensemble_steps=1,new_certify_seconds=0.)
            self.assertEqual(len(calls),14)
            self.assertEqual(result["questions_total"],15)
            self.assertTrue(result["selected"].all())
            self.assertTrue(result["returns_all"])
            self.assertTrue(result["certificate_time_exhausted"])
            self.assertIn("TimeoutError",result["certificate_fallback_reason"])
            self.assertFalse(result["certificate_uses_feedback"])

    def test_real_continuous_classifier_integrates_after_fifteen_observed_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            checkpoint=engine.ensure_joint_policy(root/"policy.json",episodes=2,training_seed=2026,train_d=3,horizon=14,epsilon=.05)
            X=np.array([[1.,.2],[.2,1.],[.9,.9],[.1,.1],[.6,.5],[.5,.6]])
            catalog=SimpleNamespace(X=X,n=6,d=2,names=["attribute_00000","attribute_00001"],
                read_paragraph=lambda i:render_paragraph(i,X[i]))
            catalog.attribute_names=catalog.names
            truth={"weights":np.array([.7,.3]),"powers":np.array([.73,1.26]),"power_range":[.5,1.5]}
            scores=joint_scores(X,truth["weights"],truth["powers"])
            def compare(i,j):return 1 if scores[i]>=scores[j] else -1
            result=engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,compare,checkpoint=checkpoint,
                seed=42,particles=2,fit_steps=6,ensemble_steps=2,new_certify_seconds=2.,new_certify_candidates=6,new_certify_anchors=4)
            measured=evaluate_joint_result(result,catalog,truth,.05)
            self.assertTrue(measured["coverage_valid"])
            self.assertEqual(measured["false_negative"],0)
            self.assertTrue(np.isfinite(measured["formal_alpha"]))
            self.assertEqual(result["questions_total"],15)
            self.assertEqual(len(result["trace"]),14)
            self.assertEqual(result["membership_scope"],"continuous_range_feedback_outer")


if __name__=="__main__":unittest.main()
