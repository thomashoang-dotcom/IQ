"""Integration contracts for continuous powers, observed range and budgets."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare import joint_experiment as experiment
from utility_compare import joint_policy
from utility_compare.joint_data import prepare_joint_case


class TrainedPolicyFixture:
    def __init__(self,*args,**kwargs):
        self.metadata={"model_family":"continuous_range_fixture","training_config":{"d":3}}
        self.weights=np.array([0.,.2,.3,.5,.1,.2,.3,.1])
    def choose(self,features):
        logits=features@self.weights
        probability=np.exp(logits-logits.max());probability/=probability.sum()
        index=int(np.argmax(logits))
        return index,features[index]-probability@features,probability


class TextOnlyCatalog:
    def __init__(self,catalog):self.catalog=catalog
    @property
    def X_numeric(self):raise AssertionError("The text-facing learner cannot read baseline numeric input")
    @property
    def truth(self):raise AssertionError("No hidden utility is an observable input")
    @property
    def weights(self):raise AssertionError("No hidden user weights are an observable input")
    @property
    def powers(self):raise AssertionError("No hidden user powers are an observable input")
    @property
    def Phi(self):raise AssertionError("The new learner must not use a fixed-power feature matrix")
    def __getattr__(self,name):return getattr(self.catalog,name)


class ResponseChannel:
    def __init__(self,scores):self._scores,self.calls=scores,[]
    @property
    def theta(self):raise AssertionError("Response channel exposes no hidden coefficients")
    @property
    def weights(self):raise AssertionError("Response channel exposes no hidden weights")
    @property
    def powers(self):raise AssertionError("Response channel exposes no hidden powers")
    def __call__(self,i,j):
        self.calls.append((i,j))
        return 1 if self._scores[i]>=self._scores[j] else -1


def text_run(catalog,compare,questions=15,**kwargs):
    text=("attribute_00000 is more important than attribute_00001. "
          "attribute_00000 has diminishing returns across its normalized scale. "
          "attribute_00002 has accelerating returns across its normalized scale.")
    return experiment.run_joint_system(catalog,"All powers lie between 0.5 and 1.5.",text,
        catalog.names,compare,checkpoint="fixture.json",questions=questions,seed=17,
        particles=3,fit_steps=35,ensemble_steps=5,backend="template",**kwargs)


class JointOnlineIntegrationTests(unittest.TestCase):
    def test_unknown_weights_and_powers_use_observations_and_fourteen_comparisons(self):
        with tempfile.TemporaryDirectory() as temporary,prepare_joint_case(temporary,8,3,seed=7,distribution="independent") as catalog:
            true_w=np.array([.63,.27,.1]);true_p=np.array([.72,1.18,1.37])
            oracle=ResponseChannel(np.power(catalog.X_numeric,true_p)@true_w)
            with patch.object(experiment,"JointQuestionPolicy",TrainedPolicyFixture), \
                 patch.object(experiment,"ensure_joint_policy",side_effect=AssertionError("Training is offline")):
                result=text_run(TextOnlyCatalog(catalog),oracle)
            self.assertEqual(result["questions_total"],15)
            self.assertEqual(result["range_questions"],1)
            self.assertEqual(result["adaptive_questions"],14)
            self.assertEqual(result["range_question"]["cost"],1)
            self.assertEqual(len(oracle.calls),14)
            self.assertEqual(len(set(oracle.calls)),14)
            self.assertEqual(result["power_range"],(.5,1.5))
            powers=np.asarray(result["powers_estimate"])
            self.assertTrue(np.all((powers>=.5)&(powers<=1.5)))
            self.assertGreater(np.linalg.norm(powers-result["initial_powers"]),1e-5)
            self.assertGreater(np.linalg.norm(result["weights_estimate"]-result["initial_weights"]),1e-5)
            self.assertFalse(np.isin(powers,[.5,1.,1.5]).all())
            for entry,pair in zip(result["trace"],oracle.calls):
                self.assertEqual(entry["pair"],list(pair))
                self.assertEqual(entry["rl_pair"],list(pair))
                self.assertEqual(entry["acquisition_scope"],"bounded_catalog_pool")
                self.assertIn("estimated_powers",entry["context"])
                self.assertIn("elicited_power_range",entry["context"])
                self.assertIn("validated_initial_preferences",entry["context"])
            self.assertTrue(result["membership_certified"])
            self.assertFalse(result["exact_membership"])
            self.assertEqual(result["membership_scope"],"continuous_range_feedback_outer")
            self.assertFalse(result["empirical_membership_certified"])
            self.assertIn("not_certified",result["empirical_membership_scope"])
            self.assertIsNotNone(result["certified_envelope_selected"])

    def test_range_only_budget_uses_no_comparison_and_bad_inputs_fail_before_policy(self):
        with tempfile.TemporaryDirectory() as temporary,prepare_joint_case(temporary,4,3,seed=9) as catalog:
            oracle=ResponseChannel(np.arange(catalog.n))
            with patch.object(experiment,"JointQuestionPolicy",TrainedPolicyFixture):
                result=text_run(TextOnlyCatalog(catalog),oracle,questions=1)
            self.assertEqual(result["questions_total"],1)
            self.assertEqual(result["adaptive_questions"],0)
            self.assertEqual(oracle.calls,[])
            for questions in (0,16,True,1.5):
                with self.subTest(questions=questions),patch.object(experiment,"JointQuestionPolicy") as policy:
                    with self.assertRaises(ValueError):text_run(catalog,oracle,questions=questions)
                    policy.assert_not_called()
            with patch.object(experiment,"JointUtilityLearner") as learner,patch.object(experiment,"JointQuestionPolicy") as policy:
                with self.assertRaises(ValueError):
                    experiment.run_joint_system(catalog,"between -1 and 1", "",[],oracle,checkpoint="unused")
                learner.assert_not_called();policy.assert_not_called()

    def test_every_online_phase_and_summary_is_in_active_time(self):
        clock=SimpleNamespace(now=0.)
        def advance(seconds,result):
            def call(*args,**kwargs):clock.now+=seconds;return result
            return call
        class Learner:
            def __init__(self,*args,**kwargs):
                clock.now+=2
                self.weights=np.array([.5,.5]);self.powers=np.array([1.,1.])
                self.power_range=(.5,1.5);self.last_fit={}
            fit=advance(3,None)
            observe=advance(23,None)
        class Policy(TrainedPolicyFixture):
            def __init__(self,*args,**kwargs):super().__init__();clock.now+=1
            choose=advance(2,(0,np.zeros(8),np.ones(1)))
        class Context:
            graph_metadata={"build_seconds":5}
            def __init__(self,*args,**kwargs):clock.now+=5
            packet=advance(3,{})
        catalog=SimpleNamespace(d=2,n=2,names=["a","b"],X=np.eye(2))
        membership={"selected":np.ones(2,dtype=bool),"point_scores":np.array([.5,.5]),
            "membership_scope":"finite_ensemble_possible_not_certified","seconds":29.,
            "certified_envelope_selected":np.ones(2,dtype=bool)}
        replacements={"time":SimpleNamespace(perf_counter=lambda:clock.now),
            "parse_power_range":advance(5,(.5,1.5)),"JointUtilityLearner":Learner,"JointQuestionPolicy":Policy,
            "parse_user_preferences":advance(7,{"constraints":[],"curvature":[]}),
            "apply_user_preferences":advance(3,{}),"JointGraphContext":Context,
            "propose_joint_pairs":advance(11,([(0,1)],{"scope":"bounded_catalog_pool"})),
            "joint_question_features":advance(2,np.zeros((1,8))),
            "build_question":advance(17,{"wording":"Choose?","backend":"fixture"}),
            "empirical_joint_membership":advance(29,membership),
            "certified_joint_membership":advance(0,{"selected":np.ones(2,dtype=bool),"seconds":0.,
                "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"returns_all":True,
                "excluded_count":0,"time_exhausted":False,"assumptions":"test fixture"})}
        with ExitStack() as stack:
            for name,value in replacements.items():stack.enter_context(patch.object(experiment,name,value))
            stack.enter_context(patch("utility_compare.local_llm.generate_text",advance(31,"A measured summary.")))
            stack.enter_context(patch("utility_compare.local_llm._load_model",side_effect=AssertionError("Model loading is preparation")))
            result=experiment.run_joint_system(catalog,"bounds","",[],advance(19,1),checkpoint="fixture",
                questions=2,backend="huggingface")
        self.assertEqual(result["interaction_seconds"],103.)
        self.assertEqual(result["classification_seconds"],29.)
        self.assertEqual(result["system_body_seconds"],163.)
        self.assertEqual(result["summary_backend"],"frozen_local_model")


class JointCLIIntegrationTests(unittest.TestCase):
    def test_defaults_have_one_seed_and_total_fifteen_cap(self):
        arguments=experiment.parser().parse_args([])
        self.assertEqual(arguments.seeds,[42])
        self.assertEqual(arguments.questions,15)
        self.assertEqual(arguments.power_range,[.5,1.5])
        with patch.object(experiment,"ensure_joint_policy") as train:
            with self.assertRaisesRegex(ValueError,"distinct"):
                experiment.main(["--seeds","42","42","--backend","template"])
            train.assert_not_called()

    def test_two_seed_paired_cli_trains_once_and_resumes_without_rewriting_cases(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as temporary:
            output,work=Path(temporary)/"results",Path(temporary)/"work"
            command=["--attributes","3","--tuples","6","8","--seeds","42","43",
                "--questions","2","--backend","template","--train-d","3","--train-episodes","2",
                "--particles","2","--fit-steps","12","--ensemble-steps","3",
                "--power-range-mode","user_specified","--power-range",".5","1.5",
                "--iod-adaptive-questions","1","--iod-pair-pool","4","--iod-timeout","10",
                "--iod-membership-lp-candidates","1","--iod-membership-seconds","1",
                "--output",str(output),"--work-dir",str(work)]
            actual=experiment.run_joint_system;calls=[]
            def observed_run(catalog,*args,**kwargs):
                calls.append((catalog.n,kwargs["seed"]))
                return actual(catalog,*args,**kwargs)
            with patch("utility_compare.joint_charts.plot_joint_results",return_value=[]), \
                 patch.object(joint_policy,"train_joint_policy",wraps=joint_policy.train_joint_policy) as training, \
                 patch.object(experiment,"run_joint_system",side_effect=observed_run):
                self.assertEqual(experiment.main(command),0)
                self.assertEqual(training.call_count,1)
                self.assertEqual(calls,[(6,42),(8,42),(6,43),(8,43)])
                files=sorted(output.glob("case_*/metrics.json"))
                original={path:path.read_bytes() for path in files}
                checkpoint=next(output.glob("joint_reinforce*.json"))
                checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                self.assertEqual(experiment.main(command+["--resume"]),0)
                self.assertEqual(training.call_count,1)
                self.assertEqual(len(calls),4)
            self.assertEqual({path:path.read_bytes() for path in files},original)
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(),checkpoint_hash)
            frame=pd.read_csv(output/"joint_results.csv")
            self.assertEqual(len(frame),8)
            self.assertFalse(frame.duplicated(["n","d","seed","method"]).any())
            self.assertTrue(frame.groupby(["n","d","method"]).seed.apply(set).map(lambda x:x=={42,43}).all())
            new=frame.loc[frame.method.eq(experiment.NEW_METHOD)]
            baseline=frame.loc[frame.method.eq(experiment.IOD_METHOD)]
            self.assertTrue((new.questions_total==2).all())
            self.assertTrue((new.range_questions+new.adaptive_questions==new.questions_total).all())
            self.assertTrue((baseline.questions_total==6).all())
            self.assertTrue(new[["weight_l1","power_mae","power_rmse"]].notna().all().all())
            self.assertTrue(baseline[["power_mae","power_rmse"]].isna().all().all())
            for path in files:
                case=path.parent
                metadata=json.loads((case/"data_manifest.json").read_text())
                self.assertEqual(metadata["numeric_sha256"],metadata["text_extracted_sha256"])
                with np.load(case/"evaluation_truth.npz") as truth:
                    powers=truth["powers"]
                    self.assertTrue(np.all((powers>=.5)&(powers<=1.5)))
                    self.assertTrue(np.any(np.min(abs(powers[:,None]-np.linspace(.5,1.5,5)),axis=1)>1e-6))
                timing=json.loads((case/"timing.json").read_text())
                self.assertAlmostEqual(timing["system_run_seconds"],timing["system_body_seconds"]+metadata["input_seconds"])
            self.assertEqual(len(list(work.iterdir())),0)
            plan=json.loads((output/"repetition_plan.json").read_text())
            self.assertEqual(plan["paired_cases"],4)
            self.assertEqual(plan["range_question_cost"],1)
            self.assertEqual(plan["new_adaptive_cap"],1)
            summary=pd.read_csv(output/"joint_method_summary.csv")
            self.assertTrue((summary.loc[summary.metric.eq("questions_total"),"count"]==2).all())


if __name__=="__main__":unittest.main()
