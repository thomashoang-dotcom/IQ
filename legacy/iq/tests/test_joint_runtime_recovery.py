"""Bounded sessions retain completed work and defer CUDA on resume."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare import joint_experiment as engine
from utility_compare import joint_sweep as sweep
from utility_compare.joint_data import prepare_joint_case,make_joint_truth,score_values
from utility_compare.joint_progress import load_joint_progress


def charts_disabled(stack):
    stack.enter_context(patch("utility_compare.joint_charts.plot_joint_results",return_value=[]))
    stack.enter_context(patch("utility_compare.joint_sweep_charts.plot_joint_sweep",return_value=[]))


class DurableSessionTests(unittest.TestCase):
    def test_model_identity_ignores_download_time_but_guards_snapshot_bytes(self):
        manifest={"model_id":"Qwen/Qwen3-8B","revision":"abc","files":{"config.json":{"bytes":12,"sha256":"123"}},
            "download_directory":"/content/old","download_seconds":10.}
        fresh={**manifest,"download_directory":"/content/new","download_seconds":42.}
        self.assertEqual(engine.immutable_model_manifest_sha256(manifest),engine.immutable_model_manifest_sha256(fresh))
        self.assertNotEqual(engine.immutable_model_manifest_sha256(manifest),engine.immutable_model_manifest_sha256({**fresh,"revision":"def"}))
        changed={**fresh,"files":{"config.json":{"bytes":12,"sha256":"456"}}}
        self.assertNotEqual(engine.immutable_model_manifest_sha256(manifest),engine.immutable_model_manifest_sha256(changed))

    def command(self,root,*,backend="template"):
        return ["--attributes","3","--tuples","6","8","--seeds","42","--questions","15",
            "--backend",backend,"--train-d","3","--train-episodes","2","--particles","2",
            "--fit-steps","5","--ensemble-steps","1","--iod-question-budgets","0","2",
            "--iod-grid-size","3","--iod-pair-pool","3","--iod-timeout","10",
            "--iod-membership-lp-candidates","1","--iod-membership-seconds","1",
            "--output",str(root/"results"),"--work-dir",str(root/"work")]

    def test_one_case_pause_changes_session_limit_without_repeating_cached_new(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            root=Path(temporary);charts_disabled(stack)
            command=self.command(root)+["--iod-question-budgets","0","--max-cases-per-session","1"]
            self.assertEqual(sweep.main(command),0)
            progress=json.loads((root/"results/session_progress.json").read_text())
            self.assertEqual(progress["completed_cases"],1)
            self.assertEqual(progress["remaining_cases"],1)
            self.assertFalse(progress["all_done"])
            self.assertEqual(progress["status"],"paused")
            cached=root/"results/case_n6_d3_seed42/new_state.json"
            digest=hashlib.sha256(cached.read_bytes()).hexdigest()
            self.assertEqual(sweep.main(command+["--resume","--max-cases-per-session","0"]),0)
            progress=json.loads((root/"results/session_progress.json").read_text())
            self.assertTrue(progress["all_done"])
            self.assertEqual(progress["remaining_cases"],0)
            self.assertEqual(hashlib.sha256(cached.read_bytes()).hexdigest(),digest)

    def test_interrupt_after_one_baseline_then_resume_skips_policy_and_model(self):
        with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
            root=Path(temporary);charts_disabled(stack)
            command=self.command(root,backend="huggingface")+["--tuples","6"]
            # This test mocks inference, but still supplies the immutable
            # snapshot metadata required by the real v4 identity boundary.
            model=root/"fake-model";model.mkdir()
            (model/"utility_model_manifest.json").write_text(json.dumps({"model_id":"Qwen/Qwen3-8B",
                "revision":"b968826d9c46dd6066d109eabc6255188de91218",
                "files":{"config.json":{"bytes":2,"sha256":"a"*64}}}))
            command += ["--model",str(model)]
            actual_new=engine.run_joint_system;actual_iod=engine.launch_iod
            new_calls=[]
            def fast_language(catalog,*args,**kwargs):
                new_calls.append(catalog.n)
                kwargs["backend"]="template"
                return actual_new(catalog,*args,**kwargs)
            def interrupted(catalog,feedback,power_range,scores_path,case,args,seed):
                if args.iod_adaptive_questions==2:raise RuntimeError("simulated runtime disconnect")
                return actual_iod(catalog,feedback,power_range,scores_path,case,args,seed)
            with patch.object(engine,"prepare_case_model",return_value=None), \
                 patch.object(engine,"run_joint_system",side_effect=fast_language), \
                 patch.object(engine,"launch_iod",side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,"runtime disconnect"):sweep.main(command)
            case=root/"results/case_n6_d3_seed42"
            self.assertTrue((case/"metrics.json").is_file())
            self.assertTrue((case/"iod_budget_0/metrics.json").is_file())
            self.assertFalse((case/"iod_budget_2/metrics.json").is_file())
            self.assertTrue((root/"results/all_budget_results.csv").is_file())
            before={name:hashlib.sha256((case/name).read_bytes()).hexdigest() for name in engine.RECOVERY_FILES}
            with patch.object(engine,"ensure_joint_policy",side_effect=AssertionError("No policy preparation for baseline-only resume")), \
                 patch.object(engine,"prepare_case_model",side_effect=AssertionError("No model preparation for baseline-only resume")), \
                 patch("utility_compare.local_llm._load_model",side_effect=AssertionError("No CUDA allocation")), \
                 patch.object(engine,"run_joint_system",side_effect=AssertionError("The completed new system must not run again")):
                self.assertEqual(sweep.main(command+["--resume"]),0)
                # An entirely cached rerun also avoids loading either dependency.
                self.assertEqual(sweep.main(command+["--resume"]),0)
            self.assertEqual(new_calls,[6])
            self.assertEqual({name:hashlib.sha256((case/name).read_bytes()).hexdigest() for name in engine.RECOVERY_FILES},before)
            progress=json.loads((root/"results/session_progress.json").read_text())
            self.assertTrue(progress["all_done"])
            self.assertEqual(progress["pending_new_runs"],0)
            # A mismatched truth artifact is refused before any dependency load.
            with (case/"evaluation_truth.npz").open("ab") as stream:stream.write(b"changed")
            with patch.object(engine,"ensure_joint_policy") as prepare:
                with self.assertRaisesRegex(ValueError,"artifact changed"):sweep.main(command+["--resume"])
                prepare.assert_not_called()


class ExactTurnRecoveryTests(unittest.TestCase):
    def test_answer_before_failed_fit_is_replayed_once_with_exact_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            checkpoint=engine.ensure_joint_policy(root/"policy.json",episodes=2,training_seed=2026,train_d=3,horizon=14,epsilon=.05)
            with prepare_joint_case(root/"catalog",8,3,seed=42) as catalog:
                truth=make_joint_truth(3,seed=1051,power_range=(.5,1.5))
                scores=score_values(catalog.X_numeric,truth["weights"],truth["powers"])
                base_kwargs={"checkpoint":checkpoint,"questions":15,"seed":42,"backend":"template",
                    "particles":2,"fit_steps":6,"ensemble_steps":2}
                def compare(i,j):return 1 if scores[i]>=scores[j] else -1
                baseline=engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,compare,**base_kwargs)
                identity={"source":"fixture-v1","catalog":catalog.metadata["numeric_sha256"],"policy":engine.file_sha256(checkpoint),"model":"template"}
                progress=root/"new_progress.json";calls=[];observations=0
                actual_observe=engine.JointUtilityLearner.observe
                def fail_once(learner,*args,**kwargs):
                    nonlocal observations
                    observations+=1
                    if observations==4:raise RuntimeError("fit interrupted after answer")
                    return actual_observe(learner,*args,**kwargs)
                def observed_compare(i,j):calls.append((i,j));return compare(i,j)
                with patch.object(engine.JointUtilityLearner,"observe",new=fail_once):
                    with self.assertRaisesRegex(RuntimeError,"after answer"):
                        engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,observed_compare,
                            progress_path=progress,progress_identity=identity,**base_kwargs)
                saved=load_joint_progress(progress,identity=identity)
                self.assertEqual(len(saved["history"]),3)
                self.assertIn("choice",saved["pending"])
                resumed=engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,observed_compare,
                    progress_path=progress,progress_identity=identity,**base_kwargs)
                self.assertEqual(len(calls),14)
                self.assertEqual([row["pair"] for row in baseline["trace"]],[row["pair"] for row in resumed["trace"]])
                np.testing.assert_array_equal(baseline["weights_estimate"],resumed["weights_estimate"])
                np.testing.assert_array_equal(baseline["powers_estimate"],resumed["powers_estimate"])
                self.assertTrue(resumed["resumed_interaction"])
                with self.assertRaisesRegex(ValueError,"identity"):
                    engine.run_joint_system(catalog,"0.5 to 1.5","",catalog.names,compare,progress_path=progress,
                        progress_identity={**identity,"source":"changed"},**base_kwargs)


if __name__=="__main__":unittest.main()
