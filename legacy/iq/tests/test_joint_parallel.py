"""Independent-case concurrency preserves parameters, seeds and checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare import joint_experiment as experiment


class ExecutionResourceTests(unittest.TestCase):
    def arguments(self,*extra):
        return experiment.parser().parse_args(["--backend","template","--no-iod",*extra])

    def test_auto_caps_cpu_memory_and_nested_threads(self):
        args=self.arguments("--workers","0","--ensemble-workers","2","--threads-per-worker","2")
        with patch.object(experiment,"available_cpu_count",return_value=16), \
             patch.object(experiment,"detected_available_memory_gib",return_value=16.):
            info=experiment.resolve_execution(args,100)
        self.assertLessEqual(info["workers"],4)
        self.assertLessEqual(info["workers"]*info["estimated_case_memory_gib"],12.)
        self.assertLessEqual(info["workers"]*info["ensemble_workers"]*info["threads_per_worker"],16)
        args.ensemble_workers=100
        args.threads_per_worker=100
        with patch.object(experiment,"available_cpu_count",return_value=4):
            info=experiment.resolve_execution(args,100)
        self.assertEqual(info["workers"],1)
        self.assertEqual(info["ensemble_workers"],1)
        self.assertEqual(info["threads_per_worker"],4)

    def test_gpu_rejects_duplicate_models_before_loading_or_training(self):
        with patch.object(experiment,"ensure_joint_policy") as train:
            with self.assertRaisesRegex(ValueError,"one shared GPU"):
                experiment.main(["--workers","2"])
            train.assert_not_called()
        args=experiment.parser().parse_args(["--workers","0","--ensemble-workers","2"])
        self.assertEqual(experiment.resolve_execution(args,9)["workers"],1)

    def test_invalid_resources_fail(self):
        for flags in (("--workers","-1"),("--threads-per-worker","0"),
                      ("--ensemble-workers","0"),("--parallel-memory-gib","nan")):
            with self.subTest(flags=flags),self.assertRaises(ValueError):
                experiment.resolve_execution(self.arguments(*flags),2)


class CaseConcurrencyTests(unittest.TestCase):
    def command(self,root,name,workers=1,backend="process"):
        return ["--attributes","3","--tuples","6","--seeds","42","43",
            "--questions","2","--backend","template","--train-d","3","--train-episodes","2",
            "--particles","2","--fit-steps","8","--ensemble-steps","2","--no-iod",
            "--workers",str(workers),"--parallel-backend",backend,
            "--output",str(root/name),"--work-dir",str(root/(name+"_work"))]

    def test_process_and_thread_cases_match_serial_and_resume_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with patch("utility_compare.joint_charts.plot_joint_results",return_value=[]):
                experiment.main(self.command(root,"serial"))
                for name,backend in (("process","process"),("thread","thread")):
                    experiment.main(self.command(root,name,workers=2,backend=backend))
                    execution=json.loads((root/name/"execution.json").read_text())
                    self.assertEqual(execution["workers"],2)
                    for seed in (42,43):
                        rel=f"case_n6_d3_seed{seed}"
                        serial=root/"serial"/rel
                        parallel=root/name/rel
                        with np.load(serial/"new_estimates.npz") as a,np.load(parallel/"new_estimates.npz") as b:
                            np.testing.assert_allclose(a["weights"],b["weights"],rtol=0,atol=1e-12)
                            np.testing.assert_allclose(a["powers"],b["powers"],rtol=0,atol=1e-12)
                            np.testing.assert_array_equal(a["selected"],b["selected"])
                        with np.load(serial/"evaluation_truth.npz") as a,np.load(parallel/"evaluation_truth.npz") as b:
                            for key in ("weights","powers","power_range"):
                                np.testing.assert_array_equal(a[key],b[key])
                        left=json.loads((serial/"data_manifest.json").read_text())
                        right=json.loads((parallel/"data_manifest.json").read_text())
                        self.assertEqual(left["numeric_sha256"],right["numeric_sha256"])
                    cases=sorted((root/name).glob("case_*/metrics.json"))
                    original={path:path.read_bytes() for path in cases}
                    # Numeric parity is independent of scheduling, but timings
                    # are a measurement: changed worker settings need a new root.
                    with self.assertRaisesRegex(ValueError,"Measurement identity changed"):
                        experiment.main(self.command(root,name,workers=1,backend="thread")+["--resume"])
                    experiment.main(self.command(root,name,workers=2,backend=backend)+["--resume"])
                    self.assertEqual({path:path.read_bytes() for path in cases},original)
                    resumed=json.loads((root/name/"execution.json").read_text())
                    self.assertEqual(resumed["cases_executed"],0)
                    self.assertEqual(resumed["cases_resumed"],2)
            with np.load(root/"serial/case_n6_d3_seed42/evaluation_truth.npz") as a, \
                 np.load(root/"serial/case_n6_d3_seed43/evaluation_truth.npz") as b:
                self.assertFalse(np.array_equal(a["powers"],b["powers"]))
                self.assertFalse(np.array_equal(a["weights"],b["weights"]))

    def test_case_failure_propagates_and_never_writes_completion_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            arguments=experiment.parser().parse_args(self.command(root,"failure"))
            arguments.output.mkdir();arguments.work_dir.mkdir()
            checkpoint=root/"fixture_policy.json"
            checkpoint.write_text("{}")  # The mocked fit fails after checkpoint identity is read.
            with patch.object(experiment,"run_joint_system",side_effect=RuntimeError("fit failed")):
                with self.assertRaisesRegex(RuntimeError,"fit failed"):
                    experiment.run_one_case((arguments,checkpoint,"fixture",1,42,3,6))
            case=arguments.output/"case_n6_d3_seed42"
            self.assertFalse((case/"metrics.json").exists())
            self.assertIn("fit failed",json.loads((case/"case_failure.json").read_text())["error"])


if __name__=="__main__":unittest.main()
