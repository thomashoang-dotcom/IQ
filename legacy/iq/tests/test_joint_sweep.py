"""Paired budgets reuse one new-system run and the same latent utility."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from utility_compare import joint_experiment as engine
from utility_compare import joint_sweep as sweep


class SweepConfigurationTests(unittest.TestCase):
    def test_fixed_fifteen_and_budget_definitions(self):
        args=sweep.parser().parse_args(["--backend","template"])
        self.assertEqual(args.questions,15)
        self.assertEqual(args.seeds,[42])
        self.assertEqual(args.iod_question_budgets,[0,5,15,30])
        for flags in (("--questions","14"),("--tuples","5"),("--no-iod",),
                      ("--iod-question-budgets","0","0"),("--iod-question-budgets","-1")):
            with self.subTest(flags=flags),self.assertRaises(ValueError):
                sweep.validate(sweep.parser().parse_args(["--backend","template",*flags]))


class PairedBudgetIntegrationTests(unittest.TestCase):
    def command(self,root):
        return ["--attributes","3","--tuples","6","8","--seeds","42",
            "--questions","15","--backend","template","--train-d","3","--train-episodes","2",
            "--particles","2","--fit-steps","6","--ensemble-steps","1",
            "--iod-question-budgets","0","2","--iod-grid-size","3","--iod-pair-pool","3",
            "--iod-timeout","10","--iod-membership-lp-candidates","1","--iod-membership-seconds","1",
            "--output",str(root/"results"),"--work-dir",str(root/"work")]

    def test_new_runs_once_per_size_and_rows_timing_are_reused_across_budgets(self):
        # Suppress only chart generation; every numerical learner/baseline runs.
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);command=self.command(root)
            actual=engine.run_joint_system;calls=[]
            def observe(catalog,*args,**kwargs):
                calls.append((catalog.n,catalog.d,kwargs["seed"]))
                return actual(catalog,*args,**kwargs)
            with patch.object(engine,"run_joint_system",side_effect=observe), \
                 patch.object(engine,"ensure_joint_policy",wraps=engine.ensure_joint_policy) as prepare, \
                 patch("utility_compare.joint_charts.plot_joint_results",return_value=[]), \
                 patch("utility_compare.joint_sweep_charts.plot_joint_sweep",return_value=[]):
                self.assertEqual(sweep.main(command),0)
                self.assertEqual(calls,[(6,3,42),(8,3,42)])
                self.assertEqual(prepare.call_count,1)
                result=root/"results"
                combined=pd.read_csv(result/"all_budget_results.csv")
                self.assertEqual(len(combined),8)
                self.assertFalse(combined.duplicated(["n","d","seed","method","iod_adaptive_budget"]).any())
                self.assertTrue(combined.measurement_executed.all())
                self.assertFalse(combined.measurement_reused.any())
                self.assertTrue(combined.measurement_identity_sha256.notna().all())
                self.assertEqual(combined.measurement_identity_sha256.nunique(),1)
                new=combined.loc[combined.method.eq(engine.NEW_METHOD)]
                baseline=combined.loc[combined.method.eq(engine.IOD_METHOD)]
                self.assertTrue(new.shared_new_run.all())
                self.assertFalse(baseline.shared_new_run.any())
                self.assertTrue((new.questions_total==15).all())
                self.assertTrue((baseline.questions_total==baseline.d+2+baseline.iod_adaptive_budget).all())
                self.assertTrue(new[["weight_l1","power_mae","power_rmse"]].notna().all().all())
                self.assertTrue(baseline[["power_mae","power_rmse"]].isna().all().all())
                self.assertTrue(new.groupby(["n","d","seed"]).system_run_seconds.nunique().eq(1).all())
                for budget in (0,2):
                    frame=pd.read_csv(result/f"budget_{budget}/joint_results.csv")
                    self.assertEqual(len(frame),4)
                    self.assertFalse(frame.duplicated(["n","d","seed","method"]).any())
                execution=json.loads((result/"execution.json").read_text())
                unique=new.drop_duplicates(["n","d","seed"])
                self.assertAlmostEqual(execution["unique_new_system_seconds"],unique.system_run_seconds.sum())
                self.assertEqual(execution["new_runs_executed"],2)
                self.assertEqual(execution["iod_runs_executed"],4)
                immutable=sorted(result.glob("case_*/new_state.json"))+sorted(result.glob("case_*/iod_budget_*/iod_state.json"))
                original={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in immutable}
                self.assertEqual(sweep.main(command+["--resume","--parallel-backend","thread"]),0)
                self.assertEqual(len(calls),2)
                self.assertEqual({path:hashlib.sha256(path.read_bytes()).hexdigest() for path in immutable},original)
                resumed=json.loads((result/"execution.json").read_text())
                self.assertEqual(resumed["new_runs_executed"],0)
                self.assertEqual(resumed["iod_runs_executed"],0)
                self.assertFalse(resumed["measurement_executed"])
                self.assertEqual(resumed["session_kind"],"cached_export")
                cached_rows=pd.read_csv(result/"all_budget_results.csv")
                self.assertFalse(cached_rows.measurement_executed.any())
                self.assertTrue(cached_rows.measurement_reused.all())
                # Remove one budget completion to simulate interruption after a
                # complete new run. Its missing data rebuilds without rerunning it.
                case=result/"case_n6_d3_seed42"
                (case/"sweep_metrics.json").unlink()
                (case/"iod_budget_2/metrics.json").unlink()
                self.assertEqual(sweep.main(command+["--resume"]),0)
                self.assertEqual(len(calls),2)
                partial=json.loads((result/"execution.json").read_text())
                self.assertEqual(partial["new_runs_executed"],0)
                self.assertEqual(partial["iod_runs_executed"],1)
                self.assertTrue(partial["measurement_executed"])
                partial_rows=pd.read_csv(result/"all_budget_results.csv")
                self.assertEqual(int(partial_rows.measurement_executed.sum()),1)
                measured=partial_rows.loc[partial_rows.measurement_executed].iloc[0]
                self.assertEqual((measured.n,measured.method,measured.iod_adaptive_budget),(6,engine.IOD_METHOD,2))
                self.assertEqual(hashlib.sha256((case/"new_state.json").read_bytes()).hexdigest(),original[case/"new_state.json"])
            for n in (6,8):
                case=root/"results"/f"case_n{n}_d3_seed42"
                original=json.loads((case/"data_manifest.json").read_text())
                for budget in (0,2):
                    provenance=json.loads((case/f"iod_budget_{budget}/shared_input_provenance.json").read_text())
                    self.assertEqual(provenance["numeric_sha256"],original["numeric_sha256"])
                    self.assertTrue(provenance["same_catalog_and_truth_as_new_run"])
                    excerpts=case/f"iod_budget_{budget}/queried_catalog.jsonl"
                    self.assertTrue(excerpts.is_file())
                    if budget:
                        self.assertTrue(all("paragraph" in json.loads(line) for line in excerpts.read_text().splitlines()))
                with np.load(case/"new_estimates.npz") as estimates:
                    self.assertEqual(estimates["powers"].shape,(3,))

    def test_spawn_case_workers_export_distinct_paired_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            command=self.command(root)+["--tuples","6","--seeds","42","43",
                "--iod-question-budgets","0","--iod-memory-gib","2","--workers","2"]
            with patch("utility_compare.joint_charts.plot_joint_results",return_value=[]), \
                 patch("utility_compare.joint_sweep_charts.plot_joint_sweep",return_value=[]), \
                 patch.object(engine,"available_cpu_count",return_value=4), \
                 patch.object(engine,"detected_available_memory_gib",return_value=16.):
                self.assertEqual(sweep.main(command),0)
            frame=pd.read_csv(root/"results/all_budget_results.csv")
            self.assertEqual(len(frame),4)
            self.assertEqual(set(frame.seed),{42,43})
            self.assertFalse(frame.duplicated(["n","d","seed","method","iod_adaptive_budget"]).any())
            self.assertTrue((frame.loc[frame.method.eq(engine.NEW_METHOD),"questions_total"]==15).all())
            self.assertEqual(json.loads((root/"results/execution.json").read_text())["workers"],2)


if __name__=="__main__":unittest.main()
