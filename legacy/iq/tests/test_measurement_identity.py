"""Completed and partial caches share execution identities without CUDA loads."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utility_compare.measurement_identity import (build_measurement_identity,collect_hardware_identity,
    dependency_identity,identity_digest,validate_identity)
from utility_compare.joint_progress import identity_fingerprint


def args(**changes):
    value=dict(backend="huggingface",model="/models/qwen",questions=15,particles=2,fit_steps=6,
        ensemble_steps=1,seeds=[42],attributes=[3],tuples=[8],power_range=[.5,1.5],epsilon=.05,
        resume=False,output=Path("/results"),work_dir=Path("/work"),keep_data=False,workers=1,
        ensemble_workers=1,threads_per_worker=1,parallel_backend="process",parallel_memory_gib=None,
        max_cases_per_session=1,plot_partial=False)
    value.update(changes)
    return SimpleNamespace(**value)


def hardware():
    return {"cpu_model":"Test CPU","logical_cpus":12,"affinity_cpus":12,"memory_total_bytes":64*1024**3,
        "gpu":{"status":"available","devices":[{"name":"NVIDIA L4","memory_total_mib":23034,
            "driver_version":"555.1","compute_capability":"8.9"}]}}


def manifest():
    return {"model_id":"Qwen/Qwen3-8B","revision":"a"*40,"complete":True,
        "download_seconds":123.,"download_directory":"/old/path",
        "files":{"config.json":{"bytes":32,"sha256":"b"*64},"weights.safetensors":{"bytes":12345}}}


def identity(arguments=None,**changes):
    values=dict(source_sha256="c"*64,effective_parallel={"workers":1,"threads_per_worker":1,
        "ensemble_workers":1,"parallel_backend":"process"},model_manifest=manifest(),
        environment={},dependency_versions={"python":"3.12","packages":{"numpy":"2.0","torch":"2.6"}},hardware=hardware())
    values.update(changes)
    return build_measurement_identity(arguments or args(),**values)


class MeasurementIdentityTests(unittest.TestCase):
    def test_canonical_identity_is_stable_and_shared_by_progress(self):
        value=identity()
        reordered=dict(reversed(list(value.items())))
        self.assertEqual(identity_digest(value),identity_digest(reordered))
        self.assertEqual(identity_digest(value),identity_fingerprint(value))
        validate_identity(value,reordered)
        self.assertEqual(value["model"]["expected_compute_dtype"],"torch.bfloat16")

    def test_quantization_context_revision_dtype_dependencies_and_hardware_invalidate(self):
        original=identity()
        changed=[]
        changed.append(identity(environment={"UTILITY_LOCAL_LOAD_4BIT":"0"}))
        changed.append(identity(environment={"UTILITY_LOCAL_MAX_INPUT_TOKENS":"8192"}))
        changed.append(identity(environment={"UTILITY_LOCAL_COMPUTE_DTYPE":"float16"}))
        revision=manifest();revision["revision"]="d"*40
        changed.append(identity(model_manifest=revision))
        changed.append(identity(dependency_versions={"python":"3.12","packages":{"numpy":"2.1","torch":"2.6"}}))
        device=hardware();device["gpu"]["devices"][0]["name"]="NVIDIA T4"
        changed.append(identity(hardware=device))
        changed.append(identity(effective_parallel={"workers":2,"threads_per_worker":1,"ensemble_workers":1,"parallel_backend":"process"}))
        changed.append(identity(source_sha256="e"*64))
        for value in changed:
            with self.subTest(digest=identity_digest(value)),self.assertRaisesRegex(ValueError,"fresh output root"):
                validate_identity(value,original)

    def test_snapshot_download_times_and_paths_do_not_change_identity(self):
        first=manifest();second=manifest()
        second.update(download_seconds=999.,download_directory="/new/location",created_at="tomorrow")
        self.assertEqual(identity_digest(identity(model_manifest=first)),identity_digest(identity(model_manifest=second)))
        modified=manifest();modified["files"]["config.json"]["sha256"]="f"*64
        self.assertNotEqual(identity_digest(identity()),identity_digest(identity(model_manifest=modified)))

    def test_cached_snapshot_metadata_can_be_used_without_model_directory(self):
        original=identity()
        # No model files exist; stored immutable metadata may identify a cached
        # measurement, while all current environment/dependency/hardware fields
        # are rebuilt and validated instead of copied from the old execution.
        rebuilt=identity(model_manifest=None,recorded_identity=original)
        validate_identity(rebuilt,original)
        mismatched=identity(model_manifest=None,recorded_identity=original,environment={"UTILITY_LOCAL_LOAD_4BIT":"0"})
        with self.assertRaises(ValueError):validate_identity(mismatched,original)

    def test_requested_revision_cannot_reuse_missing_cached_snapshot_of_another_revision(self):
        original=identity()
        with self.assertRaisesRegex(ValueError,"Requested model revision differs"):
            identity(model_manifest=None,recorded_identity=original,
                environment={"UTILITY_LOCAL_MODEL_REVISION":"d"*40})

    def test_control_only_changes_do_not_change_scientific_identity(self):
        value=identity()
        moved=identity(args(resume=True,output=Path("/other/output"),work_dir=Path("/other/work"),
            keep_data=True,plot_partial=True,max_cases_per_session=9,parallel_backend="thread"))
        validate_identity(moved,value)
        same=identity(effective_parallel={"workers":1,"threads_per_worker":1,"ensemble_workers":1,"parallel_backend":"thread"})
        validate_identity(same,value)

    def test_metadata_inspection_does_not_import_torch_or_allocate_model(self):
        loaded_torch=sys.modules.get("torch")
        reply=SimpleNamespace(returncode=0,stdout="NVIDIA L4, 23034, 555.1, 8.9\n")
        with patch("utility_compare.measurement_identity.subprocess.run",return_value=reply) as run:
            value=collect_hardware_identity()
        self.assertEqual(value["gpu"]["devices"][0]["name"],"NVIDIA L4")
        self.assertNotIn("pid",value)
        self.assertNotIn("free_ram",value)
        self.assertNotIn("memory_free_bytes",value)
        self.assertIs(sys.modules.get("torch"),loaded_torch)
        self.assertNotIn("memory.used"," ".join(run.call_args.args[0]))

    def test_invalid_nonfinite_identity_and_mutable_revision_are_rejected(self):
        with self.assertRaises(ValueError):identity_digest({"bad":float("nan")})
        invalid=manifest();invalid["revision"]="main"
        with self.assertRaisesRegex(ValueError,"immutable"):identity(model_manifest=invalid)
        with self.assertRaisesRegex(ValueError,"immutable model manifest"):identity(model_manifest=None)


class SweepIdentityGateTests(unittest.TestCase):
    def test_exported_rows_distinguish_current_measurements_from_cached_reuse(self):
        from utility_compare import joint_sweep as sweep
        from utility_compare import joint_experiment as engine
        row={"n":8,"d":3,"seed":42,"status":"ok","completed":True,"system_run_seconds":1.}
        record={"source_new_run_id":"case_n8_d3_seed42","new_row":dict(row,method=engine.NEW_METHOD),
            "baseline_rows":{"0":dict(row,method=engine.IOD_METHOD)}}
        with tempfile.TemporaryDirectory() as temporary,patch.object(engine,"write_aggregate"):
            fresh=sweep.write_outputs(temporary,[record],[42],[0],measurement_events={
                "new_case_ids":{"case_n8_d3_seed42"},"baseline_ids":{("case_n8_d3_seed42","0")}})
            cached=sweep.write_outputs(temporary,[record],[42],[0],measurement_events={
                "new_case_ids":set(),"baseline_ids":set()})
        self.assertTrue(all(row["measurement_executed"] and not row["measurement_reused"] for row in fresh))
        self.assertTrue(all(not row["measurement_executed"] and row["measurement_reused"] for row in cached))
        self.assertTrue(all(row["measurement_origin"]=="cached_measurement" for row in cached))
        self.assertNotIn("measurement_executed",record["new_row"])

    def test_model_environment_mismatch_stops_before_cached_inventory_or_model_load(self):
        from utility_compare import joint_sweep as sweep
        from utility_compare import joint_experiment as engine
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model=root/"model";model.mkdir()
            (model/"utility_model_manifest.json").write_text(json.dumps(manifest()))
            command=["--attributes","3","--tuples","6","--seeds","42","--backend","huggingface",
                "--model",str(model),"--output",str(root/"results"),"--work-dir",str(root/"work")]
            with patch.dict("os.environ",{"UTILITY_LOCAL_LOAD_4BIT":"1","UTILITY_LOCAL_MAX_INPUT_TOKENS":"4096"}), \
                 patch("utility_compare.measurement_identity.collect_hardware_identity",return_value=hardware()), \
                 patch("utility_compare.measurement_identity.dependency_identity",return_value={"python":"3.12","packages":{"torch":"2.6"}}), \
                 patch.object(engine,"source_digest",return_value="c"*64), \
                 patch.object(sweep,"case_inventory",return_value=[]) as inventory, \
                 patch.object(engine,"ensure_joint_policy",side_effect=AssertionError("Cached export must not prepare policy")), \
                 patch.object(engine,"prepare_case_model",side_effect=AssertionError("Cached export must not initialize CUDA")):
                self.assertEqual(sweep.main(command),0)
                before=(root/"results/configuration.json").read_bytes()
                execution=json.loads((root/"results/execution.json").read_text())
                self.assertFalse(execution["measurement_executed"])
                self.assertEqual(execution["session_kind"],"cached_export")
                self.assertEqual(execution["new_runs_executed"],0)
                self.assertEqual(execution["iod_runs_executed"],0)
                with patch.dict("os.environ",{"UTILITY_LOCAL_LOAD_4BIT":"0"}),self.assertRaisesRegex(ValueError,"Measurement identity changed"):
                    sweep.main(command+["--resume"])
                self.assertEqual(inventory.call_count,2)  # initial scan + export scan only
                self.assertEqual((root/"results/configuration.json").read_bytes(),before)


if __name__=="__main__":unittest.main()
