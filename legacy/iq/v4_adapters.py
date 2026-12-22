"""Shared-catalog access to the v4 system and its IOD off-grid comparator."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from utility_compare import joint_experiment as engine
from utility_compare.continuous_iod import simulate_iod_initial_feedback
from utility_compare.joint_data import attribute_names, render_paragraph, score_values, simulate_range_answer
from utility_compare.joint_policy import ensure_joint_policy, verify_evaluation_seed
from utility_compare.measurement_identity import collect_hardware_identity, dependency_identity, identity_digest, validate_identity


class V4Catalog:
    """Use the exact scored numeric catalog and render evidence on demand."""

    def __init__(self, matrix, seed=0):
        values = np.asarray(matrix, dtype=np.float64).view()
        if values.ndim != 2 or min(values.shape) < 2:
            raise ValueError("The matched catalog needs at least two tuples and two attributes")
        for start in range(0, len(values), 64):
            block = values[start:start + 64]
            if not np.isfinite(block).all() or np.any((block < 0) | (block > 1)):
                raise ValueError("Catalog entries must be finite and in [0, 1]")
        values.flags.writeable = False
        self.X = self.X_numeric = values
        self.n, self.d = values.shape
        self.names = self.attribute_names = attribute_names(self.d)
        self.seed = int(seed)
        self.numeric_sha256 = engine.array_sha256(values)
        self.metadata = {
            "numeric_sha256": self.numeric_sha256,
            "representation": "shared normalized numeric input; grounded descriptions rendered from observable rows",
            "input_seconds": 0.,
        }

    def scores(self, weights, powers, batch_rows=64):
        return score_values(self.X, weights, powers, batch_rows)

    def row_values(self, index):
        return np.array(self.X[index], copy=True)

    def read_paragraph(self, index):
        return render_paragraph(int(index), self.X[index])


def make_iod_feedback(weights, power_range=(.5, 1.5)):
    """Evaluator-side simulator. The learner receives only these responses."""
    return simulate_iod_initial_feedback(weights, power_range)


def prepare_v4_policy(path, *, episodes=48, train_d=12, seed=2026, epsilon=.05):
    path = Path(path).resolve()
    already_present = path.is_file()
    started = time.perf_counter()
    path = ensure_joint_policy(path, episodes=episodes, training_seed=seed, train_d=train_d, horizon=14,
                               epsilon=epsilon)
    elapsed = time.perf_counter() - started
    payload = json.loads(path.read_text(encoding="utf-8"))
    return path, {
        "offline_training_seconds": None if already_present else elapsed,
        "policy_preparation_seconds": elapsed,
        "policy_reused": already_present,
        "policy_sha256": engine.file_sha256(path),
        "training_config": payload["training_config"],
    }


def _catalog_hash(catalog):
    digest = getattr(catalog, "numeric_sha256", None)
    return digest or engine.array_sha256(catalog.X_numeric)


def _identity(catalog, parameters, provenance, *, backend="template"):
    base = {
        "adapter_sha256": engine.file_sha256(__file__),
        "v4_source_sha256": engine.source_digest(),
        "numeric_catalog_sha256": _catalog_hash(catalog),
        "shape": [catalog.n, catalog.d],
        "parameters": parameters,
        "provenance": provenance or {},
        "hardware": collect_hardware_identity(),
        "dependencies": dependency_identity(backend),
    }
    return engine.plain(base)


def _check_saved_identity(path, identity):
    if path.is_file():
        validate_identity(identity, json.loads(path.read_text(encoding="utf-8")))
    else:
        engine.save_json(path, identity)


def _cached_result(path, identity):
    if not path.is_file():
        return None
    cache = json.loads(path.read_text(encoding="utf-8"))
    validate_identity(identity, cache["identity"])
    result = cache["result"]
    if identity_digest(result) != cache["result_sha256"]:
        raise ValueError("Cached measurement checksum mismatch")
    for key in ("selected", "empirical_selected", "certified_envelope_selected", "point_scores", "weights_estimate",
                "powers_estimate", "initial_weights", "initial_powers", "diagnostic_weights", "grid_theta", "grid_coefficients",
                "theta", "power_grid"):
        value = result.get(key)
        if value is not None:
            result[key] = np.asarray(value)
    return _measurement_flags(result, reused=True)


def _finish_result(path, identity, result):
    serializable = engine.plain(result)
    engine.save_json(path, {"identity": identity, "result_sha256": identity_digest(serializable),
                            "result": serializable})
    return _measurement_flags(result, reused=False)


def _measurement_flags(result, *, reused):
    return {**result, "measurement_executed": not reused, "measurement_reused": reused}


def _observed_v4_runner():
    """Expose recommendation checkpoints while retaining the released v4 loop."""
    source = inspect.getsource(engine.run_joint_system)
    changes = (
        ('wording_mode="grounded",feedback_mode="truthful"):',
         'wording_mode="grounded",feedback_mode="truthful",point_observer=None):'),
        ('    context=JointGraphContext(catalog,seed=seed,initial_preferences=parsed)',
         '    context=JointGraphContext(catalog,seed=seed % (2**31),initial_preferences=parsed)'),
        ('    persist(pending)\n    for turn in range(len(history),questions-1):',
         '    if point_observer is not None and not history:\n'
         '        point_observer(1, learner, started, elapsed_before)\n'
         '    persist(pending)\n    for turn in range(len(history),questions-1):'),
        ('        pending=None;persist(None)\n    interaction_seconds=',
         '        if point_observer is not None:\n'
         '            point_observer(1+len(history), learner, started, elapsed_before)\n'
         '        pending=None;persist(None)\n    interaction_seconds='),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError("The bundled v4 runner changed at a recommendation observation hook")
        source = source.replace(old, new, 1)
    scope = dict(vars(engine))
    exec(compile(source, "<v4 runner with point-output observation>", "exec"), scope)
    return scope["run_joint_system"]


def _point_observer(catalog, path, identity, requested_budgets):
    ident = identity_digest(identity)
    if path.is_file():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if recorded["measurement_identity_sha256"] != ident:
            raise ValueError("Point checkpoints belong to a different measurement")
        entries = recorded["checkpoints"]
        if identity_digest({"checkpoints": entries}) != recorded["checkpoints_sha256"]:
            raise ValueError("Point checkpoints failed their integrity check")
        checkpoints = {row["charged_turns"]: row for row in entries}
    else:
        checkpoints = {}

    def observe(turn, learner, start, previous_seconds):
        if turn not in requested_budgets:
            return
        if turn in checkpoints:
            # Recovery may rebuild a fitted turn that already has a point output.
            # Older durable elapsed time is kept for the original recommendation.
            return
        scoring_started = time.perf_counter()
        point = int(np.argmax(score_values(catalog.X, learner.weights, learner.powers)))
        now = time.perf_counter()
        checkpoints[turn] = {
            "charged_turns": turn, "comparisons": turn - 1,
            "recommended_id": point, "online_seconds": previous_seconds + now - start,
            "point_scoring_seconds": now - scoring_started,
        }
        recorded_rows = [checkpoints[key] for key in sorted(checkpoints)]
        engine.save_json(path, {
            "measurement_identity_sha256": ident,
            "checkpoints_sha256": identity_digest({"checkpoints": recorded_rows}),
            "checkpoints": recorded_rows,
        })

    return checkpoints, observe


def _local_model_configuration(backend, model_name):
    if backend == "template":
        return {"backend": backend}
    if backend not in {"hf", "huggingface", "local_llm"}:
        raise ValueError("Use the v4 grounded templates or an explicitly prepared local model")
    requested = model_name or os.environ.get("UTILITY_LOCAL_MODEL_DIR")
    if not requested:
        raise ValueError("Provide the verified local model directory")
    directory = Path(requested).expanduser().resolve()
    manifest_path = directory / "utility_model_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Prepare the pinned v4 local model snapshot before selecting this backend")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "backend": backend, "model_id": manifest["model_id"], "revision": manifest["revision"],
        "manifest_sha256": engine.immutable_model_manifest_sha256(manifest),
        "load_4bit": os.environ.get("UTILITY_LOCAL_LOAD_4BIT", "1"),
        "max_input_tokens": os.environ.get("UTILITY_LOCAL_MAX_INPUT_TOKENS", "4096"),
        "compute_dtype": os.environ.get("UTILITY_LOCAL_COMPUTE_DTYPE", "auto"),
    }


def run_v4_new(
    catalog, compare, *, policy_path, output_dir, seed, power_range=(.5, 1.5), initial_context=None,
    epsilon=.05, questions=15, fit_steps=80, ensemble_steps=12, particles=8, ensemble_workers=1,
    certify_seconds=15., certify_candidates=64, certify_anchors=4, backend="template", model_name=None,
    provenance=None, checkpoint_budgets=None, evaluation_seeds=None, feedback_mode="truthful",
):
    """Run the original observable v4 loop once and preserve both membership outputs.

    `compare(i, j)` supplies a signed preference. `provenance` can identify
    seeds and the feedback protocol, and must never contain hidden parameters.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_path = Path(policy_path)
    context = initial_context or {"text": "", "schema": [], "evidence": [], "question_cost": 0,
                                  "protocol": "no volunteered preference paragraph"}
    if context.get("question_cost", 0) != 0:
        raise ValueError("Only already-volunteered context fits this fixed one-range-plus-comparisons protocol")
    range_answer = simulate_range_answer({"power_range": power_range})
    policy_config = json.loads(policy_path.read_text(encoding="utf-8"))["training_config"]
    if evaluation_seeds is not None:
        verify_evaluation_seed(evaluation_seeds["catalog_seed"], policy_config, user_seed=evaluation_seeds["user_seed"])
    selected_budgets = tuple(range(1, questions + 1)) if checkpoint_budgets is None else tuple(checkpoint_budgets)
    requested_budgets = sorted(set(selected_budgets) | {1, questions})
    if any(isinstance(turn, bool) or not isinstance(turn, int) or not 1 <= turn <= questions for turn in requested_budgets):
        raise ValueError("Point-output checkpoints must be within the charged-turn cap")
    model = _local_model_configuration(backend, model_name)
    identity = _identity(catalog, {
        "method": engine.NEW_METHOD, "epsilon": epsilon, "questions": questions, "seed": seed,
        "fit_steps": fit_steps, "ensemble_steps": ensemble_steps, "particles": particles,
        "ensemble_workers": ensemble_workers, "certify_seconds": certify_seconds,
        "certify_candidates": certify_candidates, "certify_anchors": certify_anchors,
        "policy_sha256": engine.file_sha256(policy_path), "range_answer": range_answer["text"],
        "initial_context_sha256": identity_digest(context), "model": model,
        "feedback_mode": feedback_mode, "checkpoint_budgets": requested_budgets,
    }, provenance, backend=backend)

    _check_saved_identity(output_dir / "measurement_identity.json", identity)
    completed = output_dir / "new_result.json"
    cached = _cached_result(completed, identity)
    if cached is not None:
        return cached

    checkpoints, observe = _point_observer(catalog, output_dir / "recommendation_checkpoints.json",
                                           identity, set(requested_budgets))
    warmup_started = time.perf_counter()
    if backend != "template":
        engine.prepare_case_model(SimpleNamespace(backend=backend, model=model_name, output=output_dir))
    warmup_seconds = time.perf_counter() - warmup_started if backend != "template" else 0.
    result = _observed_v4_runner()(catalog, range_answer["text"], context["text"], context["schema"], compare,
        checkpoint=policy_path, questions=questions, seed=seed, epsilon=epsilon, backend=backend, model_name=model_name,
        particles=particles, fit_steps=fit_steps, ensemble_steps=ensemble_steps, ensemble_workers=ensemble_workers,
        progress_path=output_dir / "new_progress.json", progress_identity=identity, new_certify_seconds=certify_seconds,
        new_certify_candidates=certify_candidates, new_certify_anchors=certify_anchors, feedback_mode=feedback_mode,
        point_observer=observe)

    actual_turns = result["questions_total"]
    recommendation = int(np.argmax(result["point_scores"]))
    final_point = checkpoints.get(actual_turns)
    if final_point is not None and final_point["recommended_id"] != recommendation:
        raise RuntimeError("Point checkpoint differs from the completed v4 point prediction")
    if final_point is None:
        # An earlier native stop outside the configured checkpoint budgets.
        # Keep the final recommendation and expose the wider timing scope.
        final_point = {"charged_turns": actual_turns, "comparisons": actual_turns - 1,
                       "recommended_id": recommendation, "online_seconds": None, "point_scoring_seconds": None}
        checkpoints[actual_turns] = final_point
    result.update(
        recommended_id=recommendation,
        checkpoints=[checkpoints[turn] for turn in sorted(checkpoints) if turn <= actual_turns],
        top_online_seconds=final_point["online_seconds"],
        online_seconds=result["system_body_seconds"],
        model_warmup_seconds=warmup_seconds,
        point_output_rule="maximum fitted continuous utility, ties by lowest row ID",
        timing_scope="active online through point or full output; offline training and shared input preparation excluded",
        initial_context=context,
        graph_seed=seed % (2**31),
        measurement_identity_sha256=identity_digest(identity),
    )
    return _finish_result(completed, identity, result)


def _failed_iod(error, status, observed=None, elapsed=None):
    return {
        "method": engine.IOD_METHOD, "status": status, "completed": False,
        "selected": None, "questions_total": None, "pairwise_questions": observed,
        "system_run_seconds": None, "failed_attempt_seconds": elapsed,
        "stopping_reason": status, "error": error,
    }


def _iod_worker(task_path):
    """Only observed initialization and answer messages cross the solver boundary."""
    from contextlib import redirect_stdout
    import traceback

    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    reply_stream = sys.stdout
    output = Path(task["result_path"])
    count = 0
    started = time.perf_counter()

    def compare(i, j):
        nonlocal count
        print(json.dumps({"pair": [int(i), int(j)]}), file=reply_stream, flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("Parent pair-answer channel closed")
        reply = json.loads(line)
        count += 1
        return reply["choice"]

    resource_limit = None
    try:
        try:
            import resource
        except ImportError:
            resource = None
        if resource is not None and task["memory_gib"] is not None:
            previous = resource.getrlimit(resource.RLIMIT_AS)
            maximum = int(task["memory_gib"] * 1024**3)
            if previous[1] != resource.RLIM_INFINITY:
                maximum = min(maximum, previous[1])
            resource.setrlimit(resource.RLIMIT_AS, (maximum, previous[1]))
            resource_limit = (resource, previous)
        from utility_compare.continuous_iod import run_offgrid_iod

        matrix = np.load(task["matrix_path"], mmap_mode="r", allow_pickle=False)
        with redirect_stdout(sys.stderr):
            result = run_offgrid_iod(matrix, task["feedback"], compare, task["power_range"],
                adaptive_questions=task["adaptive_questions"], epsilon=task["epsilon"], seed=task["seed"],
                grid_size=task["grid_size"], pair_pool_size=task["pair_pool"], time_limit_seconds=task["timeout"],
                membership_lp_candidates=task["membership_lp_candidates"], membership_lp_seconds=task["membership_seconds"],
                feature_path=task["feature_path"])
    except Exception as exc:
        result = _failed_iod(f"{type(exc).__name__}: {exc}", "resource_limited" if isinstance(exc, MemoryError) else "failed",
                             count, time.perf_counter() - started)
        traceback.print_exc(file=sys.stderr)
    finally:
        if resource_limit is not None:
            resource_limit[0].setrlimit(resource_limit[0].RLIMIT_AS, resource_limit[1])
    engine.save_json(output, result)


def _run_iod_process(task_path, task, compare, log_path):
    env = os.environ.copy()
    paths = [str(Path(__file__).resolve().parent), str(Path(engine.__file__).resolve().parents[1])]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    start = time.perf_counter()
    deadline = start + task["timeout"] + task["membership_seconds"] + 90
    observed = 0
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, "-u", "-m", "v4_adapters", "--iod-worker", str(task_path)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                              encoding="utf-8", env=env) as process:
            try:
                with selectors.DefaultSelector() as poller:
                    poller.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = max(0., deadline - time.perf_counter())
                        if not poller.select(remaining):
                            return _failed_iod("Worker watchdog expired; no complete measurement", "timed_out", observed,
                                               time.perf_counter() - start)
                        line = process.stdout.readline()
                        if not line:
                            break
                        request = json.loads(line)
                        i, j = request["pair"]
                        reply = compare(i, j)
                        choice = reply.get("choice") if isinstance(reply, dict) else reply
                        if isinstance(choice, (bool, np.bool_)) or choice not in (-1, 0, 1):
                            raise ValueError("Pair-answer callback must return -1, 0, or 1")
                        process.stdin.write(json.dumps({"choice": int(choice)}) + "\n")
                        process.stdin.flush()
                        observed += 1
                process.wait(timeout=max(1., deadline - time.perf_counter()))
            except subprocess.TimeoutExpired:
                return _failed_iod("Worker watchdog expired during shutdown", "timed_out", observed,
                                   time.perf_counter() - start)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    result_path = Path(task["result_path"])
    if not result_path.is_file():
        return _failed_iod(f"Worker exited with code {process.returncode}; see the worker log",
                           "resource_limited" if process.returncode < 0 else "failed", observed, time.perf_counter() - start)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("completed") and result["pairwise_questions"] != observed:
        raise RuntimeError("IOD's observed callback count differs from its reported comparison count")
    return result


def run_v4_iod(
    catalog, compare, *, feedback, output_dir, seed, adaptive_questions, power_range=(.5, 1.5), epsilon=.05,
    timeout=120., membership_seconds=15., membership_lp_candidates=32, pair_pool=8, grid_size=5,
    memory_gib=6., provenance=None,
):
    """Run the off-grid v4 IOD baseline in an isolated bounded subprocess."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = {"method": engine.IOD_METHOD, "adaptive_questions": adaptive_questions, "seed": seed,
                  "power_range": list(power_range), "epsilon": epsilon, "timeout": timeout,
                  "membership_seconds": membership_seconds, "membership_lp_candidates": membership_lp_candidates,
                  "pair_pool": pair_pool, "grid_size": grid_size, "memory_gib": memory_gib,
                  "initial_feedback_sha256": identity_digest(feedback)}
    identity = _identity(catalog, parameters, provenance)
    _check_saved_identity(output_dir / "measurement_identity.json", identity)
    completed = output_dir / "iod_result.json"
    cached = _cached_result(completed, identity)
    if cached is not None:
        return cached

    # This shared file contains only observable catalog values.
    matrix_path = output_dir.parent / ("observable_catalog_" + _catalog_hash(catalog)[:20] + ".npy")
    if matrix_path.exists():
        data = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        try:
            if data.shape != (catalog.n, catalog.d) or engine.array_sha256(data) != _catalog_hash(catalog):
                raise ValueError("On-disk observable catalog differs from the case catalog")
        finally:
            data._mmap.close()
    else:
        with tempfile.TemporaryDirectory(dir=matrix_path.parent, prefix="catalog_") as staging:
            temporary = Path(staging) / "catalog.npy"
            np.save(temporary, catalog.X_numeric, allow_pickle=False)
            temporary.replace(matrix_path)
    task = {**parameters, "feedback": feedback, "matrix_path": str(matrix_path),
            "feature_path": str(output_dir / "iod_work_features.npy"), "result_path": str(output_dir / "iod_worker_result.json")}
    task_path = output_dir / "iod_job.json"
    result_path = Path(task["result_path"])
    result_path.unlink(missing_ok=True)
    engine.save_json(task_path, task)
    try:
        result = _run_iod_process(task_path, task, compare, output_dir / "iod_worker.log")
    finally:
        Path(task["feature_path"]).unlink(missing_ok=True)
    if result.get("selected") is not None:
        result["selected"] = np.asarray(result["selected"], dtype=bool)
    if result.get("point_scores") is not None:
        result["point_scores"] = np.asarray(result["point_scores"], dtype=float)
        result["diagnostic_recommended_id"] = int(np.argmax(result["point_scores"]))
        result["diagnostic_point_output_rule"] = "maximum grid score at mean of feasible IOD witnesses, ties by row ID"
    result.update(online_seconds=result.get("system_run_seconds"), measurement_identity_sha256=identity_digest(identity))
    if result["status"] in {"timed_out", "resource_limited", "failed"}:
        engine.save_json(output_dir / "iod_failed_attempt.json", result)
        return _measurement_flags(result, reused=False)
    (output_dir / "iod_failed_attempt.json").unlink(missing_ok=True)
    return _finish_result(completed, identity, result)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--iod-worker":
        raise SystemExit("This module is normally called through the benchmark notebook")
    _iod_worker(sys.argv[2])
