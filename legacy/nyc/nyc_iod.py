"""NYC adapter for the archived v4 IOD off-grid baseline, with no oracle access.

run_iod(X, ids, ask, config, workdir) uses normalized public benefit features.
ask.initialize_iod() returns the observed power_range, mass_order, reference,
ratio_lower, ratio_upper, and questions_total=d+2. The reference is the first
entry of the descending swing-mass order; ratio intervals are relative to it.
An evaluator may generate these public responses with the archive's
simulate_iod_initial_feedback. ask(i, j) takes row positions and returns A,
B or tie. config['power_range'] records the public elicited range.

Default 15 total responses: d+2 initial and at most 15-(d+2) adaptive.
iod_adaptive_questions explicitly chooses another adaptive-budget reference.
"""

from collections import Counter
from functools import lru_cache
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


_MODULE_HASHES = {
    "continuous_iod.py": "810a44d473cee30d617582e3c2ae654a0c2d60068b9f637fb8cac743e02578c6",
    "iod_lp.py": "5559bcbe1f8d06e2c4aa106de32fc05b2bf84c620cd289a637e9eb4351f7d900",
    "iod_adapter.py": "02e3787e72ed6ded8fcb59da82d1d04cb8c359ee8f45a99807d27a68363084ac",
}


@lru_cache(maxsize=None)
def _load_native(root):
    """Load the pinned IOD package without shadowing IQ's utility_compare."""
    package = root / "utility_compare"
    for filename, digest in _MODULE_HASHES.items():
        if hashlib.sha256((package / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archived IOD source identity mismatch: {filename}")
    name = "_nyc_iod_" + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    native = importlib.import_module(f"{name}.continuous_iod")
    native.load_iod(download=False)  # Also verifies the original selector notebook hash.
    return native


def _json_values(value):
    if isinstance(value, dict):
        return {k: _json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_values(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_iod(X, ids, ask, config, workdir):
    """Return row-index outputs, charged transcript and warm set-output timings."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) < 2 or not np.isfinite(X).all():
        raise ValueError("IOD requires at least two rows and columns and finite features")
    if np.any((X < 0) | (X > 1)) or len(ids) != len(X):
        raise ValueError("Use one ID per row and normalized benefit features in [0,1]")
    n, d = X.shape
    mandatory = d + 2
    adaptive = config.get("iod_adaptive_questions", config.get("turn_budget", 15) - mandatory)
    if not isinstance(adaptive, (int, np.integer)) or isinstance(adaptive, bool) or adaptive < 0:
        raise ValueError("IOD adaptive budget must be a nonnegative integer after initialization")
    root = Path(config.get("iod_source_root", Path(__file__).parent / "vendor" / "iod"))
    prep = perf_counter()
    native = _load_native(root.resolve())
    preparation_s = perf_counter() - prep
    Path(workdir).mkdir(parents=True, exist_ok=True)
    public_range = list(config["power_range"])
    native.observed_power_grid(public_range)
    start = perf_counter()
    init_started = perf_counter()
    supplied = ask.initialize_iod()
    init_wait = perf_counter() - init_started
    fields = ("power_range", "mass_order", "reference", "ratio_lower", "ratio_upper", "questions_total")
    feedback = {k: _json_values(supplied[k]) for k in fields}
    order, ref, lower, upper = native._validated_feedback(feedback, d, np.asarray(public_range))
    rank = np.argsort(order)
    transcript = [
        {"turn": 1, "type": "power_range", "answer": feedback["power_range"]},
        {"turn": 2, "type": "swing_calibration", "reference": ref},
    ]
    for j in range(d):
        transcript.append({
            "turn": 3 + j, "type": "attribute_swing", "attribute": j,
            "rank": int(rank[j]) + 1, "relative_to": ref,
            "ratio_lower": float(lower[j]), "ratio_upper": float(upper[j]),
        })
    pair_wait = 0.0

    def compare(i, j):
        nonlocal pair_wait
        then = perf_counter()
        answer = ask(i, j)
        pair_wait += perf_counter() - then
        if answer not in ("A", "B", "tie"):
            raise ValueError("IOD comparison answer must be A, B or tie")
        transcript.append({"turn": len(transcript) + 1, "type": "pairwise",
                           "i": i, "j": j, "id_i": _json_values(ids[i]),
                           "id_j": _json_values(ids[j]), "answer": answer})
        return {"A": 1, "B": -1, "tie": 0}[answer]

    # A unique memmap per invocation permits retries and independent concurrent cases.
    with TemporaryDirectory(prefix="iod-", dir=workdir) as temp:
        result = native.run_offgrid_iod(
            X, feedback, compare, power_range=public_range,
            adaptive_questions=adaptive, epsilon=config.get("epsilon", 0.05),
            seed=config.get("seed", 42), grid_size=5, pair_pool_size=8,
            time_limit_seconds=config.get("iod_interaction_seconds", 120.0),
            membership_lp_candidates=32,
            membership_lp_seconds=config.get("iod_membership_seconds", 15.0),
            batch_rows=64, feature_path=Path(temp) / "Phi.npy")
    if result["questions_total"] != len(transcript):
        raise RuntimeError("Native IOD and the charged transcript disagree")
    for answer, detail in zip(transcript[mandatory:], result["trace"], strict=True):
        if detail["pair"] != [answer["i"], answer["j"]]:
            raise RuntimeError("Native IOD comparison order disagrees with callback")
        answer.update(applied=detail["constraint_applied"], width=detail["width"])
    outputs = {}
    membership = result.get("membership", {})
    if result["selected"] is not None:
        if not result["membership_certified"]:
            raise RuntimeError("Unexpected uncertified output from the pinned IOD adapter")
        selected = np.asarray(result["selected"], dtype=bool)
        if selected.shape != (n,):
            raise RuntimeError("Native IOD outer mask has the wrong shape")
        output_name = "certified_outer" if config.get("trusted_features", True) else "observed_feature_outer"
        outputs[output_name] = np.flatnonzero(selected).tolist()
    elapsed = perf_counter() - start
    return _json_values({
        "method": result["method"], "outputs": outputs, "transcript": transcript,
        "completed": result["completed"], "status": result["status"],
        "stopping_reason": result["stopping_reason"],
        "charged_turns": len(transcript), "initialization_questions": mandatory,
        "comparisons": result["pairwise_questions"], "applied_comparisons": result["applied_pairwise_questions"],
        "requested_adaptive_questions": adaptive, "requested_total_turns": mandatory + adaptive,
        "adaptive_budget_reached": result["pairwise_questions"] == adaptive,
        "limits": {
            "selector_pool_size": 8, "grid_atoms": 5, "membership_candidate_cap": 32,
            "interaction_seconds": config.get("iod_interaction_seconds", 120.0),
            "membership_seconds": config.get("iod_membership_seconds", 15.0),
        },
        "timing": {
            "online_seconds": elapsed - init_wait - pair_wait, "elapsed_seconds": elapsed,
            "source_prepare_seconds_excluded": preparation_s,
            "simulator_seconds_excluded": init_wait + pair_wait,
            "native_seconds_including_pair_callback": result["system_run_seconds"],
            "feature_build_seconds": result["feature_build_seconds"],
            "native_interaction_seconds_including_pair_callback": result["interaction_seconds"],
            "classification_seconds": result["classification_seconds"],
        },
        "certificate": {
            "scope": result["membership_scope"], "exact_membership": False,
            "model": "Nonnegative simplex-weighted additive powers on the supplied benefit features",
            "assumptions": "Faithful features, true powers in the elicited interval, truthful swing ranks, ratio bounds and comparisons; ties encode equal utilities.",
            "numerics": "Archived bounded pairwise classifier and guarded floating-point dual bounds; unresolved rows remain selected.",
            "power_grid": result["power_grid"], "delta": result["delta"], "eta": result["eta"],
            "comparison_slack": result["comparison_slack"], "target_slack": result["c_eta"],
            "candidates_checked": membership.get("candidates_checked"),
            "time_exhausted": membership.get("time_exhausted"),
            "unresolved_lp_calls": membership.get("unresolved"),
            "unchecked_rows": membership.get("unverified_count"),
            "statuses": dict(Counter(membership.get("statuses", []))),
        },
        "provenance": result["provenance"],
    })
