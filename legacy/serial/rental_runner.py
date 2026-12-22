"""Run the matched IQ and AMPLe rental-catalog benchmark."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
import zipfile

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits


EPSILON = 0.05
POWER_BOUNDS = (0.5, 1.5)
TOLERANCE = 1e-12
SOURCE_ROOT = Path(__file__).resolve().parent
METRIC_COLUMNS = (
    "case_id", "dataset", "city", "n", "d", "truth", "input_mode", "seed", "acquisition",
    "method", "comparison_view", "output_type", "questions", "comparisons",
    "precision", "alpha", "alpha_status", "coverage_valid", "missed_targets",
    "true_targets", "returned", "returned_fraction", "online_seconds",
    "end_to_end_seconds", "data_setup_seconds", "status", "timing_origin", "certification_status", "error",
)
PRIMARY_METHODS = ("IQ", "AMPLe")
PAIR_VIEWS = ("equal_turns", "equal_pairs")
CASE_COLUMNS = ("case_id", "dataset", "city", "n", "d", "truth", "input_mode", "seed", "acquisition")
PAIR_FIELDS = (
    "status", "questions", "comparisons", "precision", "alpha", "alpha_status", "alpha_reason",
    "recall", "missed_targets", "true_targets", "returned", "returned_fraction",
    "online_seconds", "end_to_end_seconds", "timing_origin", "error",
)
PAIR_DELTA_FIELDS = ("precision", "alpha", "online_seconds", "end_to_end_seconds")
HEAD_TO_HEAD_COLUMNS = (
    *CASE_COLUMNS, "comparison_view", "paired_status", "alpha_comparable",
    *(f"{prefix}_{field}" for prefix in ("iq", "ample") for field in PAIR_FIELDS),
    *(f"{field}_delta_iq_minus_ample" for field in PAIR_DELTA_FIELDS),
)


def derived_seed(*parts):
    message = json.dumps(parts, separators=(",", ":"), allow_nan=False).encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], "little")


def score_digest(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256(repr((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def near_optimal(scores, epsilon=EPSILON):
    """Use the existing IQ numerical guard on a full nonnegative utility vector."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("Utilities must cover a nonempty one-dimensional catalog")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Utilities must be finite and nonnegative")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Epsilon must be finite and nonnegative")
    return (1 + epsilon) * values >= values.max() - TOLERANCE


def membership_mask(selected, n):
    candidate = np.asarray(selected)
    if candidate.dtype.kind == "b":
        if candidate.shape != (n,):
            raise ValueError("Membership mask does not cover the catalog")
        return candidate.copy()
    if candidate.ndim != 1 or (candidate.size and candidate.dtype.kind not in "iu"):
        raise ValueError("Membership must be a Boolean mask or integer indices")
    if np.any(candidate < 0) or np.any(candidate >= n):
        raise ValueError("Membership index is outside the eligible catalog")
    mask = np.zeros(n, dtype=bool)
    mask[candidate.astype(int)] = True
    return mask


def evaluate_membership(scores, selected, epsilon=EPSILON):
    """Evaluate against oracle utility without altering the submitted result set."""
    values = np.asarray(scores, dtype=float)
    target = near_optimal(values, epsilon)
    mask = membership_mask(selected, len(values))
    missed = int(np.count_nonzero(target & ~mask))
    returned = int(np.count_nonzero(mask))
    true_positive = int(np.count_nonzero(target & mask))
    spill = values.max() - (1 + epsilon) * values[mask & ~target]
    alpha = None if missed else float(max(0.0, np.max(spill, initial=0.0)))
    return {
        "precision": true_positive / max(1, returned),
        "alpha": alpha,
        "alpha_status": "missed_targets" if missed else "defined",
        "coverage_valid": missed == 0,
        "missed_targets": missed,
        "true_targets": int(target.sum()),
        "returned": returned,
        "returned_fraction": returned / len(values),
    }


def make_pair_pool(X, limit, seed):
    """Sample row pairs with different observable features, without forming N² pairs."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2 or limit < 1:
        raise ValueError("A pair pool needs two or more rows and a positive size")
    rng = np.random.default_rng(seed)
    if len(X) <= 256:
        left, right = np.triu_indices(len(X), 1)
        valid = np.any(X[left] != X[right], axis=1)
        pool = np.column_stack((left[valid], right[valid]))
        pool = pool[rng.permutation(len(pool))[:limit]]
    else:
        pairs = set()
        pool_rows = []
        attempts = 0
        max_draws = max(10_000, 60 * limit)
        while len(pool_rows) < limit and attempts < max_draws:
            count = min(max_draws - attempts, max(128, 3 * (limit - len(pool_rows))))
            drawn = np.sort(rng.integers(len(X), size=(count, 2)), axis=1)
            attempts += count
            keep = np.any(X[drawn[:, 0]] != X[drawn[:, 1]], axis=1)
            for left, right in drawn[keep].tolist():
                pair = (left, right)
                if pair not in pairs:
                    pairs.add(pair)
                    pool_rows.append(pair)
                if len(pool_rows) == limit:
                    break
        pool = np.asarray(pool_rows, dtype=np.int64).reshape(-1, 2)
    flip = rng.integers(2, size=len(pool)).astype(bool)
    pool[flip] = pool[flip, ::-1]
    return np.asarray(pool, dtype=np.int64)


class FeedbackOracle:
    """Provide the selected comparison only, using a seed shared between methods."""

    def __init__(self, scores, noise_beta, seed, pairs):
        self._scores = np.asarray(scores, dtype=float).copy()
        self._beta = float(noise_beta)
        self._seed = int(seed)
        self._legal = None if pairs is None else {
            tuple(sorted(map(int, pair))): tuple(map(int, pair)) for pair in pairs
        }
        self._used = set()
        self.log = []

    def __call__(self, i, j):
        presented = int(i), int(j)
        canonical = tuple(sorted(presented))
        if (i == j or min(canonical) < 0 or max(canonical) >= len(self._scores)
                or (self._legal is not None and self._legal.get(canonical) != presented)
                or canonical in self._used):
            raise ValueError("A method requested a pair outside the common pool or repeated a pair")
        round_index = 1 + len(self.log)
        left, right = canonical
        difference = float(self._scores[left] - self._scores[right])
        if math.isinf(self._beta):
            response = 0 if abs(difference) <= TOLERANCE else int(np.sign(difference))
        else:
            noise_seed = derived_seed(self._seed, round_index, left, right)
            draw = np.random.default_rng(noise_seed).random()
            response = 1 if draw < expit(self._beta * difference) else -1
        choice = response if presented[0] == left else -response
        self._used.add(canonical)
        self.log.append({"round": round_index, "i": presented[0], "j": presented[1], "answer": choice})
        return choice


def generate_profile(d, truth, seed):
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(d))
    powers = np.ones(d) if truth == "linear" else rng.uniform(*POWER_BOUNDS, size=d)
    return weights, powers


def plain(value):
    """Convert arrays and NumPy scalars to strict JSON values."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(plain(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, columns):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity():
    files = sorted(SOURCE_ROOT.glob("*.py"))
    files += sorted((SOURCE_ROOT / "utility_compare").glob("*.py"))
    if not (SOURCE_ROOT / "utility_compare").is_dir():
        files += sorted((SOURCE_ROOT / "upstream" / "utility_compare").glob("*.py"))
    return {str(p.relative_to(SOURCE_ROOT)): file_sha256(p) for p in files
            if p.name not in {"build_rental_artifacts.py", "review_smoke.py"}}


def local_model_identity(model_name):
    if not model_name:
        return None
    path = Path(model_name).expanduser()
    if not path.is_dir():
        raise ValueError("--iq-model must name an existing local model snapshot directory")
    return {str(item.relative_to(path)): {
                "bytes": item.stat().st_size, "sha256": file_sha256(item)
            } for item in sorted(path.rglob("*")) if item.is_file()}


def hardware_identity(use_gpu):
    cpu = platform.processor()
    linux_cpu_info = Path("/proc/cpuinfo")
    if linux_cpu_info.exists():
        for row in linux_cpu_info.read_text(errors="replace").splitlines():
            if row.startswith("model name"):
                cpu = row.partition(":")[2].strip()
                break
    gpu = None
    if use_gpu:
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True, capture_output=True, timeout=5, check=True,
            )
            gpu = completed.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            gpu = "unavailable"
    return {"cpu": cpu, "machine": platform.machine(), "system": platform.system(),
            "logical_cpus": os.cpu_count(), "gpu": gpu}


def dependency_identity():
    names = ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "igraph", "leidenalg",
             "py7zr", "threadpoolctl", "torch", "transformers", "accelerate", "bitsandbytes", "numba")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def planned_cases(args):
    cases = []
    if args.dataset in {"both", "london"}:
        sizes = (128,) if args.scope == "pilot" else (500, 1000, 5000, 10000, 15000)
        cases.extend(("london", "London", size) for size in sizes)
    if args.dataset in {"both", "uci"}:
        cities = ("Dallas",) if args.scope == "pilot" else ("Dallas", "Denver")
        sizes = (128,) if args.scope == "pilot" else (500, 1000)
        cases.extend(("uci", city, size) for city in cities for size in sizes)
    modes = ("structured", "listing_text") if args.input_mode == "both" else (args.input_mode,)
    truths = ("nonlinear", "linear") if args.truth == "both" else (args.truth,)
    protocols = ("shared_pool", "bounded_adaptive") if args.acquisition == "both" else (args.acquisition,)
    return [(dataset, city, n, mode, seed, truth, protocol) for dataset, city, n in cases
            for mode in modes for seed in args.seeds for truth in truths for protocol in protocols]


def method_configuration(args):
    from ample_baseline import AmpLeConfig
    from iq_rental import IQConfig

    settings = dict(selector="reinforce" if args.iq_selector == "rl" else "uncertainty",
                    graph=args.iq_graph == "on", backend=args.iq_backend,
                    model_name=args.iq_model, wording_mode=args.iq_wording)
    if args.profile == "pilot":
        return (IQConfig(particles=4, fit_steps=45, ensemble_steps=8, certify_seconds=3.0, **settings),
                AmpLeConfig(), {"episodes": 8, "train_d": 8})
    return IQConfig(**settings), AmpLeConfig(), {"episodes": 48, "train_d": 12}


def establish_manifest(args, iq_config, ample_config, policy_config, cases):
    manifest_path = args.output / "run_manifest.json"
    identity = plain({
        "scope": args.scope, "profile": args.profile, "cases": cases,
        "noise_beta": str(args.noise_beta), "candidate_pool_limit": args.pair_pool, "threads": args.threads,
        "acquisition": args.acquisition, "alignment_outputs": ["top1", "top10", "ensemble_union", "common_certificate"],
        "epsilon": EPSILON, "power_bounds": POWER_BOUNDS, "iq_config": asdict(iq_config),
        "ample_config": asdict(ample_config), "policy_training": policy_config,
        "sources": source_identity(), "hardware": hardware_identity(args.iq_backend == "huggingface"),
        "model_snapshot": local_model_identity(args.iq_model),
        "python": platform.python_version(), "dependencies": dependency_identity(),
    })
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Output belongs to a different configuration or environment. Use a new --output path.")
        if not args.resume:
            raise ValueError("Output already exists. Use --resume to reuse completed cases, or choose a new --output.")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use an empty directory for a new benchmark run")
        atomic_json(manifest_path, {"identity": identity,
                                    "timing_scope": "Shared data setup is observed once per input case and reported separately."})
    return identity


def make_base(case, d):
    dataset, city, n, mode, seed, truth, protocol = case
    case_id = f"{dataset}_{city.lower()}_n{n}_{mode}_{truth}_s{seed}"
    if protocol != "shared_pool":
        case_id = f"{case_id}_{protocol}"
    return {"case_id": case_id, "dataset": dataset, "city": city, "n": n, "d": d,
            "truth": truth, "input_mode": mode, "seed": seed, "acquisition": protocol}


def unavailable_row(base, method, error, *, output_type="shared_set", view="equal_turns", status="failed"):
    return {**base, "method": method, "comparison_view": view, "output_type": output_type,
            "alpha_status": "unavailable", "status": status, "timing_origin": "unavailable", "error": error}


def metric_row(base, method, view, output_type, oracle_scores, selected,
               *, questions, comparisons, online, setup, timing_origin="fresh"):
    return {**base, "method": method, "comparison_view": view, "output_type": output_type,
            "questions": questions, "comparisons": comparisons, "online_seconds": online,
            "end_to_end_seconds": None if online is None else online + setup, "data_setup_seconds": setup,
            "status": "completed", "timing_origin": timing_origin,
            **evaluate_membership(oracle_scores, selected)}


def point_views(role, result, oracle_scores, base, setup):
    scores = np.asarray(result["scores"], dtype=float)
    comparison_count = len(result["history"])
    turn_count = comparison_count + (role == "IQ")
    if scores.shape != oracle_scores.shape:
        raise ValueError("Model score vector differs from the eligible catalog")
    if comparison_count != (14 if role == "IQ" else 15):
        raise ValueError("Measured case did not finish its declared question budget")
    phase_seconds = result["diagnostics"]["online_seconds"]
    start = time.perf_counter()
    fitted_set = near_optimal(scores)
    point_time = float(phase_seconds) + time.perf_counter() - start
    rows = [metric_row(base, role, "equal_turns", "shared_set", oracle_scores, fitted_set,
                       questions=turn_count, comparisons=comparison_count, online=point_time, setup=setup)]
    memberships = {"equal_turns": np.flatnonzero(fitted_set)}
    if role == "AMPLe":
        checkpoint = result["checkpoints"][14]
        elapsed = result["diagnostics"]["checkpoint_seconds"][14]
        start = time.perf_counter()
        pair_set = near_optimal(checkpoint)
        pair_time = float(elapsed) + time.perf_counter() - start
        rows.append(metric_row(base, role, "equal_pairs", "shared_set", oracle_scores, pair_set,
                               questions=14, comparisons=14, online=pair_time, setup=setup))
        memberships["equal_pairs"] = np.flatnonzero(pair_set)
    else:
        rows.append({**rows[0], "comparison_view": "equal_pairs"})
        memberships["equal_pairs"] = memberships["equal_turns"]
        certificate = result.get("certified_set")
        if certificate is not None:
            certificate_time = result["diagnostics"]["native_certified_online_seconds"]
            certificate_row = metric_row(base, "IQ certified", "native", "certified_outer", oracle_scores, certificate,
                                         questions=turn_count, comparisons=comparison_count,
                                         online=float(certificate_time), setup=setup)
            details = result["diagnostics"]["certificate"]
            certificate_row["certification_status"] = ("time_limited_outer" if details.get("time_exhausted") else
                                                        "completed_outer")
            rows.append(certificate_row)
            memberships["native"] = np.flatnonzero(membership_mask(certificate, len(scores)))
        else:
            rows.append(unavailable_row(
                base, "IQ certified", "Certification requires the reference feature frame",
                output_type="certified_outer", view="native", status="not_applicable",
            ))
    return rows, memberships


def controls(case, oracle_scores, gold_X, setup):
    from utility_compare.joint_evaluation import certified_range_envelope

    rows = []
    memberships = {}
    if case["input_mode"] == "structured":
        envelope = certified_range_envelope(gold_X, POWER_BOUNDS, EPSILON)
        rows.append(metric_row(case, "Unlearned envelope", "control", "certified_range_outer",
                               oracle_scores, envelope["selected"], questions=0, comparisons=0,
                               online=float(envelope["seconds"]), setup=setup))
        memberships["unlearned"] = np.flatnonzero(envelope["selected"])
    start = time.perf_counter()
    all_rows = np.ones(len(oracle_scores), dtype=bool)
    elapsed = time.perf_counter() - start
    rows.append(metric_row(case, "Return all", "control", "return_all", oracle_scores,
                           all_rows, questions=0, comparisons=0, online=elapsed, setup=setup))
    memberships["return_all"] = list(range(len(oracle_scores)))
    return rows, memberships



ALIGNED_BASE = (*CASE_COLUMNS, "method", "comparison_view", "questions", "comparisons")
ALIGNED_DECISION_COLUMNS = (
    *ALIGNED_BASE, "top1_index", "point_near_optimal_hit", "point_relative_regret", "point_hit_regret_threshold",
    "distinct_targets_shown", "true_targets", "online_seconds", "ranking_seconds", "eligible_catalog_size",
)
ALIGNED_SET_COLUMNS = (
    *ALIGNED_BASE, "output_type", "status", "precision", "recall", "alpha", "alpha_status", "alpha_reason",
    "returned", "returned_fraction", "true_targets", "missed_targets", "coverage_valid", "online_seconds",
    "end_to_end_seconds", "postprocess_seconds", "certification_status", "certificate_uses_feedback", "error",
)


def aligned_views(role, result, truth, base, setup, X, names, transcript, iq_config, *, truthful):
    """Apply legacy-aligned output rules to the same already charged trajectories."""
    from rental_alignment import decision_metrics, shared_certificate

    target = near_optimal(truth)
    decisions = []
    sets = []
    memberships = {}
    proof_details = {}
    final_pair_count = len(transcript)
    phase_seconds = float(result["diagnostics"]["online_seconds"])

    def add_set(view, output_type, selected, count, online, postprocess, **extra):
        row = metric_row(base, role, view, output_type, truth, selected,
                         questions=count + (role == "IQ"), comparisons=count,
                         online=online, setup=setup)
        sets.append({**result_evidence(row), "postprocess_seconds": postprocess, **extra})
        memberships[f"{output_type}_{view}"] = np.flatnonzero(membership_mask(selected, len(truth)))

    rank_cache = {}
    for view, comparisons in (("equal_turns", final_pair_count), ("equal_pairs", 14)):
        if comparisons not in rank_cache:
            predicted = result["checkpoints"][comparisons]
            ranking = decision_metrics(predicted, truth, epsilon=EPSILON, top_k=10)
            rank_cache[comparisons] = ranking, ranking["ranking_seconds"]
        ranking, elapsed = rank_cache[comparisons]
        online = phase_seconds if comparisons == final_pair_count else float(
            result["diagnostics"]["checkpoint_seconds"][comparisons]
        )
        already_shown = {index for row in transcript[:comparisons] for index in (row["i"], row["j"])}
        decisions.append({
            **base, "method": role, "comparison_view": view, "questions": comparisons + (role == "IQ"),
            "comparisons": comparisons, "top1_index": ranking["top1_index"],
            "point_near_optimal_hit": ranking["point_near_optimal_hit"],
            "point_relative_regret": ranking["point_relative_regret"],
            "point_hit_regret_threshold": ranking["point_hit_regret_threshold"],
            "distinct_targets_shown": sum(bool(target[index]) for index in already_shown),
            "true_targets": int(np.count_nonzero(target)), "eligible_catalog_size": len(truth),
            "online_seconds": online + elapsed, "ranking_seconds": elapsed,
        })
        add_set(view, "matched_top10", ranking["top_k_indices"], comparisons, online + elapsed, elapsed)

    if role == "IQ":
        ensemble_set = result.get("empirical_set")
    else:
        ensemble_set = result.get("empirical_union_set")
    if ensemble_set is not None:
        timing = result["diagnostics"]
        if role == "IQ":
            elapsed = float(timing["empirical_ensemble_scoring_seconds"])
        else:
            elapsed = float(timing["empirical_ensemble_seconds"])
        online = float(timing["empirical_ensemble_online_seconds"])
        add_set("equal_turns", "empirical_ensemble_union", ensemble_set, final_pair_count, online, elapsed)

    if base["input_mode"] == "structured" and truthful:
        asked = [[row["i"], row["j"]] for row in transcript[:14]]
        answers = [row["answer"] for row in transcript[:14]]
        # The same continuous model class and public prior guide are used for
        # both solvers. The fitted point and ensemble never enter this proof.
        try:
            proof = shared_certificate(
                X, names, asked, answers, epsilon=EPSILON, power_bounds=POWER_BOUNDS,
                time_limit_seconds=iq_config.certify_seconds, max_lp_candidates=iq_config.certify_candidates,
                anchor_count=iq_config.certify_anchors,
            )
            proof_details = {key: value for key, value in proof.items() if key != "selected"}
            elapsed = float(proof["seconds"])
            online = phase_seconds if final_pair_count == 14 else float(result["diagnostics"]["checkpoint_seconds"][14])
            add_set("equal_pairs", "common_transcript_certificate", proof["selected"], 14,
                    online + elapsed, elapsed, certification_status=proof["status"],
                    certificate_uses_feedback=proof.get("uses_feedback"))
        except (TimeoutError, ValueError, ArithmeticError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            proof_details = {"error": reason}
            sets.append(result_evidence(unavailable_row(
                base, role, reason, output_type="common_transcript_certificate", view="equal_pairs",
                status="timeout" if isinstance(exc, TimeoutError) else "failed",
            )))
    else:
        reason = "Common proof is reported only for truthful feedback on the verified structured features"
        sets.append(result_evidence(unavailable_row(
            base, role, reason, output_type="common_transcript_certificate", view="equal_pairs",
            status="not_applicable",
        )))
    return decisions, sets, memberships, proof_details


def write_alignment_reports(output, rows):
    decisions = []
    memberships = []
    complete_primary = [row for row in rows if row["comparison_view"] == "equal_turns"
                        and row["method"] in PRIMARY_METHODS and row["status"] == "completed"]
    for row in complete_primary:
        record_path = output / "cases" / row["case_id"] / f"{row['method'].casefold()}.json"
        if record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            decisions.extend(record.get("aligned_decisions", []))
            memberships.extend(record.get("aligned_memberships", []))
    if not decisions or not memberships:
        return
    write_csv(output / "aligned_decisions.csv", decisions, ALIGNED_DECISION_COLUMNS)
    write_csv(output / "aligned_memberships.csv", memberships, ALIGNED_SET_COLUMNS)
    group = ("acquisition", "input_mode", "truth", "comparison_view", "method")
    decision_groups = {}
    for row in decisions:
        decision_groups.setdefault(tuple(row[key] for key in group), []).append(row)
    decision_summary = []
    for key, items in decision_groups.items():
        decision_summary.append({
            **dict(zip(group, key)), "cases": len(items),
            "near_optimal_top1_hits": sum(item["point_near_optimal_hit"] for item in items),
            "mean_relative_regret": float(np.mean([item["point_relative_regret"] for item in items])),
            "mean_distinct_targets_shown": float(np.mean([item["distinct_targets_shown"] for item in items])),
            "mean_online_seconds": float(np.mean([item["online_seconds"] for item in items])),
        })
    decision_fields = (*group, "cases", "near_optimal_top1_hits", "mean_relative_regret",
                       "mean_distinct_targets_shown", "mean_online_seconds")
    write_csv(output / "aligned_decision_summary.csv", decision_summary, decision_fields)

    set_groups = {}
    set_group = (*group, "output_type")
    for row in memberships:
        set_groups.setdefault(tuple(row[key] for key in set_group), []).append(row)
    set_summary = []
    for key, items in set_groups.items():
        scored = [item for item in items if item["status"] == "completed"]
        alpha = [item["alpha"] for item in scored if item["alpha"] is not None]
        set_summary.append({
            **dict(zip(set_group, key)), "cases": len(items), "completed": len(scored), "alpha_defined": len(alpha),
            "mean_precision": float(np.mean([item["precision"] for item in scored])) if scored else None,
            "mean_recall": float(np.mean([item["recall"] for item in scored])) if scored else None,
            "mean_returned_fraction": float(np.mean([item["returned_fraction"] for item in scored])) if scored else None,
            "mean_alpha_where_defined": float(np.mean(alpha)) if alpha else None,
            "mean_online_seconds": float(np.mean([item["online_seconds"] for item in scored])) if scored else None,
        })
    set_fields = (*set_group, "cases", "completed", "alpha_defined", "mean_precision", "mean_recall",
                  "mean_returned_fraction", "mean_alpha_where_defined", "mean_online_seconds")
    write_csv(output / "aligned_membership_summary.csv", set_summary, set_fields)



def load_case(case, cache_dir):
    from rental_data import load_catalog

    dataset, city, n, mode, seed, _, _ = case
    started = time.perf_counter()
    catalog = load_catalog(dataset, n, derived_seed("catalog", dataset, city, seed), cache_dir,
                           city=None if dataset == "london" else city, input_mode=mode)
    setup = time.perf_counter() - started
    x = np.asarray(catalog.X, dtype=float)
    gold = np.asarray(catalog.gold_X, dtype=float)
    if (x.shape != gold.shape or x.shape[0] != n or x.ndim != 2
            or not np.isfinite(gold).all() or not np.isfinite(x).all()
            or np.any(x < 0) or np.any(x > 1) or np.any(gold < 0) or np.any(gold > 1)):
        raise ValueError("Rental matrices do not match the declared normalized catalog")
    if len(set(catalog.ids)) != n or len(catalog.names) != x.shape[1]:
        raise ValueError("Catalog identifiers or feature names do not match the matrix")
    if mode == "structured" and not np.array_equal(x, gold):
        raise ValueError("Structured mode requires identical observed and gold features")
    return catalog, x, gold, setup


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.cases = planned_cases(args)
        self.iq_config, self.ample_config, self.policy_config = method_configuration(args)
        self.last_catalog_key = None
        self.last_catalog = None
        self.checkpoint = None
        self.policy_setup = None
        self.model_setup = None

    def catalog(self, case):
        key = case[:5]
        if self.last_catalog_key != key:
            self.last_catalog = load_case(case, self.args.cache_dir)
            self.last_catalog_key = key
        return self.last_catalog

    def prepare_iq(self):
        from iq_rental import ensure_policy, prepare_model

        if self.checkpoint is None:
            start = time.perf_counter()
            self.checkpoint = ensure_policy(self.args.cache_dir / "policy", **self.policy_config, epsilon=EPSILON)
            self.policy_setup = {"seconds": time.perf_counter() - start, "sha256": file_sha256(self.checkpoint)}
        if self.iq_config.backend == "huggingface" and self.model_setup is None:
            start = time.perf_counter()
            details = prepare_model(self.iq_config.model_name)
            self.model_setup = {"seconds": time.perf_counter() - start, "details": details}

    def measure(self, role, base, catalog, X, pairs, oracle_scores, setup):
        from ample_baseline import run_ample
        from iq_rental import run_iq

        case_seed = derived_seed("learner", base["dataset"], base["city"], base["seed"])
        noise_seed = derived_seed("oracle", base["dataset"], base["city"], base["seed"])
        oracle = FeedbackOracle(oracle_scores, self.args.noise_beta, noise_seed, pairs)
        if role == "IQ":
            from dataclasses import replace

            self.prepare_iq()
            config = replace(self.iq_config, compute_certificate=base["input_mode"] == "structured")
            result = run_iq(
                X, catalog.names, pairs, oracle, checkpoint=self.checkpoint, seed=case_seed,
                questions=15, power_bounds=POWER_BOUNDS, epsilon=EPSILON, config=config,
                acquisition=base["acquisition"],
                feedback_mode="truthful" if math.isinf(self.args.noise_beta) else "untrusted",
            )
            if self.model_setup:
                setup += self.model_setup["seconds"]
        else:
            result = run_ample(X, pairs, oracle, seed=case_seed, questions=15, config=self.ample_config,
                               acquisition=base["acquisition"], epsilon=EPSILON,
                               ensemble_size=self.iq_config.particles)
        if len(oracle.log) != len(result["history"]):
            raise ValueError("Model transcript differs from the charged comparison log")
        rows, memberships = point_views(role, result, oracle_scores, base, setup)
        ranking, aligned_sets, aligned_ids, common_proof = aligned_views(
            role, result, oracle_scores, base, setup, X, catalog.names, oracle.log,
            self.iq_config, truthful=math.isinf(self.args.noise_beta),
        )
        return {
            "rows": rows, "memberships": {**memberships, **aligned_ids}, "history": result["history"],
            "aligned_decisions": ranking, "aligned_memberships": aligned_sets,
            "common_proof": common_proof,
            "oracle_responses": oracle.log, "diagnostics": result["diagnostics"],
            "estimated_weights": result["weights"],
            "estimated_powers": result["powers"] if role == "IQ" else [1.0] * base["d"],
            "prediction_scores_sha256": score_digest(result["scores"]),
        }

    def run_case(self, case):
        catalog, X, gold_X, setup = self.catalog(case)
        base = make_base(case, X.shape[1])
        dataset, city, n, _, seed, truth, protocol = case
        case_dir = self.args.output / "cases" / base["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        pairs = None
        if protocol == "shared_pool":
            pairs = make_pair_pool(X, self.args.pair_pool, derived_seed("pairs", dataset, city, n, seed))
            if len(pairs) < 15:
                raise ValueError(f"Only {len(pairs)} distinct informative pairs are available")
        weights, powers = generate_profile(base["d"], truth, derived_seed("truth", dataset, city, seed))
        oracle_scores = np.power(gold_X, powers) @ weights
        identity = {
            "ids": list(catalog.ids), "names": list(catalog.names), "observed_sha256": score_digest(X),
            "gold_sha256": score_digest(gold_X), "pairs_sha256": None if pairs is None else score_digest(pairs),
            "acquisition": protocol,
            "truth_sha256": score_digest(oracle_scores),
        }
        manifest_path = case_dir / "data_manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved["identity"] != identity:
                raise ValueError("Case data changed during resume")
            setup = saved["data_setup_seconds"]
        else:
            atomic_json(manifest_path, {
                "identity": identity, "pairs": pairs, "data_setup_seconds": setup,
                "metadata": catalog.metadata, "data_setup_scope": "Measured shared catalog preparation",
            })
        oracle_path = case_dir / "oracle.npz"
        if not oracle_path.is_file():
            tmp = case_dir / f".oracle.{os.getpid()}.npz"
            np.savez(tmp, scores=oracle_scores, weights=weights, powers=powers)
            tmp.replace(oracle_path)
        evidence_path = case_dir / "text_evidence.json"
        if base["input_mode"] == "listing_text" and not evidence_path.exists():
            atomic_json(evidence_path, {"spans_by_listing": {
                listing_id: entries for listing_id, entries in zip(catalog.ids, catalog.text_evidence) if entries
            }, "unknown_counts_by_feature": dict(zip(catalog.names, (~catalog.known_mask).sum(axis=0)))})
        if (case_dir / "controls.json").exists():
            saved_controls = json.loads((case_dir / "controls.json").read_text(encoding="utf-8"))
            control_rows = [{**row, "timing_origin": "cached"} for row in saved_controls["rows"]]
        else:
            control_rows, control_memberships = controls(base, oracle_scores, gold_X, setup)
            atomic_json(case_dir / "controls.json", {"rows": control_rows, "memberships": control_memberships})
        rows = list(control_rows)
        failures = []
        for role in PRIMARY_METHODS:
            record_path = case_dir / f"{role.casefold()}.json"
            try:
                if record_path.is_file():
                    saved = json.loads(record_path.read_text(encoding="utf-8"))
                    rows.extend({**row, "timing_origin": "cached"} for row in saved["rows"])
                else:
                    record = self.measure(role, base, catalog, X, pairs, oracle_scores, setup)
                    atomic_json(record_path, record)
                    rows.extend(record["rows"])
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                status = "timeout" if isinstance(exc, TimeoutError) else "failed"
                failure = f"{type(exc).__name__}: {exc}"
                failures.append({"method": role, "error": failure, "traceback": traceback.format_exc()})
                print(f"  {role}: {failure}", flush=True)
                for view in ("equal_turns", "equal_pairs"):
                    rows.append(unavailable_row(base, role, failure, view=view, status=status))
                if role == "IQ":
                    rows.append(unavailable_row(base, "IQ certified", failure, output_type="certified_outer",
                                                view="native", status=status))
        if failures:
            atomic_json(case_dir / "errors.json", failures)
        elif (case_dir / "errors.json").exists():
            (case_dir / "errors.json").unlink()
        return rows

    def run(self):
        rows = []
        for case in self.cases:
            print("Running", make_base(case, 0)["case_id"], flush=True)
            try:
                rows.extend(self.run_case(case))
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                base = make_base(case, None)
                failure = f"{type(exc).__name__}: {exc}"
                atomic_json(self.args.output / "cases" / base["case_id"] / "data_error.json",
                            {"error": failure, "traceback": traceback.format_exc()})
                rows.extend(unavailable_row(base, role, failure, view=view)
                            for role in PRIMARY_METHODS for view in ("equal_turns", "equal_pairs"))
                print(" ", failure, flush=True)
            write_csv(self.args.output / "metrics.csv", rows, METRIC_COLUMNS)
        setup_path = self.args.output / "setup.json"
        previous = json.loads(setup_path.read_text(encoding="utf-8")) if setup_path.is_file() else {}
        atomic_json(setup_path, {
            "policy": self.policy_setup or previous.get("policy"),
            "model": self.model_setup or previous.get("model"),
            "notes": ["Policy training or verification is reported separately.",
                      "End-to-end seconds add the observed shared data setup and model setup where applicable.",
                      "The timing origin identifies rows reused from a prior invocation."],
        })
        return rows


def summarize(rows):
    groups = {}
    group_keys = ("dataset", "city", "n", "input_mode", "truth", "acquisition", "method", "comparison_view")
    for row in rows:
        key = tuple(row[key] for key in group_keys)
        groups.setdefault(key, []).append(row)
    results = []
    for key, group in groups.items():
        complete = [row for row in group if row["status"] == "completed"]
        alpha = [row["alpha"] for row in complete if row["alpha"] is not None]
        def mean(field):
            values = [row[field] for row in complete if row[field] is not None]
            return float(np.mean(values)) if values else None
        results.append({**dict(zip(group_keys, key)), "scheduled_cases": len(group),
                        "completed_cases": len(complete), "alpha_defined_cases": len(alpha),
                        "precision_mean": mean("precision"),
                        "valid_alpha_mean": float(np.mean(alpha)) if alpha else None,
                        "online_seconds_mean": mean("online_seconds"),
                        "end_to_end_seconds_mean": mean("end_to_end_seconds")})
    return group_keys + ("scheduled_cases", "completed_cases", "alpha_defined_cases", "precision_mean",
                         "valid_alpha_mean", "online_seconds_mean", "end_to_end_seconds_mean"), results


def result_evidence(row):
    """Report why alpha is absent alongside the measured target recall."""
    status = row.get("status", "not_recorded")
    missed, total = row.get("missed_targets"), row.get("true_targets")
    recall = (total - missed) / total if missed is not None and total else None
    if row.get("alpha_status") == "defined":
        reason = "All true targets returned"
    elif row.get("alpha_status") == "missed_targets":
        reason = f"Missed {missed} of {total} true targets"
    elif status == "not_applicable":
        reason = row.get("error") or "Not applicable for this result type"
    else:
        reason = {
            "failed": "Run failed before scoring",
            "timeout": "Run reached its time limit before scoring",
            "not_recorded": "Result row not recorded",
        }.get(status, "Alpha unavailable")
    return {**row, "status": status, "recall": recall, "alpha_reason": reason}


def pair_results(rows):
    groups = {}
    for row in rows:
        if row["method"] not in PRIMARY_METHODS or row["comparison_view"] not in PAIR_VIEWS:
            continue
        key = (row["case_id"], row["comparison_view"])
        methods = groups.setdefault(key, {})
        if row["method"] in methods:
            raise ValueError(f"Duplicate {row['method']} result for {key}")
        methods[row["method"]] = result_evidence(row)

    paired = []
    for (_, view), methods in groups.items():
        first = next(iter(methods.values()))
        iq, ample = (methods.get(method, result_evidence({})) for method in PRIMARY_METHODS)
        both_completed = iq["status"] == ample["status"] == "completed"
        alpha_comparable = both_completed and iq.get("alpha") is not None and ample.get("alpha") is not None
        fields = {column: first[column] for column in CASE_COLUMNS}
        fields.update(comparison_view=view, paired_status="completed" if both_completed else "incomplete",
                      alpha_comparable=alpha_comparable)
        for prefix, row in (("iq", iq), ("ample", ample)):
            fields.update({f"{prefix}_{field}": row.get(field) for field in PAIR_FIELDS})
        for field in PAIR_DELTA_FIELDS:
            left, right = iq.get(field), ample.get(field)
            fields[f"{field}_delta_iq_minus_ample"] = (
                left - right if both_completed and left is not None and right is not None else None
            )
        paired.append(fields)
    return paired


def summarize_coverage(paired):
    group_keys = ("dataset", "city", "n", "truth", "input_mode", "acquisition", "comparison_view")
    columns = (*group_keys, "paired_cases", "both_completed", "both_alpha_defined",
               *(f"{prefix}_{field}" for prefix in ("iq", "ample")
                 for field in ("completed", "alpha_defined", "missed_coverage", "unmeasured",
                               "mean_recall", "mean_returned_fraction")))
    groups = {}
    for row in paired:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    summary = []
    for key, group in groups.items():
        row = dict(zip(group_keys, key))
        row.update(paired_cases=len(group), both_completed=sum(item["paired_status"] == "completed" for item in group),
                   both_alpha_defined=sum(item["alpha_comparable"] for item in group))
        for prefix in ("iq", "ample"):
            complete = [item for item in group if item[f"{prefix}_status"] == "completed"]
            row[f"{prefix}_completed"] = len(complete)
            row[f"{prefix}_alpha_defined"] = sum(item[f"{prefix}_alpha_status"] == "defined" for item in complete)
            row[f"{prefix}_missed_coverage"] = sum(item[f"{prefix}_alpha_status"] == "missed_targets" for item in complete)
            row[f"{prefix}_unmeasured"] = len(group) - len(complete)
            for metric in ("recall", "returned_fraction"):
                values = [item[f"{prefix}_{metric}"] for item in complete if item[f"{prefix}_{metric}"] is not None]
                row[f"{prefix}_mean_{metric}"] = float(np.mean(values)) if values else None
        summary.append(row)
    return columns, summary


def write_reports(output, rows):
    columns, summary = summarize(rows)
    write_csv(output / "summary.csv", summary, columns)
    paired = pair_results(rows)
    write_csv(output / "head_to_head.csv", paired, HEAD_TO_HEAD_COLUMNS)
    certified_and_controls = [result_evidence(row) for row in rows if row["method"] not in PRIMARY_METHODS]
    write_csv(output / "certified_and_controls.csv", certified_and_controls, (*METRIC_COLUMNS, "recall", "alpha_reason"))
    coverage_columns, coverage = summarize_coverage(paired)
    write_csv(output / "coverage_summary.csv", coverage, coverage_columns)
    write_fit_reports(output, rows)
    write_alignment_reports(output, rows)
    return summary, coverage


def write_fit_reports(output, rows):
    """Export fitted estimates and diagnostics when full case records are present."""
    cases = output / "cases"
    if not cases.is_dir():
        return
    diagnostics = []
    parameters = []
    for row in rows:
        if row["comparison_view"] != "equal_turns" or row["method"] not in PRIMARY_METHODS or row["status"] != "completed":
            continue
        case_dir = cases / row["case_id"]
        record_path = case_dir / f"{row['method'].casefold()}.json"
        manifest_path = case_dir / "data_manifest.json"
        if not record_path.is_file() or not manifest_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fields = {key: row[key] for key in (*CASE_COLUMNS, "method", "questions", "comparisons", "timing_origin")}
        config = record.get("diagnostics", {})
        fit = config.get("fit", {}) or {}
        timings = config.get("stage_times", config.get("timing", {}))
        graph = config.get("graph", {}) or {}
        answers = record.get("oracle_responses", [])
        optimized = row["method"] == "IQ"
        diagnostics.append({
            **fields, "recorded_pairs": len(answers), "range_questions": row["questions"] - row["comparisons"],
            "tied_answers": sum(answer.get("answer") == 0 for answer in answers),
            "question_selector": config.get("configuration", {}).get("selector") if optimized else "volume",
            "graph_backend": graph.get("community_backend"),
            "wording_backend": config.get("configuration", {}).get("backend"),
            "wording_fallbacks": config.get("wording_fallbacks"),
            "fit_status": fit.get("fit_status"), "point_optimizer_converged": fit.get("point_optimizer_converged"),
            "ensemble_nonconverged": fit.get("ensemble_nonconverged"),
            "training_episodes": (config.get("policy") or {}).get("training_config", {}).get("episodes"),
            "stopping_reason": config.get("stopping_reason"),
            "fitting_seconds": timings.get("fitting_seconds", timings.get("fit_seconds")),
            "acquisition_seconds": timings.get("acquisition_seconds"),
            "certification_seconds": config.get("certification_seconds"),
        })
        estimates = zip(manifest["identity"]["names"], record["estimated_weights"], record["estimated_powers"], strict=True)
        parameters.extend({**fields, "feature": feature, "estimated_weight": weight, "estimated_power": power,
                           "power_source": "fitted" if optimized else "fixed"}
                          for feature, weight, power in estimates)
    if diagnostics:
        write_csv(output / "run_diagnostics.csv", diagnostics, tuple(diagnostics[0]))
        write_csv(output / "fitted_parameters.csv", parameters, tuple(parameters[0]))


def read_measured_metrics(path):
    """Read a previous metrics export using its typed reporting schema."""
    integers = {"n", "d", "seed", "questions", "comparisons", "missed_targets", "true_targets", "returned"}
    numbers = {"precision", "alpha", "returned_fraction", "online_seconds", "end_to_end_seconds", "data_setup_seconds"}
    statuses = {"completed", "failed", "timeout", "not_applicable"}
    required = set(METRIC_COLUMNS) - {"certification_status", "acquisition"}
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if not required.issubset(columns) or len(set(columns)) != len(columns):
            missing = sorted(required - set(columns))
            detail = f"missing {', '.join(missing)}" if missing else "duplicate column names"
            raise ValueError(f"Invalid metrics.csv header ({detail})")
        for line, raw in enumerate(reader, start=2):
            if None in raw or any(raw[column] is None for column in columns):
                raise ValueError(f"Invalid metrics.csv field count on line {line}")
            row = {column: raw.get(column) or None for column in METRIC_COLUMNS}
            row["acquisition"] = row["acquisition"] or "shared_pool"
            try:
                for column in integers:
                    if row[column] is not None:
                        row[column] = int(row[column])
                        if row[column] < 0:
                            raise ValueError(f"{column} cannot be negative")
                for column in numbers:
                    if row[column] is not None:
                        row[column] = float(row[column])
                        if row[column] < 0 or not math.isfinite(row[column]):
                            raise ValueError(f"{column} must be finite and nonnegative")
                flag = row["coverage_valid"]
                if flag is not None and flag not in {"True", "False"}:
                    raise ValueError("coverage_valid is not a Boolean")
                row["coverage_valid"] = None if flag is None else flag == "True"
                if any(row[column] is None for column in (*CASE_COLUMNS, "method", "comparison_view") if column != "d"):
                    raise ValueError("a case identifier or grouping field is absent")
                status = row["status"]
                if status not in statuses:
                    raise ValueError(f"unrecognized run status {status!r}")
                if status == "completed":
                    count_fields = ("true_targets", "missed_targets", "returned", "questions", "comparisons")
                    metric_fields = ("precision", "returned_fraction", "online_seconds", "end_to_end_seconds")
                    if any(row[column] is None for column in (*count_fields, *metric_fields)):
                        raise ValueError("a completed result is missing an audited count or metric")
                    covered = row["missed_targets"] == 0
                    expected_alpha_status = "defined" if covered else "missed_targets"
                    if (row["coverage_valid"] is not covered or (row["alpha"] is not None) != covered
                            or row["alpha_status"] != expected_alpha_status
                            or not 0 < row["true_targets"] <= row["n"]
                            or not row["missed_targets"] <= row["true_targets"]
                            or not row["returned"] <= row["n"]
                            or row["precision"] > 1 or not math.isclose(row["returned_fraction"], row["returned"] / row["n"])):
                        raise ValueError("completed counts and alpha coverage disagree")
                elif row["alpha"] is not None or row["alpha_status"] != "unavailable":
                    raise ValueError("an unscored run cannot have valid alpha")
            except ValueError as exc:
                raise ValueError(f"Invalid metrics.csv values on line {line} ({exc})") from exc
            rows.append(row)
    if not rows:
        raise ValueError("metrics.csv has no results to report")
    return rows


def render_plots(output, summary, all_rows, coverage_summary=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matched = [row for row in summary if row["comparison_view"] == "equal_turns" and row["method"] in PRIMARY_METHODS]
    panels = sorted({(row["city"], row["input_mode"], row["truth"], row["acquisition"]) for row in matched})
    if not panels:
        return
    colors = {"IQ": "#3266a8", "AMPLe": "#a54c2e"}
    definitions = (
        ("precision_alpha.png", "Membership quality", matched,
         ("precision_mean", "valid_alpha_mean"), ("Precision", "Alpha on covered cases")),
        ("runtime.png", "Runtime", matched,
         ("online_seconds_mean", "end_to_end_seconds_mean"), ("Online seconds", "End-to-end seconds")),
    )
    if coverage_summary is not None:
        coverage = []
        for row in coverage_summary:
            if row["comparison_view"] != "equal_turns":
                continue
            for prefix, method in (("iq", "IQ"), ("ample", "AMPLe")):
                complete = row[f"{prefix}_completed"]
                covered = row[f"{prefix}_alpha_defined"]
                coverage.append({**row, "method": method, "complete_coverage_ratio": covered / complete if complete else None,
                                 "returned_fraction": row[f"{prefix}_mean_returned_fraction"],
                                 "completed_cases": complete, "alpha_defined_cases": covered})
        definitions += (("coverage.png", "Coverage and result size", coverage,
                         ("complete_coverage_ratio", "returned_fraction"),
                         ("Fraction of completed cases with full target coverage", "Mean fraction of catalog returned")),)

    origins = {row["timing_origin"] for row in all_rows if row["method"] in PRIMARY_METHODS
               and row["status"] == "completed"}
    status = {frozenset({"cached"}): "cached measurements", frozenset({"fresh"}): "fresh measurements",
              frozenset(): "no completed runs"}.get(frozenset(origins), "mixed cached and fresh measurements")
    for filename, title, plot_rows, fields, labels in definitions:
        figure, axes = plt.subplots(len(panels), 2, squeeze=False, figsize=(11, 3.15 * len(panels) + 0.8))
        figure.subplots_adjust(left=.095, right=.98, top=1 - .7 / figure.get_figheight(),
                               bottom=.11 / len(panels), hspace=.75, wspace=.32)
        for panel, chart_row in zip(panels, axes):
            panel_rows = [row for row in plot_rows if (row["city"], row["input_mode"], row["truth"], row["acquisition"]) == panel]
            sizes = sorted({row["n"] for row in panel_rows})
            for field, label, axis in zip(fields, labels, chart_row):
                for method in PRIMARY_METHODS:
                    series = sorted((row for row in panel_rows if row["method"] == method), key=lambda row: row["n"])
                    if not series:
                        continue
                    values = [np.nan if row[field] is None else row[field] for row in series]
                    line = {"marker": "o", "markerfacecolor": "none", "linestyle": "-"} if method == "IQ" else {
                        "marker": "x", "linestyle": "--"
                    }
                    axis.plot([row["n"] for row in series], values, label=method, color=colors[method], **line)
                    if field in {"valid_alpha_mean", "complete_coverage_ratio"}:
                        for row in series:
                            valid, completed = row["alpha_defined_cases"], row["completed_cases"]
                            if row[field] is None or valid < completed:
                                wording = f"{method} {valid}/{completed} covered" if completed else f"{method} unmeasured"
                                offset = 4 if method == "IQ" else 15
                                axis.annotate(wording, (row["n"], .03), xycoords=("data", "axes fraction"),
                                              ha="center", textcoords="offset points", xytext=(0, offset),
                                              fontsize=7, color=colors[method])
                axis.set_title(" · ".join(panel), fontsize=9)
                axis.set_xlabel("Eligible listings")
                axis.set_ylabel(label)
                axis.grid(alpha=.2)
                if sizes:
                    pad = max(1, (sizes[-1] - sizes[0]) * .09) if len(sizes) > 1 else max(1, .08 * sizes[0])
                    axis.set_xlim(sizes[0] - pad, sizes[-1] + pad)
                    axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
                handles, _ = axis.get_legend_handles_labels()
                if handles:
                    axis.legend(loc="best", fontsize=8)
                if field in {"precision_mean", "complete_coverage_ratio", "returned_fraction"}:
                    axis.set_ylim(-0.03, 1.03)
        figure.suptitle(f"{title} · equal turns · {status}")
        figure.savefig(output / filename, dpi=150)
        plt.close(figure)


def export_results(output):
    archive = output / "results.zip"
    temporary = output / f".results.{os.getpid()}.zip"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path not in {archive, temporary} and not path.name.startswith("."):
                handle.write(path, str(path.relative_to(output)))
    temporary.replace(archive)


def self_test():
    from ample_baseline import ample_self_test
    from iq_rental import patch_joint_experiment

    scores = np.array([1.0, .99, .8])
    assert near_optimal(scores).tolist() == [True, True, False]
    assert np.isclose(evaluate_membership(scores, [0, 1, 2])["alpha"], .16)
    assert evaluate_membership(scores, [0, 1])["alpha"] == 0
    assert evaluate_membership(scores, [0])["alpha"] is None
    assert evaluate_membership([0., 0.], [0, 1])["coverage_valid"]
    X = np.array([[.1, .2], [.1, .2], [.9, .4], [.5, .3]])
    pairs = make_pair_pool(X, 15, 37)
    assert len(pairs) == len({tuple(sorted(row)) for row in pairs.tolist()}) == 5
    assert np.array_equal(pairs, make_pair_pool(X, 15, 37))
    forward = FeedbackOracle(scores, 10, 27, [[0, 2]])
    reverse = FeedbackOracle(scores, 10, 27, [[2, 0]])
    assert forward(0, 2) == -reverse(2, 0)
    assert np.any(generate_profile(6, "nonlinear", 5)[1] != 1)
    assert np.all(generate_profile(6, "linear", 5)[1] == 1)
    upstream = SOURCE_ROOT / "utility_compare" / "joint_experiment.py"
    if not upstream.exists():
        upstream = SOURCE_ROOT / "upstream" / "utility_compare" / "joint_experiment.py"
    upstream_source = upstream.read_text(encoding="utf-8")
    if "shared_pair_pool=None" not in upstream_source:
        upstream_source = patch_joint_experiment(upstream_source)
    assert "shared_pair_pool=None" in upstream_source
    compile(upstream_source, str(upstream), "exec")
    print(json.dumps({"benchmark_fixtures": "passed", "ample_fixtures": ample_self_test()}, indent=2))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("pilot", "grid"), default="pilot")
    p.add_argument("--profile", choices=("pilot", "reference"), default="pilot",
                   help="Pilot reduces IQ fit and offline training; AMPLe uses reference settings in both modes.")
    p.add_argument("--dataset", choices=("both", "london", "uci"), default="both")
    p.add_argument("--input-mode", choices=("structured", "listing_text", "both"), default="structured")
    p.add_argument("--truth", choices=("both", "nonlinear", "linear"), default="both")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--noise-beta", type=float, default=float("inf"))
    p.add_argument("--pair-pool", type=int, default=1000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--iq-selector", choices=("rl", "uncertainty"), default="rl")
    p.add_argument("--acquisition", choices=("shared_pool", "bounded_adaptive", "both"), default="both",
                   help="Compare the fixed menu or the matched 32-pair adaptive shortlist.")
    p.add_argument("--iq-graph", choices=("on", "off"), default="on")
    p.add_argument("--iq-backend", choices=("template", "huggingface"), default="template")
    p.add_argument("--iq-model", help="Path to a local Hugging Face model snapshot")
    p.add_argument("--iq-wording", choices=("grounded", "model"), default="grounded")
    p.add_argument("--cache-dir", type=Path, default=Path("rental_benchmark_cache"))
    p.add_argument("--output", type=Path, default=Path("rental_benchmark_results"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true",
                   help="Regenerate reports and plots from --output/metrics.csv without running learners.")
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.threads < 1 or args.pair_pool < 15 or any(seed < 0 for seed in args.seeds):
        argument_parser.error("Use at least one thread, at least 15 pairs, and nonnegative seeds")
    if len(set(args.seeds)) != len(args.seeds):
        argument_parser.error("Seeds must be distinct")
    if math.isnan(args.noise_beta) or args.noise_beta <= 0:
        argument_parser.error("Noise beta must be positive or inf")
    if (args.iq_backend == "huggingface") != bool(args.iq_model):
        argument_parser.error("Use --iq-backend huggingface together with --iq-model")
    if args.iq_wording == "model" and args.iq_backend != "huggingface":
        argument_parser.error("Model wording requires the Hugging Face backend")
    if args.report_only:
        if args.self_test or args.resume:
            argument_parser.error("--report-only runs separately from --self-test or --resume")
        try:
            rows = read_measured_metrics(args.output / "metrics.csv")
            summary, coverage = write_reports(args.output, rows)
            render_plots(args.output, summary, rows, coverage)
        except (OSError, ValueError) as exc:
            argument_parser.error(str(exc))
        print(f"Reports refreshed from {len(rows)} saved metric rows in {args.output}", flush=True)
        return 0
    if (SOURCE_ROOT / "upstream" / "utility_compare").is_dir():
        import sys
        sys.path.insert(0, str(SOURCE_ROOT / "upstream"))
    with threadpool_limits(limits=args.threads):
        if args.self_test:
            self_test()
            return 0
        args.output = args.output.resolve()
        args.cache_dir = args.cache_dir.resolve()
        if args.iq_model:
            args.iq_model = str(Path(args.iq_model).expanduser().resolve())
        if args.cache_dir == args.output or args.cache_dir.is_relative_to(args.output):
            argument_parser.error("--cache-dir must be outside --output")
        try:
            benchmark = Benchmark(args)
            establish_manifest(args, benchmark.iq_config, benchmark.ample_config,
                               benchmark.policy_config, benchmark.cases)
            rows = benchmark.run()
            summary, coverage = write_reports(args.output, rows)
            render_plots(args.output, summary, rows, coverage)
            export_results(args.output)
        except (OSError, ValueError) as exc:
            argument_parser.error(str(exc))
        failures = [row for row in rows if row["method"] in PRIMARY_METHODS
                    and row["comparison_view"] == "equal_turns" and row["status"] != "completed"]
        print(f"Results saved to {args.output}. Incomplete headline runs: {len(failures)}", flush=True)
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
