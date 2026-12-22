"""Linear-only evaluator, paired experiment and paper-domain checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib import metadata, util
import json
import subprocess
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from utility_compare.joint_data import draw_joint_matrix, make_joint_truth, score_values
from utility_compare.joint_experiment import array_sha256, case_seeds, save_json, source_digest
from utility_compare.measurement_identity import (
    collect_hardware_identity,
    dependency_identity,
    identity_digest,
)

AUTHOR_REVISION = "f0d85126d8e664a273ffb1b647891688cad7fe99"
EPSILON_IOD = 0.05
EPSILON_REGRET = EPSILON_IOD / (1 + EPSILON_IOD)
POWER_RANGE = (0.5, 1.5)
QUESTION_CAP = 15
PROTOCOL = "15 total turns, no volunteered preference paragraph"
RANGE_PROTOCOL = "1 elicited range + up to 14 pairwise comparisons"
MEMBERSHIP_SCOPE = "full shared catalog"
TIE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Case:
    case_id: str
    n: int
    d: int
    truth_family: str
    seed: int
    distribution: str = "mixed"


@dataclass(frozen=True)
class Config:
    profile: str
    cases: tuple[Case, ...]
    iod_budgets: tuple[int, ...] = (0, 5, 15, 30)
    policy_episodes: int = 48
    policy_d: int = 12
    particles: int = 8
    fit_steps: int = 80
    ensemble_steps: int = 12
    ensemble_workers: int = 1
    certify_seconds: float = 15.0
    certify_candidates: int = 64
    iod_timeout: float = 120.0
    iod_membership_seconds: float = 15.0
    iod_membership_candidates: int = 32
    iod_pair_pool: int = 8
    iod_grid_size: int = 5
    iod_memory_gib: float = 8.0
    aa_episodes: int = 256
    aa_training_seconds: float = 180.0
    aa_online_seconds: float = 60.0
    aa_train_turn_cap: int = 60
    aa_max_dimension: int = 24
    ea_max_dimension: int = 8
    ea_large_catalog_dimension: int = 4
    isrl_max_candidates: int = 192
    shortlist_k: int = 10
    backend: str = "template"
    model_name: str | None = None
    model_provenance: dict = field(default_factory=dict)


def _config_payload(config: Config) -> dict:
    payload = asdict(config)
    payload.pop("model_name")
    return payload


def run_identity(config: Config) -> dict:
    sources = {}
    for module in ("linear_runner_core", "linear_companion", "v4_adapters", "isrl_adapter", "isrl_feature_adapter"):
        spec = util.find_spec(module)
        if spec is None or spec.origin is None:
            raise ImportError(f"Missing linear comparison source for {module}")
        sources[f"{module}.py"] = sha256(Path(spec.origin).read_bytes()).hexdigest()
    deps = dependency_identity(config.backend)
    for package in ("torch", "swiglpk", "cvxpy", "qpsolvers", "osqp"):
        try:
            deps["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            deps["packages"][package] = None
    return {
        "schema": "iod-isrl-linear-companion-v1",
        "author_revision": AUTHOR_REVISION,
        "configuration": _config_payload(config),
        "hardware": collect_hardware_identity(),
        "dependencies": deps,
        "v4_source_sha256": source_digest(),
        "extension_sources": sources,
        "thread_limits": {"numeric": 1, "isrl_torch_cpu": 1, "v4_ensemble_workers": config.ensemble_workers},
        "protocol": PROTOCOL,
        "epsilon_iod": EPSILON_IOD,
        "epsilon_regret": EPSILON_REGRET,
        "power_range_response": POWER_RANGE,
        "hidden_power_rule": "each true exponent equals one; only the public interval is elicited",
    }


class Oracle:
    """Only the evaluator can retrieve scores from the shared preference fixture."""

    def __init__(self, scores):
        self._scores = np.array(scores, dtype=float, copy=True)
        self._scores.flags.writeable = False

    def winner(self, left, right):
        if left == right or not (0 <= left < len(self._scores) and 0 <= right < len(self._scores)):
            raise ValueError("Pair outside shared catalog")
        margin = self._scores[left] - self._scores[right]
        if abs(margin) <= TIE_TOLERANCE:
            return int(min(left, right))
        return int(left if margin > 0 else right)

    def signed(self, left, right):
        return 1 if self.winner(left, right) == left else -1


def score_recommendation(scores, item_id, threshold=EPSILON_REGRET):
    if item_id is None:
        return {"recommendation_id": None, "regret": None, "hit": False}
    item_id = int(item_id)
    if not 0 <= item_id < len(scores):
        raise ValueError("Recommendation outside shared catalog")
    best = float(np.max(scores))
    if best < 0:
        raise ValueError("Relative regret requires nonnegative utility")
    loss = max(0.0, best - float(scores[item_id]))
    regret = loss / best if best > 0 else 0.0
    return {"recommendation_id": item_id, "regret": regret, "hit": bool(regret <= threshold + TIE_TOLERANCE)}


def score_membership(scores, selected, epsilon=EPSILON_IOD):
    """Same evaluated additive-spill contract as the v4 independent evaluator."""
    if selected is None:
        return {
            "precision": None, "recall": None, "returned_fraction": None, "missed_targets": None,
            "alpha": None, "alpha_status": "output_unavailable", "coverage_valid": None,
            "true_positives": None, "false_positives": None, "selected_count": None,
        }
    mask = np.asarray(selected)
    scores = np.asarray(scores, dtype=float)
    if mask.shape != scores.shape or mask.dtype.kind != "b":
        raise ValueError("Set outputs must be Boolean masks in original item ID order")
    optimum = float(scores.max())
    gold = (1 + epsilon) * scores >= optimum - TIE_TOLERANCE
    hits = int(np.count_nonzero(mask & gold))
    missed = int(np.count_nonzero(~mask & gold))
    false_positives = mask & ~gold
    count = int(mask.sum())
    alpha = None
    if missed == 0:
        alpha = float(np.max(optimum - (1 + epsilon) * scores[false_positives])) if false_positives.any() else 0.0
    return {
        "precision": hits / max(1, count), "recall": hits / max(1, int(gold.sum())),
        "returned_fraction": count / len(scores), "missed_targets": missed, "alpha": alpha,
        "alpha_status": "defined" if missed == 0 else "missing_true_targets",
        "coverage_valid": missed == 0, "true_positives": hits, "false_positives": int(false_positives.sum()),
        "selected_count": count,
    }


def _catalog_and_user(case):
    if case.truth_family != "linear":
        raise ValueError("The companion benchmark requires linear utility.")
    seeds = case_seeds(case.n, case.d, case.seed)
    elements = draw_joint_matrix(case.n, case.d, seed=seeds["catalog_seed"], distribution=case.distribution)
    np.maximum(elements, TIE_TOLERANCE, out=elements)
    elements.flags.writeable = False
    generated_weights = make_joint_truth(case.d, seed=seeds["user_seed"], power_range=POWER_RANGE)["weights"]
    truth = {"weights": generated_weights, "powers": np.ones(case.d)}
    scores = score_values(elements, truth["weights"], truth["powers"])
    return elements, truth, scores, seeds


def _case_fields(case, *, protocol=PROTOCOL, scope=MEMBERSHIP_SCOPE):
    return {
        "case_id": case.case_id, "n_tuples": case.n, "n_attributes": case.d,
        "truth_family": case.truth_family, "protocol": protocol, "catalog_scope": scope,
    }


def _common(case_fields, method, *, charged=None, comparisons=None, seconds=None, status="ok", stop=None,
            origin="fresh", work_scope=None):
    return {
        **case_fields, "method": method, "charged_turns": charged, "comparisons": comparisons,
        "online_seconds": seconds, "status": status, "stop_reason": stop or "unspecified",
        "measurement_origin": origin, "runtime_scope": work_scope,
    }


def _top(same, scores, item, *, threshold=EPSILON_REGRET, **extra):
    return {**same, **score_recommendation(scores, item, threshold), "regret_threshold": threshold, **extra}


def _membership(same, scores, mask, output_type, **extra):
    return {**same, "output_type": output_type, **score_membership(scores, mask), **extra}


def _origin(result):
    if result.get("measurement_reused") or result.get("cached"):
        return "cached"
    if result.get("resumed_interaction"):
        return "resumed"
    return str(result.get("measurement_origin") or "fresh")


def _failure(reason, exc=None):
    return {
        "status": "failed" if exc is not None else "not_run",
        "stop_reason": reason,
        "error": f"{type(exc).__name__}: {exc}" if exc is not None else None,
        "measurement_origin": "unavailable",
    }


def _shortlist(scores, k):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Cannot shortlist a missing or nonfinite score")
    keep = np.zeros(len(scores), dtype=bool)
    top = np.lexsort((np.arange(len(scores)), -scores))[:min(k, len(scores))]
    keep[top] = True
    return keep


def _shrink_trace(result, names=("trace", "history")):
    source = next((result[name] for name in names if name in result), [])
    keys = ("round", "turn", "question_number", "charged_turns", "pair", "left_id", "right_id",
            "winner", "winner_id", "choice", "constraint_applied")
    return [{key: entry[key] for key in keys if key in entry} for entry in source]


def _trajectory(base, scores, checkpoints, *, range_turns, threshold=EPSILON_REGRET):
    rows = []
    points = sorted(checkpoints, key=lambda point: point.get("charged_turns", point.get("questions", 0)))
    for checkpoint in points:
        budget = int(checkpoint.get("charged_turns", checkpoint.get("questions", 0)))
        item = checkpoint.get("recommended_id", checkpoint.get("recommendation_id"))
        online_seconds = checkpoint.get("online_seconds")
        rows.append(_top({
            **base, "charged_turns": budget, "comparisons": max(0, budget - range_turns),
            "online_seconds": online_seconds, "status": "checkpoint", "stop_reason": "in_progress",
        }, scores, item, threshold=threshold, budget=budget, carried_forward=False))
    used = base["charged_turns"]
    can_carry = base["status"] in {"ok", "completed"} and used is not None
    if rows and can_carry:
        final = rows[-1]
        if final["recommendation_id"] is not None:
            for budget in range(final["budget"] + 1, QUESTION_CAP + 1):
                rows.append({**final, "budget": budget, "carried_forward": True})
    return rows


def _isrl_seed(case, method):
    tag = {"AA": 321031, "EA": 741103}[method]
    seeds = np.random.SeedSequence([case.seed, case.n, case.d, tag]).spawn(2)
    return tuple(int(seed.generate_state(1)[0]) for seed in seeds)


def _run_isrl(repo, method, X, oracle, case, config, *, threshold=EPSILON_REGRET, cache_dir=None):
    if case.truth_family != "linear":
        raise ValueError("AA and EA require linear utility; this case must use the v4–IOD benchmark.")

    from isrl_adapter import run_isrl, train_isrl
    from isrl_feature_adapter import build_isrl_features, select_isrl_candidates

    if repo is None:
        return _failure("author_source_unavailable")
    limit = config.aa_max_dimension if method == "AA" else config.ea_max_dimension
    if method == "EA" and case.n > config.isrl_max_candidates:
        limit = min(limit, config.ea_large_catalog_dimension)
    cache = Path(cache_dir) / f"isrl_{method.lower()}_measurement.json" if cache_dir else None
    if cache is not None and cache.is_file():
        stored = json.loads(cache.read_text())
        recorded = stored["result"]
        digest = identity_digest(recorded)
        if stored["sha256"] != digest:
            raise ValueError(f"ISRL cached run failed its recorded hash: {cache}")
        return {**recorded, "measurement_origin": "cached"}
    train_seed, run_seed = _isrl_seed(case, method)
    try:
        preprocessing_started = time.perf_counter()
        features, feature_audit = build_isrl_features(X, method=method, truth_family="linear",
                                                       power_range=POWER_RANGE, max_dimensions=limit)
        mapped = features.shape[1] != X.shape[1]
        candidates_started = time.perf_counter()
        candidate_ids, pool_audit = select_isrl_candidates(features, max_candidates=config.isrl_max_candidates)
        feature_seconds = candidates_started - preprocessing_started
        candidate_seconds = time.perf_counter() - candidates_started
        restricted = len(candidate_ids) < case.n
        policy, train_info = train_isrl(
            repo, method, features, epsilon=threshold, episodes=config.aa_episodes, seed=train_seed,
            action_space_size=5, episode_turn_cap=config.aa_train_turn_cap,
            training_seconds_cap=config.aa_training_seconds, candidate_ids=candidate_ids,
        )
        if policy is None:
            stopped_for_time = train_info.get("training_stop_counts", {}).get("training_time_cap", 0)
            return {
                **_failure(train_info.get("status", "training_unavailable")),
                "status": "time_limited" if stopped_for_time else "failed",
                "training": train_info, "feature_map": feature_audit, "projected_features": mapped,
                "effective_dimensions": features.shape[1], "candidate_pool": pool_audit,
                "candidate_pool_restricted": restricted,
                "feature_preprocessing_seconds": feature_seconds,
                "candidate_preprocessing_seconds": candidate_seconds,
            }
        # The verifier scores every row in the model feature space. Large
        # catalogs use at most four features to bound dense row-by-vertex work.
        verify_exact = method == "EA" and (not restricted or features.shape[1] <= 4)
        result = run_isrl(
            policy, features, oracle.winner, total_turn_cap=QUESTION_CAP, seed=run_seed,
            online_seconds_cap=config.aa_online_seconds, certificate_check=verify_exact,
        )
        verified = result.get("native_exact_verified")
        if result.get("stop_reason") == "native_exact":
            if verified is not True:
                result["stop_reason"] = "candidate_pool_terminal" if restricted else "native_terminal_unverified"
            elif mapped:
                result["stop_reason"] = "projected_model_exact"
        certificate_scope = None if verified is None else (
            "all original rows in grouped feature space" if mapped else "all original rows in native feature space"
        )
        result.update(training=train_info, training_seed=train_seed, inference_seed=run_seed,
                      feature_map=feature_audit, projected_features=mapped,
                      effective_dimensions=features.shape[1], candidate_pool=pool_audit,
                      candidate_pool_restricted=restricted, ea_verification_scope=certificate_scope,
                      feature_preprocessing_seconds=feature_seconds,
                      candidate_preprocessing_seconds=candidate_seconds)
        if cache is not None:
            from utility_compare.joint_experiment import plain

            record = plain(result)
            cache.parent.mkdir(parents=True, exist_ok=True)
            save_json(cache, {"result": record, "sha256": identity_digest(record)})
        return result
    except (ValueError, RuntimeError, TimeoutError, ImportError, subprocess.SubprocessError, MemoryError, OSError) as exc:
        return _failure("author_run_failed", exc)


def _isrl_status(result):
    status = result.get("status")
    if status in {"failed", "not_run", "time_limited"}:
        return status
    reason = str(result.get("stop_reason", ""))
    if any(token in reason for token in ("timeout", "deadline", "time_limit", "time_cap")):
        return "time_limited"
    if any(token in reason for token in ("infeas", "error", "failure")):
        return "failed"
    return status or "ok"


def _isrl_row(case_fields, method, result, scores, *, threshold=EPSILON_REGRET):
    charged = result.get("questions", result.get("charged_turns"))
    status = _isrl_status(result)
    training = result.get("training") or {}
    projected = result.get("projected_features")
    restricted = result.get("candidate_pool_restricted")
    qualifiers = []
    if projected:
        qualifiers.append("grouped features")
    if restricted:
        qualifiers.append("bounded candidates")
    label = f"ISRL {method}" + (" (" + ", ".join(qualifiers) + ")" if qualifiers else "")
    common = _common(
        case_fields, label, charged=charged, comparisons=charged,
        seconds=result.get("online_seconds"), status=status,
        stop=result.get("stop_reason"), origin=result.get("measurement_origin", "fresh"),
        work_scope="inference through point output",
    )
    row = _top(common, scores, result.get("recommended_id"), threshold=threshold,
               requested_turns=QUESTION_CAP,
               training_seconds=training.get("training_seconds", training.get("seconds")),
               training_status=training.get("status"),
               dqn_updates=training.get("dqn_updates"),
               positive_terminal_rewards=training.get("positive_terminal_rewards"),
               aa_lp_backend=training.get("aa_lp_backend"),
               preprocessing_seconds=result.get("preprocess_seconds"),
               feature_preprocessing_seconds=result.get("feature_preprocessing_seconds"),
               candidate_preprocessing_seconds=result.get("candidate_preprocessing_seconds"),
               paper_model_applicable=(case_fields["truth_family"] == "linear" and not projected),
               effective_dimensions=result.get("effective_dimensions"),
               projected_features=projected,
               candidate_pool_restricted=restricted,
               candidate_count=training.get("candidate_count"),
               candidate_limit=(result.get("candidate_pool") or {}).get("candidate_limit"),
               ea_verification_scope=result.get("ea_verification_scope"),
               recommendation_rule=result.get("recommendation_rule"),
               ea_certificate=result.get("native_exact_verified") if not projected else None,
               ea_projected_certificate=result.get("native_exact_verified") if projected else None,
               evaluation_recommendation_turn=result.get("recommendation_turn"),
               error=result.get("error"))
    return row, common


def _single_case(config, case, case_dir, run_digest, policy_path, repo):
    from v4_adapters import V4Catalog, make_iod_feedback, run_v4_iod, run_v4_new

    case_dir.mkdir(parents=True, exist_ok=True)
    matrix, truth, scores, seeds = _catalog_and_user(case)
    case_fields = _case_fields(case)
    catalog = V4Catalog(matrix, seed=seeds["catalog_seed"])
    oracle = Oracle(scores)
    audit = {
        "catalog_seed": seeds["catalog_seed"], "user_seed": seeds["user_seed"],
        "catalog_sha256": array_sha256(matrix), "user_weights_sha256": array_sha256(truth["weights"]),
        "user_powers_sha256": array_sha256(truth["powers"]), "normalization_floor": TIE_TOLERANCE,
        "initial_context": None, "range_response": list(POWER_RANGE), "hidden_true_power": 1.0,
        "distribution": case.distribution, "methods": {},
    }
    provenance = {"shared_measurement_identity": run_digest, "case_id": case.case_id, **seeds}
    top, sets, trajectory = [], [], []
    try:
        new = run_v4_new(
            catalog, oracle.signed, policy_path=policy_path, output_dir=case_dir / "new_system",
            seed=seeds["catalog_seed"], power_range=POWER_RANGE, initial_context=None, epsilon=EPSILON_IOD,
            questions=QUESTION_CAP, fit_steps=config.fit_steps, ensemble_steps=config.ensemble_steps,
            particles=config.particles, ensemble_workers=config.ensemble_workers,
            certify_seconds=config.certify_seconds, certify_candidates=config.certify_candidates,
            backend=config.backend, model_name=config.model_name, provenance=provenance, evaluation_seeds=seeds,
        )
    except (ValueError, RuntimeError, TimeoutError, MemoryError, OSError) as exc:
        new = _failure("new_system_failed", exc)
    new_comparisons = new.get("adaptive_questions")
    new_charged = new.get("questions_total")
    stop = new.get("stopping_reason", new.get("stop_reason"))
    new_common = _common(
        case_fields, "New system v4", charged=new_charged, comparisons=new_comparisons,
        seconds=new.get("top_online_seconds"), status=new.get("status", "ok"), stop=stop,
        origin=_origin(new), work_scope="interaction through point output",
    )
    top.append(_top(new_common, scores, new.get("recommended_id"), requested_turns=QUESTION_CAP,
                    elicitation_protocol=RANGE_PROTOCOL, range_turns=1 if new_charged else None,
                    top_rank_rule="argmax of the fitted utility across the shared catalog", error=new.get("error")))
    trajectory.extend(_trajectory(new_common, scores, new.get("checkpoints", []), range_turns=1))
    full_new = {**new_common, "online_seconds": new.get("online_seconds", new.get("system_body_seconds")),
                "runtime_scope": "full v4 run through empirical and certified outcomes"}
    for mask_name, label in (("selected", "certified outer"), ("empirical_selected", "empirical shortlist")):
        row = _membership(full_new, scores, new.get(mask_name), label,
                          certified=mask_name == "selected" and new.get("membership_certified") is True)
        if row["coverage_valid"] is False and mask_name == "selected":
            row["status"] = "quality_failure"
        sets.append(row)
    sets.append(_membership(
        _common(case_fields, "Range-only envelope", charged=1, comparisons=0, status="control",
                stop="no_feedback_control", origin="derived", work_scope="part of the v4 run"),
        scores, new.get("certified_envelope_selected"), "unlearned range envelope",
    ))
    sets.append(_membership(
        _common(case_fields, "Return-all", charged=0, comparisons=0, status="control",
                stop="no_feedback_control", origin="derived", work_scope="untimed control"),
        scores, np.ones(case.n, dtype=bool), "all catalog items",
    ))
    audit["methods"]["New system v4"] = {
        "status": new.get("status"), "trace": _shrink_trace(new), "range_question": new.get("range_question"),
        "checkpoint_stats": new.get("checkpoint_statistics"), "stage_times": new.get("stage_times"),
        "certificate": new.get("certificate"), "fit": new.get("fit"), "origin": _origin(new),
        "error": new.get("error"), "policy_provenance": new.get("policy_provenance"),
        "top_online_seconds": new.get("top_online_seconds"),
    }

    ranking_sources = [("New system v4 ranked", new_common, new.get("point_scores"))]
    feedback = make_iod_feedback(truth["weights"], power_range=POWER_RANGE)
    for budget in config.iod_budgets:
        iod_fields = {**case_fields, "protocol": "native IOD initialization + requested adaptive budget"}
        label = f"IOD off-grid +{budget}"
        try:
            result = run_v4_iod(
                catalog, oracle.signed, feedback=feedback, output_dir=case_dir / f"iod_budget_{budget}",
                seed=seeds["catalog_seed"], adaptive_questions=budget, power_range=POWER_RANGE,
                epsilon=EPSILON_IOD, timeout=config.iod_timeout,
                membership_seconds=config.iod_membership_seconds,
                membership_lp_candidates=config.iod_membership_candidates, provenance=provenance,
                pair_pool=config.iod_pair_pool, grid_size=config.iod_grid_size, memory_gib=config.iod_memory_gib,
            )
        except (ValueError, RuntimeError, TimeoutError, MemoryError, OSError) as exc:
            result = _failure("iod_run_failed", exc)
        common = _common(
            iod_fields, label, charged=result.get("questions_total"),
            comparisons=result.get("pairwise_questions"),
            seconds=result.get("online_seconds", result.get("system_run_seconds")),
            status=result.get("status", "ok"), stop=result.get("stopping_reason", result.get("stop_reason")),
            origin=_origin(result), work_scope="IOD initialization, selection and outer membership",
        )
        row = _membership(
            common, scores, result.get("selected"), "IOD off-grid outer",
            requested_adaptive_questions=budget, requested_total_questions=case.d + 2 + budget,
            initialization_questions=result.get("mandatory_questions"),
            completed=result.get("completed"), error=result.get("error"),
        )
        if row["coverage_valid"] is False:
            row["status"] = "quality_failure"
        sets.append(row)
        if budget == 15:
            diag = {**common, "method": label + " (diagnostic point)",
                    "runtime_scope": "full native IOD interaction and membership; point read from grid witness"}
            top.append(_top(
                diag, scores, result.get("diagnostic_recommended_id"),
                requested_turns=case.d + 2 + budget, output_scope="diagnostic point from mean feasible grid witness",
                recommendation_rule=result.get("diagnostic_point_output_rule"), error=result.get("error"),
            ))
            ranking_sources.append((label + " ranked", diag, result.get("point_scores")))
        audit["methods"][label] = {
            "trace": _shrink_trace(result), "status": result.get("status"), "error": result.get("error"),
            "origin": _origin(result), "feature_seconds": result.get("feature_build_seconds"),
            "interaction_seconds": result.get("interaction_seconds"),
            "classification_seconds": result.get("classification_seconds"),
        }

    for method in ("AA", "EA"):
        result = _run_isrl(repo, method, matrix, oracle, case, config, cache_dir=case_dir)
        row, common = _isrl_row(case_fields, method, result, scores)
        top.append(row)
        trajectory.extend(_trajectory(common, scores, result.get("checkpoints", []), range_turns=0))
        audit["methods"][row["method"]] = {
            "trace": _shrink_trace(result, ("history", "trace")), "error": result.get("error"),
            "training": result.get("training"), "stop_reason": result.get("stop_reason"),
            "status": _isrl_status(result), "training_seed": result.get("training_seed"),
            "inference_seed": result.get("inference_seed"), "feature_map": result.get("feature_map"),
            "candidate_pool": result.get("candidate_pool"),
            "ea_verification_scope": result.get("ea_verification_scope"),
            "feature_preprocessing_seconds": result.get("feature_preprocessing_seconds"),
            "candidate_preprocessing_seconds": result.get("candidate_preprocessing_seconds"),
        }
        ranking_sources.append((row["method"] + " ranked", common, result.get("rank_scores")))

    if config.shortlist_k > 0:
        for label, row, raw in ranking_sources:
            start = time.perf_counter()
            mask = _shortlist(raw, config.shortlist_k) if raw is not None else None
            shortlist_seconds = time.perf_counter() - start if mask is not None else None
            clipped = {k: row[k] for k in new_common if k in row}
            clipped["method"] = label
            clipped["runtime_scope"] = row["runtime_scope"] + " plus shortlist adapter"
            if shortlist_seconds is not None and clipped.get("online_seconds") is not None:
                clipped["online_seconds"] += shortlist_seconds
            sets.append(_membership(
                clipped, scores, mask, "fixed-length ranked shortlist",
                requested_k=config.shortlist_k, adapter_seconds=shortlist_seconds,
            ))
    if trajectory:
        audit["actual_14_pairwise_checkpoint"] = {
            method: next((point for point in trajectory
                          if point["method"] == method and point["comparisons"] == 14 and not point["carried_forward"]), None)
            for method in (point["method"] for point in top)
        }
    save_json(case_dir / "paired_audit.json", audit)
    return top, sets, trajectory, audit


def _validate_linear_config(config: Config):
    if not config.cases or any(case.truth_family != "linear" for case in config.cases):
        raise ValueError("The AA/EA companion accepts only linear cases with all true powers equal to one.")
    if len({case.case_id for case in config.cases}) != len(config.cases):
        raise ValueError("The linear companion requires unique case IDs.")
    if (not 2 <= config.ea_max_dimension <= 10 or not 2 <= config.aa_max_dimension <= 25
            or not 2 <= config.ea_large_catalog_dimension <= 4):
        raise ValueError("Modeled feature width exceeds the declared companion bounds.")


def run_benchmark(config, output_root, *, existing_author_repo=None):
    """One measurement per configured linear case and version, with durable v4 state."""
    _validate_linear_config(config)
    from isrl_adapter import prepare_author_code
    from v4_adapters import prepare_v4_policy

    output_root = Path(output_root).expanduser().resolve()
    identity = run_identity(config)
    run_digest = identity_digest(identity)
    root = output_root / f"{config.profile}-{run_digest[:16]}"
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "measurement_identity.json", {"sha256": run_digest, **identity})
    progress_path = root / "benchmark_progress.json"
    completed = []
    save_json(progress_path, {"status": "running", "completed": completed})
    print(f"Run directory: {root}")
    try:
        repo = prepare_author_code(output_root / "author_cache", existing_repo=existing_author_repo)
        author_error = None
    except (ValueError, RuntimeError, ImportError, OSError, subprocess.SubprocessError) as exc:
        repo, author_error = None, f"{type(exc).__name__}: {exc}"
        print(f"Interactive Search source unavailable: {author_error}")

    audit = {"measurement_identity": identity, "measurement_identity_sha256": run_digest,
             "current_session_freshness": "Check the origin field of every outcome",
             "author_source_error": author_error, "paired_cases": {}}
    top, sets, trajectory = [], [], []
    with threadpool_limits(limits=1):
        policy_path, policy_info = prepare_v4_policy(root / "new_policy.json", episodes=config.policy_episodes,
                                                     train_d=config.policy_d, seed=2026, epsilon=EPSILON_IOD)
        audit["new_policy"] = policy_info
        for case in config.cases:
            print(f"Running {case.case_id}")
            case_top, case_sets, case_trajectory, case_audit = _single_case(
                config, case, root / case.case_id, run_digest, policy_path, repo,
            )
            top.extend(case_top)
            sets.extend(case_sets)
            trajectory.extend(case_trajectory)
            audit["paired_cases"][case.case_id] = case_audit
            completed.append(case.case_id)
            save_json(progress_path, {"status": "running", "completed": completed})
    save_json(progress_path, {"status": "completed", "completed": completed})
    return {
        "root": root, "top_rows": top, "set_rows": sets, "trajectory_rows": trajectory,
        "diagnostic_rows": [], "native_rows": [], "audit": audit,
    }


def validate_smoke(run):
    """Fail loudly if missing method execution was masked by a status row."""
    valid = [r for r in run["top_rows"] if r["recommendation_id"] is not None]
    for case_id in run["audit"]["paired_cases"]:
        case_rows = [row for row in valid if row["case_id"] == case_id]
        for method in ("New system v4", "ISRL AA", "ISRL EA", "IOD off-grid +15"):
            if not any(row["method"].startswith(method) for row in case_rows):
                raise AssertionError(f"Smoke run did not produce a recommendation for {method} on {case_id}")
    for r in run["top_rows"]:
        if (not r["method"].startswith("IOD") and r["charged_turns"] is not None
                and not 0 <= r["charged_turns"] <= QUESTION_CAP):
            raise AssertionError("A point-method interaction exceeded the actual total prompt cap")
        if r["method"] == "New system v4" and r["recommendation_id"] is not None:
            assert 1 + r["comparisons"] == r["charged_turns"]
    for r in run["set_rows"]:
        if r["missed_targets"]:
            assert r["alpha"] is None
        if r["status"] == "quality_failure":
            raise AssertionError("A method labeled as certified missed an evaluated target")
    cases = {r["case_id"] for r in valid if r["method"] == "New system v4"}
    for case_id in cases:
        iod = [r for r in run["set_rows"] if r["case_id"] == case_id and r["output_type"] == "IOD off-grid outer"]
        assert len(iod) == 4 and any(r["coverage_valid"] is True for r in iod)
    for case in run["audit"]["paired_cases"].values():
        assert case["hidden_true_power"] == 1.0
    return {"recommendations": len(valid), "paired_cases": len(cases), "set_rows": len(run["set_rows"])}
