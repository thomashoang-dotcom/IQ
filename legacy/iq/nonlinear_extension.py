"""Add off-model AA and EA to the original v4 nonlinear evaluation.

The original sweep owns the nonlinear catalog, oracle, v4 results, IOD
results, and their run conditions. This module reads completed artifacts
without changing them. AA and EA use power-1 models and ask the unchanged
continuous-power oracle about original row IDs.
"""

from importlib import metadata
from pathlib import Path
from time import perf_counter
import json
import re
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

import isrl_adapter
import isrl_feature_adapter
from linear_runner_core import score_membership, score_recommendation
from utility_compare.joint_data import draw_joint_matrix, score_values
from utility_compare.joint_experiment import array_sha256, file_sha256, plain, save_json
from utility_compare.measurement_identity import (
    collect_hardware_identity, dependency_identity, identity_digest,
)

CASE_NAME = re.compile(r"case_n(\d+)_d(\d+)_seed(\d+)")
TRACK = "original nonlinear truth (legacy v4 setup)"
METHODS = ("AA", "EA")
QUESTION_CAP = 15
SMALL_FEATURE_DIMENSIONS = 8
LARGE_FEATURE_DIMENSIONS = 4
FULL_CANDIDATE_LIMIT = 192


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _completed_cases(legacy_root, expected_shapes, seed):
    if expected_shapes is None:
        matches = [path for path in legacy_root.iterdir()
                   if path.is_dir() and CASE_NAME.fullmatch(path.name)
                   and (path / "sweep_metrics.json").is_file()]
        return sorted(matches, key=lambda path: tuple(map(int, CASE_NAME.fullmatch(path.name).groups())))
    paths = [legacy_root / f"case_n{n}_d{d}_seed{seed}" for n, d in expected_shapes]
    missing = [path.name for path in paths if not (path / "sweep_metrics.json").is_file()]
    if missing:
        raise ValueError(f"Complete the original nonlinear sweep before adding AA and EA. Pending: {', '.join(missing)}")
    return paths


def _fixture(case):
    """Regenerate only the numeric matrix, using the exact old catalog bytes."""
    n, d, seed = map(int, CASE_NAME.fullmatch(case.name).groups())
    manifest = _read_json(case / "data_manifest.json")
    recovery = _read_json(case / "new_recovery_manifest.json")
    if not manifest.get("complete") or (n, d) != (manifest["n"], manifest["d"]):
        raise ValueError(f"Invalid fixture catalog manifest for {case.name}")
    if recovery.get("catalog_numeric_sha256") != manifest["numeric_sha256"]:
        raise ValueError(f"Conflicting catalog hashes for {case.name}")
    for path in ("new_state.json", "data_manifest.json", "evaluation_truth.npz", "power_range_answer.json"):
        if file_sha256(case / path) != recovery["files"][path]:
            raise ValueError(f"Legacy artifact hash changed for {case.name}/{path}")
    matrix = draw_joint_matrix(
        n, d, seed=manifest["seed"], distribution=manifest["distribution"],
        block_rows=manifest["block_rows"],
    )
    if array_sha256(matrix) != manifest["numeric_sha256"]:
        raise ValueError(f"Regenerated catalog differs from the original fixture {case.name}")

    with np.load(case / "evaluation_truth.npz", allow_pickle=False) as archive:
        weights = archive["weights"]
        powers = archive["powers"]
        power_range = tuple(map(float, archive["power_range"]))
    answer = _read_json(case / "power_range_answer.json")
    if tuple(answer["power_range"]) != power_range:
        raise ValueError(f"Legacy range answer conflicts with evaluator provenance for {case.name}")
    if np.all(powers == 1) or np.any(powers < power_range[0]) or np.any(powers > power_range[1]):
        raise ValueError(f"Expected original in-range nonlinear powers for {case.name}")
    scores = score_values(matrix, weights, powers, batch_rows=manifest["block_rows"])
    matrix.flags.writeable = False
    scores.flags.writeable = False
    audit = {
        "case_id": case.name, "n_tuples": n, "n_attributes": d, "seed": seed,
        "catalog_seed": manifest["seed"], "catalog_sha256": manifest["numeric_sha256"],
        "catalog_identity_verified": True, "evaluator_truth_sha256": recovery["files"]["evaluation_truth.npz"],
        "observed_power_range": list(power_range),
        "evaluation_power_min": float(np.min(powers)), "evaluation_power_max": float(np.max(powers)),
    }
    return matrix, scores, audit


def _model_input(matrix, method):
    # The optimizer sees only observable catalog values and a p=1 representation.
    # It never sees the hidden evaluator arrays or true utility scores.
    projected_width = (LARGE_FEATURE_DIMENSIONS if matrix.shape[0] > FULL_CANDIDATE_LIMIT
                       else SMALL_FEATURE_DIMENSIONS)
    return isrl_feature_adapter.build_isrl_features(
        matrix, method=method, truth_family="continuous_power", max_dimensions=projected_width,
    )


def _identity(config):
    dependencies = dependency_identity("template")
    for name in ("torch", "swiglpk", "cvxpy", "qpsolvers", "osqp"):
        try:
            dependencies["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies["packages"][name] = None
    sources = (Path(__file__), Path(isrl_adapter.__file__), Path(isrl_feature_adapter.__file__))
    return {
        "schema": "iod-v4-nonlinear-isrl-extension-v1", "settings": config,
        "author_commit": isrl_adapter.AUTHOR_COMMIT,
        "hardware": collect_hardware_identity(), "dependencies": dependencies,
        "source_sha256": {source.name: file_sha256(source) for source in sources},
        "online_timing": "one CPU numeric thread; offline training and input projection reported separately",
        "rank_view": "stable score-based top-k, method terminal recommendation separately",
    }


def _run_author(repo, method, features, candidate_ids, answer, audit, config, cache_file):
    train_seed, inference_seed = np.random.SeedSequence(
        [audit["seed"], audit["n_tuples"], audit["n_attributes"], 1349, METHODS.index(method)],
    ).generate_state(2).tolist()

    if cache_file.is_file():
        saved = _read_json(cache_file)
        if saved["result_hash"] != identity_digest(saved["result"]):
            raise ValueError(f"AA/EA result cache integrity check failed: {cache_file}")
        return {**saved["result"], "measurement_origin": "cached"}

    try:
        policy, training = isrl_adapter.train_isrl(
            repo, method, features,
            epsilon=config["epsilon_regret"], episodes=config["episodes"], seed=train_seed,
            episode_turn_cap=config["episode_turn_cap"],
            training_seconds_cap=config["training_seconds_cap"], candidate_ids=candidate_ids,
        )
        if policy is None:
            timed_out = training.get("training_stop_counts", {}).get("training_time_cap", 0) > 0
            result = {
                "status": "time_limited" if timed_out else "failed",
                "stop_reason": "training_time_cap" if timed_out else "no_training_updates",
                "training": training,
            }
        else:
            result = isrl_adapter.run_isrl(
                policy, features, answer, seed=inference_seed, total_turn_cap=QUESTION_CAP,
                online_seconds_cap=config["online_seconds_cap"], certificate_check=False,
            )
            result["training"] = training
    except (ValueError, RuntimeError, TimeoutError, ImportError, subprocess.SubprocessError, OSError) as error:
        result = {
            "status": "failed", "stop_reason": "author_run_failed",
            "detail": f"{type(error).__name__}: {error}",
        }

    result.update({
        "train_seed": train_seed, "inference_seed": inference_seed, "measurement_origin": "fresh",
        "model_assumption": "linear p=1 on observable features",
        "evaluation_assumption": "continuous nonlinear utility on original attributes",
        "certificate_valid_for_hidden_user": False,
    })
    result = plain(result)
    save_json(cache_file, {"result": result, "result_hash": identity_digest(result)})
    return result


def _status(result):
    if result.get("stop_reason") == "time_cap":
        return "time_limited"
    if result.get("stop_reason") == "infeasible":
        return "linear_model_infeasible"
    if result.get("stop_reason") == "numeric_or_geometry_failure":
        return "failed"
    return result.get("status", "ok")


def _common(audit, method, *, status, stop_reason, charged_turns, comparisons,
            online_seconds, origin, runtime_scope):
    return {
        "case_id": audit["case_id"], "n_tuples": audit["n_tuples"], "n_attributes": audit["n_attributes"],
        "truth_family": "continuous_power", "protocol": TRACK, "method": method,
        "status": status, "stop_reason": stop_reason or "legacy_unspecified",
        "charged_turns": charged_turns, "comparisons": comparisons, "online_seconds": online_seconds,
        "measurement_origin": origin, "runtime_scope": runtime_scope,
    }


def _ranking(state, n):
    values = state.get("point_scores", state.get("rank_scores"))
    if values is None:
        return None
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("Predicted rankings must be finite and aligned with original tuple IDs")
    return np.argsort(-scores, kind="stable")


def _point_row(common, scores, item, threshold, **details):
    return {**common, **score_recommendation(scores, item, threshold=threshold),
            "regret_threshold": threshold, **details}


def _set_row(common, scores, selected, epsilon, output_type, *, certified=False, **details):
    mask = None if selected is None else np.asarray(selected)
    return {**common, **score_membership(scores, mask, epsilon=epsilon),
            "output_type": output_type, "certified": certified, **details}


def _rank_row(common, scores, ranking, epsilon, k):
    selected = None
    if ranking is not None:
        selected = np.zeros(scores.size, dtype=bool)
        selected[ranking[:k]] = True
    return _set_row(common, scores, selected, epsilon, "matched fixed top-k",
                    requested_k=k, rank_rule="stable descending predicted score across original catalog")


def _legacy_rows(case, scores, audit, config):
    summary = _read_json(case / "sweep_metrics.json")
    v4 = _read_json(case / "new_state.json")
    epsilon = config["epsilon_iod"]
    threshold = config["epsilon_regret"]

    def require_epsilon(row):
        if not np.isclose(float(row["epsilon"]), epsilon, atol=1e-14, rtol=0):
            raise ValueError(f"Different epsilon in legacy case {case.name}")

    require_epsilon(summary["new_row"])
    v4_common = _common(
        audit, "v4", status=v4["status"], stop_reason=v4.get("stopping_reason"),
        charged_turns=v4.get("questions_total"), comparisons=v4.get("adaptive_questions"),
        online_seconds=v4.get("system_run_seconds"), origin="retained original v4 measurement",
        runtime_scope="legacy preprocessing, fitting, and both membership outputs",
    )
    ranking = _ranking(v4, scores.size)
    top = [_point_row(v4_common, scores, int(ranking[0]) if ranking is not None else None, threshold,
                      point_rule="legacy fitted-utility argmax",
                      volunteered_judgments=summary["new_row"].get("initial_context_evidence_count"))]
    sets = [
        _set_row(v4_common, scores, v4.get("selected"), epsilon, "native certified outer",
                 certified=v4.get("membership_certified", False)),
        _set_row(v4_common, scores, v4.get("empirical_selected"), epsilon, "empirical v4 shortlist"),
        _rank_row(v4_common, scores, ranking, epsilon, config["shortlist_k"]),
    ]
    methods_audit = {"v4": {"state_hash": file_sha256(case / "new_state.json"),
                            "protocol": "original volunteered context + range response + pairwise turns",
                            "legacy_fingerprint": summary.get("fingerprint")}}

    baselines = summary.get("baseline_rows", {})
    if str(config["iod_budget"]) not in baselines:
        raise ValueError(f"Missing requested IOD adaptive budget {config['iod_budget']} for {case.name}")
    for budget, row in sorted(baselines.items(), key=lambda pair: int(pair[0])):
        require_epsilon(row)
        state_path = case / f"iod_budget_{budget}" / "iod_state.json"
        state = _read_json(state_path)
        if int(state["requested_adaptive_questions"]) != int(budget):
            raise ValueError(f"IOD artifact budget differs from the recorded budget for {case.name}")
        label = f"IOD +{budget} adaptive"
        common = _common(
            audit, label, status=row["status"], stop_reason=state.get("stopping_reason"),
            charged_turns=row.get("questions_total"), comparisons=row.get("adaptive_questions"),
            online_seconds=row.get("system_run_seconds"), origin="retained original IOD measurement",
            runtime_scope="legacy IOD preprocessing, interaction, and membership output",
        )
        native_mask = state.get("selected")
        sets.append(_set_row(common, scores, native_mask, epsilon, "native IOD outer",
                             certified=state.get("membership_certified", False)))
        methods_audit[label] = {"state_hash": file_sha256(state_path),
                                "completed": row.get("completed"), "legacy_fingerprint": summary.get("fingerprint")}
        if int(budget) == config["iod_budget"]:
            ranking = _ranking(state, scores.size)
            top.append(_point_row(common, scores, int(ranking[0]) if ranking is not None else None, threshold,
                                  point_rule="derived diagnostic argmax of saved IOD fitted scores",
                                  requested_adaptive_questions=int(budget), volunteered_judgments=0))
            sets.append(_rank_row(common, scores, ranking, epsilon, config["shortlist_k"]))
    return top, sets, methods_audit


def _validate_config(profile, shortlist_k, iod_budget, epsilon, author_episodes,
                     training_seconds_cap, online_seconds_cap):
    if profile not in ("full", "smoke"):
        raise ValueError("Expected full or smoke profile")
    if shortlist_k <= 0 or iod_budget < 0 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Use a positive shortlist size and epsilon, and nonnegative IOD adaptive budget")
    episodes = (48 if profile == "full" else 12) if author_episodes is None else author_episodes
    train_cap = (60 if profile == "full" else 30) if training_seconds_cap is None else training_seconds_cap
    online_cap = 45 if online_seconds_cap is None else online_seconds_cap
    if episodes <= 0 or not np.isfinite(train_cap) or not np.isfinite(online_cap) or min(train_cap, online_cap) <= 0:
        raise ValueError("Use positive finite AA/EA budgets")
    return {
        "profile": profile, "iod_budget": iod_budget, "shortlist_k": shortlist_k,
        "epsilon_iod": float(epsilon), "epsilon_regret": float(epsilon / (1 + epsilon)),
        "episodes": episodes, "episode_turn_cap": 35 if profile == "full" else 20,
        "training_seconds_cap": train_cap, "online_seconds_cap": online_cap,
        "comparison_cap": QUESTION_CAP, "small_max_linear_features": SMALL_FEATURE_DIMENSIONS,
        "large_max_linear_features": LARGE_FEATURE_DIMENSIONS,
        "full_interaction_candidate_limit": FULL_CANDIDATE_LIMIT,
    }


def run_nonlinear_extension(
    legacy_root, output_root, *, profile="full", existing_author_repo=None, iod_budget=15,
    shortlist_k=10, epsilon=.05, expected_shapes=None, seed=42,
    author_episodes=None, training_seconds_cap=None, online_seconds_cap=None,
):
    """Return report-ready rows for both AA and EA on every nonlinear fixture.

    A nonlinear oracle is used only for real simulated answers and evaluation.
    IOD and v4 are read-only legacy results. AA/EA can fail due to incompatible
    feedback, represented explicitly with the latest available recommendation.
    """
    legacy_root, output_root = Path(legacy_root), Path(output_root)
    config = _validate_config(profile, shortlist_k, iod_budget, epsilon,
                              author_episodes, training_seconds_cap, online_seconds_cap)
    paths = _completed_cases(legacy_root, expected_shapes, seed)
    if not paths:
        raise ValueError("No completed nonlinear sweep cases to compare")
    identity = _identity(config)
    root = output_root / f"nonlinear-{identity_digest(identity)[:16]}"
    root.mkdir(parents=True, exist_ok=True)
    repo = isrl_adapter.prepare_author_code(output_root / "author_cache", existing_repo=existing_author_repo)
    rows = {"top_rows": [], "set_rows": [], "trajectory_rows": [], "native_rows": [], "diagnostic_rows": []}
    audit = {"measurement_identity": identity, "legacy_root": str(legacy_root), "paired_cases": {}}

    with threadpool_limits(limits=1):
        for case in paths:
            print(f"Nonlinear comparative extension: {case.name}", flush=True)
            matrix, scores, fixture = _fixture(case)
            top, sets, methods_audit = _legacy_rows(case, scores, fixture, config)
            rows["top_rows"].extend(top)
            rows["set_rows"].extend(sets)

            def answer(first, second):
                if first == second or not 0 <= first < scores.size or not 0 <= second < scores.size:
                    raise ValueError("Invalid pair of original tuple IDs")
                # Match the old evaluator's actual v4/IOD tie rule exactly.
                return int(first if scores[first] >= scores[second] else second)

            for method in METHODS:
                started = perf_counter()
                features, feature_audit = _model_input(matrix, method)
                feature_seconds = perf_counter() - started
                candidate_started = perf_counter()
                candidate_ids, candidate_audit = isrl_feature_adapter.select_isrl_candidates(
                    features, max_candidates=FULL_CANDIDATE_LIMIT,
                )
                candidate_rule = candidate_audit["rule"]
                candidate_seconds = perf_counter() - candidate_started
                measurement_key = identity_digest({
                    "catalog_sha256": fixture["catalog_sha256"],
                    "truth_sha256": fixture["evaluator_truth_sha256"],
                    "features_sha256": array_sha256(features),
                    "candidate_ids_sha256": array_sha256(candidate_ids),
                })
                destination = root / f"{case.name}-{measurement_key[:16]}"
                destination.mkdir(exist_ok=True)
                result = _run_author(repo, method, features, candidate_ids, answer, fixture, config,
                                     destination / f"{method.lower()}_measurement.json")
                label = f"ISRL {method} (linear model)"
                author_stop = result.get("stop_reason")
                display_stop = "linear_model_terminal" if method == "EA" and author_stop == "native_exact" else author_stop
                common = _common(
                    fixture, label, status=_status(result),
                    stop_reason=display_stop, charged_turns=result.get("questions"),
                    comparisons=result.get("questions"), online_seconds=result.get("online_seconds"),
                    origin=result["measurement_origin"], runtime_scope="online point inference; projection separate",
                )
                ranking = _ranking(result, scores.size)
                training = result.get("training", {})
                rows["top_rows"].append(_point_row(
                    common, scores, result.get("recommended_id"), config["epsilon_regret"],
                    feature_dimensions=int(features.shape[1]), requested_turns=QUESTION_CAP,
                    preprocessing_seconds=(feature_seconds if result.get("measurement_origin") == "fresh" else None),
                    training_seconds=training.get("training_seconds"),
                    candidate_count=int(candidate_ids.size), candidate_selection_rule=candidate_rule,
                    candidate_seconds=(candidate_seconds if result.get("measurement_origin") == "fresh" else None),
                    trained_episodes=training.get("episodes_completed"),
                    positive_terminal_rewards=training.get("positive_terminal_rewards"),
                    model_power=1, hidden_power_family="continuous", paper_model_applicable=False,
                    volunteered_judgments=0, range_questions=0, author_episode_budget=config["episodes"],
                    recommendation_rule=result.get("recommendation_rule"), detail=result.get("detail"),
                ))
                rows["set_rows"].append(_rank_row(common, scores, ranking, config["epsilon_iod"], shortlist_k))
                for checkpoint in result.get("checkpoints", []):
                    budget = checkpoint["charged_turns"]
                    details = {**common, "charged_turns": budget, "comparisons": budget,
                               "online_seconds": checkpoint["online_seconds"]}
                    rows["trajectory_rows"].append(_point_row(
                        details, scores, checkpoint["recommended_id"], config["epsilon_regret"], budget=budget))
                methods_audit[label] = {
                    "feature_audit": plain(feature_audit), "feature_dimensions": int(features.shape[1]),
                    "feature_seconds_this_session": feature_seconds, "input_power": 1,
                    "candidate_rule": candidate_rule, "candidate_ids": candidate_ids.tolist(),
                    "candidate_pool": candidate_audit,
                    "candidate_seconds_this_session": candidate_seconds,
                    "stop_reason": result.get("stop_reason"), "training": training,
                    "measurements": str(destination / f"{method.lower()}_measurement.json"),
                }
            audit["paired_cases"][case.name] = {**fixture, "methods": methods_audit}
            del matrix, scores

    save_json(root / "paired_case_audit.json", audit)
    return {**rows, "audit": audit, "root": root}
