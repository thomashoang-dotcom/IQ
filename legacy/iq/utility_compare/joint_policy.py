"""Required REINFORCE selection for jointly learned weights and continuous powers.

The policy observes only raw catalog values and the current learned ensemble.
Hidden training parameters enter oracle replies and offline reward labels only.
The first elicited exponent range consumes one question; at most fourteen
adaptive comparisons remain under the fifteen-question total online cap.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit, xlogy


FEATURE_NAMES = ["bias", "predictive_entropy", "disagreement", "joint_utility_spread",
                 "raw_feature_distance", "near_best", "balance", "spread_times_remaining"]
ALGORITHM = "finite-horizon linear softmax REINFORCE for joint continuous utilities"
MODEL_FAMILY = "weighted_power_continuous_range_certified_task_v3"
LEARNER_REVISION = "hierarchical-dimension-consistent-prior-v2"
SCHEMA_VERSION = 2
OBJECTIVE_REVISION = "certified-continuous-outer-quality-selectivity-operation-proxy-v2"
INITIAL_WEIGHTS = np.array([0., .2, .25, .4, .05, .15, .1, 0.])


def _certifier_identity():
    """Bind learned rewards to the exact classifier and proof helper source."""
    from .joint_certified_membership import METHOD
    names=("joint_certified_membership.py","joint_continuous_dual.py","iod_lp.py","joint_evaluation.py")
    directory=Path(__file__).parent;digest=hashlib.sha256();files={}
    for name in names:
        body=(directory/name).read_bytes()
        files[name]=hashlib.sha256(body).hexdigest()
        digest.update(name.encode());digest.update(body)
    return {"algorithm_revision":METHOD,"source_sha256":digest.hexdigest(),"source_files":files}


def _integer(value, name, minimum=0, maximum=None):
    try:
        valid = (not isinstance(value, (bool, np.bool_)) and np.isfinite(value)
                 and int(value) == value and value >= minimum
                 and (maximum is None or value <= maximum))
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an integer in [{minimum},{maximum if maximum is not None else 'infinity'}]")
    return int(value)


def _training_config(episodes, training_seed, train_d, horizon, epsilon):
    train_d=_integer(train_d,"train_d",2)
    dimensions=sorted(set([max(2,train_d//2),train_d,min(256,train_d*2),min(256,train_d*4)]))
    return {"episodes": _integer(episodes, "episodes", 1),
        "training_seed": _integer(training_seed, "training_seed", 0),
        "d": train_d,"training_dimensions":dimensions,
        "dimension_schedule":"deterministic round-robin over recorded full raw dimensions",
        "dimension_transfer_validation_status":"not_established_by_training",
        "adaptive_horizon_max": _integer(horizon, "horizon", 1, 14),
        "adaptive_horizon_schedule":"fixed configured horizon; range answer charged separately",
        "learner_revision": LEARNER_REVISION,
        "range_questions": 1, "total_question_cap": 15,
        "catalog_items": 32, "heldout_items": 32, "query_pool_size": 24,
        "acquisition_items": 256, "acquisition_scope": "bounded raw-catalog pool; approximate near-best acquisition",
        "ensemble_size": 4, "fit_steps": 20, "ensemble_steps": 3,
        "learner_regularization": .1, "learner_semantic_strength": .25,
        "likelihood_temperature": 100., "acquisition_temperature": "learner_calibrated",
        "prior_weight_logit_std": 1.,
        "prior_power_logit_std": 1., "prior_power_global_std": 1.,
        "distribution": "mixed", "power_parameterization": "continuous within user-elicited range; no power dictionary",
        "initialization": "one elicited common power range plus literal volunteered ordinal/curvature paragraph; no exact parameters",
        "preference_parser_profile": "joint_literal_preferences_v1",
        "weight_error_weight": .35, "power_error_weight": .35, "utility_error_weight": .15,
        "point_regret_weight": .15, "spill_weight": .5, "coverage_shortfall_weight": 2.,
        "returned_fraction_weight":.15,"false_positive_fraction_weight":.25,
        "certificate_operation_cost_weight":.02,
        "certificate_max_lp_candidates":8,"certificate_anchor_count":3,"certificate_time_limit_seconds":60.,
        "certificate_scope":"continuous_range_feedback_outer",
        "terminal_catalog":"actual queried training catalog with its observed pair indices",
        "terminal_classifier":"actual certified_joint_membership; empirical union is diagnostic only",
        "certifier_identity":_certifier_identity(),
        "step_shaping_scope":"offline hidden training labels for parameter/function improvement only",
        "runtime_reward_scope":"deterministic LP-call/candidate operation proxy; not measured online or GPU latency",
        "question_cost": .001, "learning_rate": .1, "discount": 1., "gradient_norm_clip": 5.,
        "epsilon": float(epsilon), "objective_revision": OBJECTIVE_REVISION,
        "remaining_budget_denominator": 15,
        "training_catalog_seed_offset": 100000, "training_user_seed_offset": 200000,
        "heldout_catalog_seed_offset": 400000}


def _config(episodes, training_seed, train_d, horizon, epsilon):
    if isinstance(epsilon,(bool,np.bool_)) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    return _training_config(episodes, training_seed, train_d, horizon, epsilon)


def validate_joint_checkpoint(payload, expected_config=None):
    if not isinstance(payload, dict):
        raise ValueError("Joint RL checkpoint must be a JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("model_family") != MODEL_FAMILY:
        raise ValueError("Checkpoint is not for joint continuous weight-and-power learning; retrain")
    if payload.get("algorithm") != ALGORITHM or payload.get("feature_names") != FEATURE_NAMES:
        raise ValueError("A compatible trained REINFORCE checkpoint is required")
    weights = np.asarray(payload.get("weights"), dtype=float)
    if weights.shape != (len(FEATURE_NAMES),) or not np.isfinite(weights).all():
        raise ValueError("Joint question-policy weights must be finite and match the feature schema")
    config = payload.get("training_config")
    if not isinstance(config, dict):
        raise ValueError("Joint RL checkpoint has no training configuration")
    if config.get("learner_revision") != LEARNER_REVISION:
        raise ValueError("Joint RL checkpoint learner revision differs; retrain with the dimension-consistent prior")
    try:
        canonical = _config(config["episodes"], config["training_seed"], config["d"],
                            config["adaptive_horizon_max"], config["epsilon"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Malformed joint RL training configuration") from exc
    if canonical != config or (expected_config is not None and canonical != expected_config):
        raise ValueError("Joint RL checkpoint training configuration differs; use a new checkpoint path")
    if payload.get("evaluation_parameters_used") is not False:
        raise ValueError("Checkpoint must declare that evaluation parameters were not used")
    if payload.get("trained_update_count") != canonical["episodes"]:
        raise ValueError("Joint policy has not recorded every required REINFORCE update")
    log = payload.get("training_log")
    if not isinstance(log, list) or len(log) != canonical["episodes"]:
        raise ValueError("Joint policy is missing its episode history")
    for entry in log:
        if (not isinstance(entry, dict) or entry.get("range_questions") != 1
                or not 1 <= entry.get("adaptive_questions", 0) <= canonical["adaptive_horizon_max"]
                or entry.get("questions_total") != 1 + entry.get("adaptive_questions", 0)
                or entry["questions_total"] > 15):
            raise ValueError("Joint RL history violates the range-plus-comparison question budget")
        terminal=entry.get("terminal_metrics",{})
        if (entry.get("dimension") not in canonical["training_dimensions"]
                or terminal.get("membership_scope")!=canonical["certificate_scope"]
                or terminal.get("objective_revision")!=OBJECTIVE_REVISION
                or terminal.get("feedback_observations")!=entry["adaptive_questions"]):
            raise ValueError("Joint RL history does not score the actual certified task with observed answers")
    return weights.copy()


class JointQuestionPolicy:
    """A trained categorical policy with final authority over the question pair."""

    def __init__(self, checkpoint, seed=0):
        self.rng = np.random.default_rng(_integer(seed, "seed", 0))
        self.metadata = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        self.weights = validate_joint_checkpoint(self.metadata)
        self.is_trained = True
        self.mode = "reinforce"

    def choose(self, features, stochastic=False):
        features = np.asarray(features, dtype=float)
        if (features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES)
                or len(features) == 0 or not np.isfinite(features).all()):
            raise ValueError("Question features must be a nonempty finite matrix with the joint policy schema")
        logits = features @ self.weights
        probability = np.exp(logits - logits.max()); probability /= probability.sum()
        index = int(self.rng.choice(len(features), p=probability)) if stochastic else int(np.argmax(logits))
        score_gradient = features[index] - probability @ features
        return index, score_gradient, probability


def _raw_values(catalog):
    values = np.asarray(catalog.X if hasattr(catalog, "X") else catalog, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("Question acquisition requires a raw catalog matrix with at least two items")
    return values


def propose_joint_pairs(catalog, learner, asked, rng, pool_size=32, *, return_scores=False,
                        acquisition_items=256):
    """Bounded candidate acquisition; neither catalog truth nor oracle labels enter."""
    pool_size = _integer(pool_size, "pool_size", 1)
    acquisition_items = _integer(acquisition_items, "acquisition_items", 2)
    X = _raw_values(catalog); n = len(X)
    probes = np.sort(rng.choice(n, size=min(acquisition_items, n), replace=False))
    scores = np.asarray(learner.predict(X[probes]), dtype=float)
    if scores.shape != (len(probes),) or not np.isfinite(scores).all():
        raise ValueError("The joint learner produced invalid acquisition-pool scores")
    anchors = probes[np.argsort(scores, kind="stable")[-min(12, len(probes)):]]
    # Both point and ensemble acquisition are bounded by acquisition_items.
    # Full-catalog utilities are reserved for final ranking/membership.
    ensemble_scores = np.asarray(learner.predict_particles(X[probes]), dtype=float)
    if ensemble_scores.ndim != 2 or ensemble_scores.shape[1] != len(probes) or not np.isfinite(ensemble_scores).all():
        raise ValueError("The joint ensemble produced invalid probe predictions")
    if len(ensemble_scores):
        anchors = np.unique(np.r_[anchors, probes[np.argmax(ensemble_scores, axis=1)]])
    asked = {tuple(sorted(pair)) for pair in asked}
    candidates = set()
    for _ in range(pool_size * 12):
        i = int(rng.choice(anchors)) if rng.random() < .75 else int(rng.choice(probes))
        j = int(rng.choice(probes))
        pair = tuple(sorted((i, j)))
        if i != j and pair not in asked:
            candidates.add(pair)
        if len(candidates) >= pool_size:
            break
    if not candidates:
        for index, i in enumerate(probes):
            for j in probes[index + 1:]:
                i, j = int(i), int(j)
                if (i, j) not in asked:
                    candidates.add((i, j)); break
            if candidates:
                break
    pairs = sorted(candidates)
    cache = {"indices": probes, "point_scores": scores, "n_catalog": n,
             "scope": "bounded_catalog_pool", "maximum_items": acquisition_items}
    return (pairs, cache) if return_scores else pairs


def joint_question_features(catalog, learner, pairs, remaining_fraction, *, point_scores=None):
    """Dimension-normalized features from learned weights AND continuous powers."""
    if not np.isfinite(remaining_fraction) or not 0 <= remaining_fraction <= 1:
        raise ValueError("remaining_fraction must be in [0,1]")
    if len(pairs) == 0:
        return np.empty((0, len(FEATURE_NAMES)))
    X = _raw_values(catalog); n, d = X.shape
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0) or np.any(pairs >= n) or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError("Pairs must contain two distinct valid catalog indices")
    rows = np.asarray(X[pairs.ravel()], dtype=float)
    if not np.isfinite(rows).all():
        raise ValueError("Acquisition records must contain finite values")
    ensemble = np.asarray(learner.predict_particles(rows), dtype=float)
    if (ensemble.ndim != 2 or ensemble.shape[1] != 2 * len(pairs) or len(ensemble) < 1
            or not np.isfinite(ensemble).all()):
        raise ValueError("Continuous ensemble predictions must cover every candidate pair")
    gaps = ensemble[:, 0::2] - ensemble[:, 1::2]
    mean = expit(float(getattr(learner, "temperature", 100.)) * gaps).mean(axis=0)
    entropy = -xlogy(mean, mean) - xlogy(1 - mean, 1 - mean)
    spread = gaps.std(axis=0); spread /= spread.max() + 1e-12
    distance = np.linalg.norm(rows[0::2] - rows[1::2], axis=1) / np.sqrt(d)
    distance /= distance.max() + 1e-12
    if point_scores is None:
        indices = np.unique(pairs.ravel())
        scores = np.asarray(learner.predict(X[indices]), dtype=float)
    elif isinstance(point_scores, dict):
        indices = np.asarray(point_scores.get("indices"))
        scores = np.asarray(point_scores.get("point_scores"), dtype=float)
        if point_scores.get("n_catalog") != n or point_scores.get("scope") != "bounded_catalog_pool":
            raise ValueError("Acquisition score cache belongs to a different catalog or scope")
    else:
        # Explicit complete scores are accepted for small controlled callers,
        # but the main acquisition routine never computes this n-vector.
        indices = np.arange(n)
        scores = np.asarray(point_scores, dtype=float)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or scores.shape != indices.shape
            or len(np.unique(indices)) != len(indices) or not np.isfinite(scores).all()
            or np.any(indices < 0) or np.any(indices >= n)):
        raise ValueError("Point-score cache must contain finite unique catalog-indexed values")
    score_map = {int(index): float(value) for index, value in zip(indices, scores)}
    if not set(pairs.ravel()).issubset(score_map):
        raise ValueError("Point-score cache does not contain every candidate pair")
    near = np.array([max(score_map[int(i)], score_map[int(j)]) for i, j in pairs])
    near = (near - scores.min()) / max(float(np.ptp(scores)), 1e-12)
    balance = 1 - np.minimum(np.abs(gaps.mean(axis=0)) / (gaps.std(axis=0) + 1e-8), 5) / 5
    result = np.column_stack([np.ones(len(pairs)), entropy / np.log(2), 4 * mean * (1 - mean),
                              spread, distance, near, balance, spread * remaining_fraction])
    if not np.isfinite(result).all():
        raise ValueError("Question features became nonfinite")
    return result


def reward_to_go(rewards, terminal_reward, discount=1.):
    rewards = np.asarray(rewards, dtype=float)
    if rewards.ndim != 1 or not len(rewards) or not np.isfinite(rewards).all():
        raise ValueError("A finite nonempty reward trajectory is required")
    if not np.isfinite(terminal_reward) or not np.isfinite(discount) or not 0 <= discount <= 1:
        raise ValueError("Terminal reward and discount must be finite; discount must be in [0,1]")
    result = np.empty_like(rewards); value = float(terminal_reward)
    for index in range(len(rewards) - 1, -1, -1):
        value = float(rewards[index]) + discount * value; result[index] = value
    if not np.isfinite(result).all():
        raise ValueError("Reward-to-go became nonfinite")
    return result


def reinforce_gradient(score_gradients, returns, baseline=0., discount=1.):
    score_gradients, returns = np.asarray(score_gradients, dtype=float), np.asarray(returns, dtype=float)
    if (score_gradients.ndim != 2 or len(score_gradients) == 0
            or returns.shape != (len(score_gradients),) or not np.isfinite(score_gradients).all()
            or not np.isfinite(returns).all() or not np.isfinite(baseline)
            or not np.isfinite(discount) or not 0 <= discount <= 1):
        raise ValueError("REINFORCE requires one finite score vector and return per action")
    result = np.sum(score_gradients * ((discount ** np.arange(len(returns))) * (returns - baseline))[:, None], axis=0)
    if not np.isfinite(result).all():
        raise ValueError("REINFORCE gradient became nonfinite")
    return result


def _true_scores(X, truth):
    return np.power(np.asarray(X, dtype=float), np.asarray(truth["powers"], dtype=float)) @ np.asarray(truth["weights"], dtype=float)


def _parameter_metrics(learner, truth, X, true_scores):
    weights, powers = np.asarray(learner.weights), np.asarray(learner.powers)
    weight_error = .5 * float(np.sum(np.abs(weights - truth["weights"])))
    power_error = float(np.sqrt(np.mean((np.log(powers) - np.log(truth["powers"])) ** 2)))
    predictions = np.asarray(learner.predict(X), dtype=float)
    utility_error = float(np.sqrt(np.mean((predictions - true_scores) ** 2)))
    return {"weight_total_variation": weight_error, "power_log_rmse": power_error,
            "heldout_utility_rmse": utility_error}


def _terminal_metrics(learner, X, true_scores, epsilon, *, observed_history=None,
                      parsed_preferences=None, attribute_names=None, config=None):
    """Score the actual conservative classifier; labels enter only afterward.

    The numerical certificate receives raw item facts, observed answers and
    fitted predictions. Hidden training utilities are used only to score the
    returned mask after classification. They never repair its membership.
    """
    from .joint_certified_membership import certified_joint_membership
    estimated = np.asarray(learner.predict(X), dtype=float)
    ensemble = np.asarray(learner.predict_particles(X), dtype=float)
    all_scores = np.vstack([estimated, ensemble])
    empirical = np.any((1 + epsilon) * all_scores >= np.max(all_scores, axis=1, keepdims=True) - 1e-12, axis=0)
    config={} if config is None else config
    observed_history=[] if observed_history is None else observed_history
    candidates=int(config.get("certificate_max_lp_candidates",8));anchors=int(config.get("certificate_anchor_count",3))
    certificate=certified_joint_membership(X,learner.power_range,epsilon,observed_history,
        empirical_selected=empirical,point_scores=estimated,parsed_preferences=parsed_preferences,
        attribute_names=attribute_names,max_lp_candidates=candidates,anchor_count=anchors,
        time_limit_seconds=float(config.get("certificate_time_limit_seconds",60.)))
    selected=np.asarray(certificate["selected"])
    if selected.shape!=(len(X),) or selected.dtype.kind!="b":
        raise RuntimeError("Training certificate returned a malformed membership mask")
    optimum = float(np.max(true_scores)); gold = (1 + epsilon) * true_scores >= optimum - 1e-12
    missing = int(np.sum(gold & ~selected))
    extras = selected & ~gold
    spill = max(0., float(np.max(optimum - (1 + epsilon) * true_scores[extras]))) if extras.any() else 0.
    point_regret = max(0., float((optimum - true_scores[int(np.argmax(estimated))]) / max(optimum, 1e-15)))
    lp_calls=int(certificate.get("lp_calls",0));checked=int(certificate.get("candidates_checked",0))
    operation_proxy=(lp_calls+checked)/max(1,1+candidates*(anchors+1))
    return {"point_regret": point_regret, "normalized_spill_diagnostic": spill / max(optimum, 1e-15),
            "coverage_shortfall": missing / max(1, int(np.sum(gold))), "false_negatives": missing,
            "selected_count": int(selected.sum()), "target_count": int(gold.sum()),
            "realized_alpha_if_coverage_valid": spill if missing == 0 else None,
            "membership_scope":certificate.get("membership_scope",certificate.get("scope")),
            "membership_certified":bool(certificate.get("membership_certified",certificate.get("certified",False))),
            "objective_revision":OBJECTIVE_REVISION,"feedback_observations":len(observed_history),
            "returned_fraction":float(selected.mean()),"false_positive_fraction":float(extras.mean()),
            "precision":float(np.sum(selected&gold)/max(1,int(selected.sum()))),
            "trivial_full_catalog":bool(selected.all()),
            "certificate_lp_calls":lp_calls,"certificate_candidates_checked":checked,
            "certificate_operation_proxy":float(operation_proxy),
            "certificate_fallback_reason":certificate.get("certificate_fallback_reason"),
            "certificate_unresolved_count":int(certificate.get("unresolved_count",0)),
            "certificate_time_exhausted":bool(certificate.get("time_exhausted",False)),
            "certificate_candidate_cap":candidates,"certificate_anchor_cap":anchors,
            "empirical_diagnostic_selected_count":int(empirical.sum()),
            "empirical_diagnostic_false_negatives":int(np.sum(gold&~empirical)),
            "cost_scope":"Reproducible operation proxy; wall-clock certificate/LLM costs are measured during evaluation"}


def train_joint_policy(output, episodes=48, training_seed=2026, train_d=12, horizon=14, *, epsilon=.05):
    """Train once on disjoint users; ``horizon`` counts adaptive comparisons.

    One user-provided power-range answer is charged separately in every episode.
    The online total is therefore at most 1 + horizon <= 15. Training labels may
    inspect synthetic hidden parameters, but the policy feature functions never
    receive those parameters. The LLM is frozen and is not trained here.
    """
    from .joint_data import (attribute_names, draw_joint_matrix, make_joint_truth,
                             preference_paragraph, simulate_range_answer)
    from .joint_learner import JointUtilityLearner
    from .joint_language import parse_power_range, parse_user_preferences, apply_user_preferences

    config = _config(episodes, training_seed, train_d, horizon, epsilon)
    rng = np.random.default_rng(np.random.SeedSequence([config["training_seed"], 7701]))
    policy_weights = INITIAL_WEIGHTS.copy(); running_baseline = 0.; history = []
    for episode in range(config["episodes"]):
        dimension=config["training_dimensions"][episode%len(config["training_dimensions"])]
        catalog_seed = config["training_catalog_seed_offset"] + config["training_seed"] + episode
        user_seed = config["training_user_seed_offset"] + config["training_seed"] + episode
        heldout_seed = config["heldout_catalog_seed_offset"] + config["training_seed"] + episode
        X = draw_joint_matrix(config["catalog_items"], dimension, catalog_seed, distribution=config["distribution"])
        heldout = draw_joint_matrix(config["heldout_items"], dimension, heldout_seed, distribution=config["distribution"])
        truth = make_joint_truth(dimension, user_seed)
        range_answer = simulate_range_answer(truth)
        observed_range = tuple(map(float, parse_power_range(range_answer["text"])))
        learner = JointUtilityLearner(dimension, power_range=observed_range,
            seed=300000 + config["training_seed"] + episode, ensemble_size=config["ensemble_size"],
            fit_steps=config["fit_steps"], ensemble_steps=config["ensemble_steps"],
            regularization=config["learner_regularization"], semantic_strength=config["learner_semantic_strength"],
            temperature=config["likelihood_temperature"],
            prior={"weight_logit_std":config["prior_weight_logit_std"],
                   "power_logit_std":config["prior_power_logit_std"],
                   "power_global_std":config["prior_power_global_std"]})
        if getattr(learner, "learner_revision", None) != LEARNER_REVISION:
            raise RuntimeError("Joint REINFORCE must train on the corrected dimension-consistent learner revision")
        names = attribute_names(dimension)
        paragraph = preference_paragraph(truth, names)
        parsed = parse_user_preferences(paragraph["text"], paragraph["schema"], backend="template")
        applied_preferences = apply_user_preferences(learner, parsed, names)
        learner.fit()
        oracle_scores, heldout_scores = _true_scores(X, truth), _true_scores(heldout, truth)
        asked, score_gradients, rewards, observed_history = set(), [], [], []
        adaptive_budget = config["adaptive_horizon_max"]
        initial_metrics = _parameter_metrics(learner, truth, heldout, heldout_scores)
        for step in range(adaptive_budget):
            pairs, scores = propose_joint_pairs(X, learner, asked, rng, config["query_pool_size"], return_scores=True)
            if not pairs:
                break
            features = joint_question_features(X, learner, pairs,
                (adaptive_budget - step) / config["remaining_budget_denominator"], point_scores=scores)
            logits = features @ policy_weights
            probability = np.exp(logits - logits.max()); probability /= probability.sum()
            index = int(rng.choice(len(pairs), p=probability)); i, j = pairs[index]
            score_gradient = features[index] - probability @ features
            before = _parameter_metrics(learner, truth, heldout, heldout_scores)
            # Only this single simulated comparison is supplied to the learner.
            choice=1 if oracle_scores[i] >= oracle_scores[j] else -1
            learner.observe(X[i], X[j], choice)
            observed_history.append({"pair":[int(i),int(j)],"choice":int(choice)})
            asked.add((i, j))
            after = _parameter_metrics(learner, truth, heldout, heldout_scores)
            reward = (config["weight_error_weight"] * (before["weight_total_variation"] - after["weight_total_variation"])
                + config["power_error_weight"] * (before["power_log_rmse"] - after["power_log_rmse"])
                + config["utility_error_weight"] * (before["heldout_utility_rmse"] - after["heldout_utility_rmse"])
                - config["question_cost"])
            rewards.append(float(reward)); score_gradients.append(score_gradient)
        if not rewards:
            raise RuntimeError("Joint REINFORCE training produced no adaptive questions")
        terminal = _terminal_metrics(learner, X, oracle_scores, epsilon, observed_history=observed_history,
            parsed_preferences=parsed,attribute_names=names,config=config)
        terminal_reward = -(config["point_regret_weight"] * terminal["point_regret"]
            + config["spill_weight"] * terminal["normalized_spill_diagnostic"]
            + config["coverage_shortfall_weight"] * terminal["coverage_shortfall"]
            + config["returned_fraction_weight"] * terminal["returned_fraction"]
            + config["false_positive_fraction_weight"] * terminal["false_positive_fraction"]
            + config["certificate_operation_cost_weight"] * terminal["certificate_operation_proxy"])
        returns = reward_to_go(rewards, terminal_reward, config["discount"])
        baseline_previous = running_baseline
        gradient = reinforce_gradient(score_gradients, returns, baseline_previous, config["discount"])
        norm = float(np.linalg.norm(gradient))
        if norm > config["gradient_norm_clip"]:
            gradient *= config["gradient_norm_clip"] / norm
        policy_weights += config["learning_rate"] * gradient
        if not np.isfinite(policy_weights).all():
            raise RuntimeError("Joint REINFORCE policy update became nonfinite")
        running_baseline = .9 * running_baseline + .1 * float(returns.mean())
        history.append({"episode": episode,"dimension":dimension, "catalog_seed": catalog_seed, "user_seed": user_seed,
            "heldout_catalog_seed": heldout_seed, "range_questions": 1,
            "observed_power_range": list(observed_range), "adaptive_questions": len(rewards),
            "initial_preference_text": paragraph["text"], "initial_preference_schema": paragraph["schema"],
            "initial_preferences_applied": applied_preferences,
            "questions_total": 1 + len(rewards), "rewards": rewards, "terminal_reward": terminal_reward,
            "returns": returns.tolist(), "baseline_previous": baseline_previous,
            "baseline_updated": running_baseline, "gradient_norm_before_clip": norm,
            "gradient": gradient.tolist(), "initial_metrics": initial_metrics,
            "final_metrics": _parameter_metrics(learner, truth, heldout, heldout_scores),
            "terminal_metrics": terminal})
    payload = {"schema_version": SCHEMA_VERSION, "algorithm": ALGORITHM, "model_family": MODEL_FAMILY,
        "feature_names": FEATURE_NAMES, "weights": policy_weights.tolist(), "training_config": config,
        "training_log": history, "trained_update_count": config["episodes"],
        "evaluation_parameters_used": False, "critic": "none; prior-episode scalar baseline only",
        "language_model_training": "none", "required_online_rl": True,
        "claim": "A trained question selector; benefits must be measured on held-out users"}
    validate_joint_checkpoint(payload, expected_config=config)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return output


def ensure_joint_policy(path, episodes=48, training_seed=2026, train_d=12, horizon=14, *, epsilon=.05):
    path = Path(path); expected = _config(episodes, training_seed, train_d, horizon, epsilon)
    if path.is_file():
        validate_joint_checkpoint(json.loads(path.read_text(encoding="utf-8")), expected)
        return path
    return train_joint_policy(path, episodes, training_seed, train_d, horizon, epsilon=epsilon)


def verify_evaluation_seed(seed, training_config, *, user_seed=None):
    """Reject an evaluation catalog/user whose seed overlaps offline training."""
    seed = _integer(seed, "seed", 0)
    user_seed = seed + 1009 if user_seed is None else _integer(user_seed, "user_seed", 0)
    count = int(training_config["episodes"]); origin = int(training_config["training_seed"])
    for actual, offset, label in ((seed, training_config["training_catalog_seed_offset"], "catalog"),
                                  (user_seed, training_config["training_user_seed_offset"], "user"),
                                  (seed, training_config["heldout_catalog_seed_offset"], "held-out reward catalog")):
        if origin + offset <= actual < origin + offset + count:
            raise ValueError(f"Evaluation {label} overlaps a policy training stream; choose a held-out seed")

