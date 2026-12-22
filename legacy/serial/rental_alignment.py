"""Recommendation metrics and common certification for the rental comparison."""

from __future__ import annotations

import operator
from time import perf_counter

import numpy as np


TIE_TOLERANCE = 1e-12


def decision_metrics(scores, truth, epsilon=.05, top_k=10):
    """Apply the earlier ICDE rank order and true relative-regret hit rule."""
    predicted = np.asarray(scores, dtype=float)
    actual = np.asarray(truth, dtype=float)
    if (predicted.ndim != 1 or not predicted.size or actual.shape != predicted.shape
            or not np.isfinite(predicted).all() or not np.isfinite(actual).all()
            or np.any(actual < 0)):
        raise ValueError("Prediction and truth must cover the same finite catalog with nonnegative true utilities")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Epsilon must be finite and nonnegative")
    if isinstance(top_k, (bool, np.bool_)):
        raise ValueError("top_k must be a positive integer")
    try:
        top_k = operator.index(top_k)
    except TypeError as error:
        raise ValueError("top_k must be a positive integer") from error
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")

    ranking_started = perf_counter()
    ranked = np.argsort(-predicted, kind="stable")
    ranking_seconds = perf_counter() - ranking_started
    top1_index = int(ranked[0])
    optimum = float(actual.max())
    loss = max(0.0, optimum - float(actual[top1_index]))
    regret = loss / optimum if optimum > 0 else 0.0
    hit_threshold = float(epsilon / (1.0 + epsilon))
    return {
        "top1_index": top1_index,
        "point_relative_regret": regret,
        "point_near_optimal_hit": bool(regret <= hit_threshold + TIE_TOLERANCE),
        "point_hit_regret_threshold": hit_threshold,
        "ranking_seconds": ranking_seconds,
        "top_k": top_k,
        "top_k_indices": ranked[:top_k],
    }


def shared_certificate(
    X, names, pairs, answers, epsilon=.05, power_bounds=(.5, 1.5), *,
    time_limit_seconds=15.0, max_lp_candidates=64, anchor_count=4,
):
    """Certify with a common continuous family after truthful structured answers.

    The caller must restrict this diagnostic to truthful comparisons on the
    same normalized structured catalog used for evaluation. Each answer is
    signed in its displayed pair's order. The solver's uniform public guide and
    proof budgets apply equally to either transcript without any fitted scores.
    """
    from utility_compare.joint_certified_membership import certified_joint_membership

    values = np.asarray(X)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("X must have nonempty (n,d) shape")
    names = tuple(names)
    if (len(names) != values.shape[1] or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Attribute names must uniquely name each catalog column")

    pair_list = np.asarray(pairs)
    if pair_list.shape == (0,):
        pair_list = np.empty((0, 2), dtype=int)
    if (pair_list.ndim != 2 or pair_list.shape[1] != 2 or pair_list.dtype.kind not in "iu"
            or np.any(pair_list < 0) or np.any(pair_list >= len(values))
            or np.any(pair_list[:, 0] == pair_list[:, 1])):
        raise ValueError("Each observed pair must contain two distinct catalog indices")
    if len({tuple(sorted(pair)) for pair in pair_list.tolist()}) != len(pair_list):
        raise ValueError("The certificate transcript must not repeat a pair")
    answers = tuple(answers)
    if (len(answers) != len(pair_list)
            or any(isinstance(answer, (bool, np.bool_)) or not isinstance(answer, (int, np.integer))
                   or answer not in (-1, 0, 1) for answer in answers)):
        raise ValueError("Each observed pair needs a signed integer answer in {-1, 0, 1}")
    history = [{"pair": pair, "choice": int(answer)}
               for pair, answer in zip(pair_list.tolist(), answers, strict=True)]

    result = certified_joint_membership(
        values, power_bounds, epsilon, history, attribute_names=names,
        time_limit_seconds=time_limit_seconds, max_lp_candidates=max_lp_candidates,
        anchor_count=anchor_count,
    )
    membership = np.asarray(result["selected"])
    if membership.shape != (len(values),) or membership.dtype.kind != "b" or not result["membership_certified"]:
        raise ValueError("The common solver did not return a certified catalog mask")
    if result["time_exhausted"]:
        status = "time_limited_outer"
    elif result.get("certificate_fallback_reason"):
        status = "range_envelope_fallback"
    else:
        status = "completed_outer"
    return {**result, "status": status, "guide": "uniform_public_attribute_mean"}
