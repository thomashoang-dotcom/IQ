"""Offline attainability checks for rankings under linear utility.

This module consumes oracle scores and belongs only in evaluation. The fitted
learners and the preference oracle must never receive its outputs. A positive
margin establishes that at least one nonnegative normalized linear utility
strictly attains the target. It says nothing about what a learner can discover
from a limited transcript.
"""

from __future__ import annotations

import operator

import numpy as np
from scipy.optimize import linprog


_MARGIN_TOLERANCE = 1e-8
_SCORE_TOLERANCE = 1e-12
_SOLVER_OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def _integer_at_least(value, minimum: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if integer < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return integer


def _solve(A: np.ndarray, dimensions: int) -> tuple[np.ndarray | None, float | None, str | None]:
    size = A.shape[1]
    objective = np.zeros(size)
    objective[-1] = -1.0
    simplex = np.zeros((1, size))
    simplex[0, :dimensions] = 1.0
    bounds = [(0.0, 1.0)] * (size - 1) + [(-1.0, 1.0)]
    fit = linprog(
        objective,
        A_ub=A,
        b_ub=np.zeros(len(A)),
        A_eq=simplex,
        b_eq=[1.0],
        bounds=bounds,
        method="highs",
        options=_SOLVER_OPTIONS,
    )
    if not fit.success or fit.x is None or not np.isfinite(fit.x).all():
        return None, None, str(fit.message)
    weights = np.maximum(fit.x[:dimensions], 0.0)
    weights /= weights.sum()
    return weights, float(fit.x[-1]), None


def _checked_margin(
    certified_witness: float, optimal_margin: float, failures: list[str], label: str,
) -> float | None:
    if not np.isfinite(certified_witness) or abs(certified_witness - optimal_margin) > _MARGIN_TOLERANCE:
        failures.append(f"{label}: solver objective and witness margin disagree")
        return None
    return float(certified_witness)


def _top1_margin(
    X: np.ndarray, target: int, failures: list[str],
) -> float | None:
    d = X.shape[1]
    other = np.arange(len(X)) != target
    A = np.ones((len(X) - 1, d + 1))
    A[:, :d] = X[other] - X[target]
    weights, objective, error = _solve(A, d)
    if error is not None:
        failures.append(f"top1[{target}]: {error}")
        return None
    margin = X[target] @ weights - np.max(X[other] @ weights)
    return _checked_margin(margin, objective, failures, f"top1[{target}]")


def _top_k_margin(
    X: np.ndarray, target: np.ndarray, ordered: bool, failures: list[str],
) -> float | None:
    d = X.shape[1]
    # A single separating utility boundary adds O(n) rows. The alternative
    # pairwise formulation would require k * (n - k) rows.
    outside = np.ones(len(X), dtype=bool)
    outside[target] = False
    use_boundary = bool(np.any(outside))
    row_count = (len(X) if use_boundary else 0) + (len(target) - 1 if ordered else 0)
    A = np.zeros((row_count, d + 1 + use_boundary))
    index = 0
    if use_boundary:
        k = len(target)
        A[:k, :d] = -X[target]
        A[:k, -2:] = 1.0
        A[k:len(X), :d] = X[outside]
        A[k:len(X), -2] = -1.0
        index = len(X)
    if ordered:
        A[index:, :d] = X[target[1:]] - X[target[:-1]]
        A[index:, -1] = 1.0
    weights, objective, error = _solve(A, d)
    label = "top_k_order" if ordered else "top_k_set"
    if error is not None:
        failures.append(f"{label}: {error}")
        return None
    linear = X @ weights
    margin = linear[target].min() - linear[outside].max() if use_boundary else np.inf
    if ordered and len(target) > 1:
        within_margin = np.min(linear[target[:-1]] - linear[target[1:]])
        margin = min(margin, within_margin)
    return _checked_margin(margin, objective, failures, label)


def _strict(margin: float | None) -> bool | None:
    return None if margin is None else margin > _MARGIN_TOLERANCE


def _weak(margin: float | None) -> bool | None:
    return None if margin is None else margin >= -_MARGIN_TOLERANCE


def linear_attainability(X, oracle_scores, top_k=10, *, epsilon=.05, max_near_candidates=32) -> dict:
    """Check whether an oracle ranking is representable with linear benefit weights.

    The oracle uses the stable descending score order. "Weak" means a target
    can tie for first and does not imply that a deterministic tie break selects
    it. "Strict" requires a positive margin above numerical tolerance. Strict
    Top-k order additionally requires all adjacent oracle entries to separate.
    The epsilon-near first-place test stops at a verified strict witness or at
    `max_near_candidates`. A capped or failed search reports unknown rather than
    ruling out a witness. Margins are null for vacuous or failed comparisons.
    """
    X = np.asarray(X, dtype=float)
    scores = np.asarray(oracle_scores, dtype=float)
    if (X.ndim != 2 or min(X.shape) < 1 or not np.isfinite(X).all()
            or np.any((X < 0.0) | (X > 1.0))):
        raise ValueError("X must be a nonempty matrix of finite observed features in [0, 1]")
    if scores.shape != (len(X),) or not np.isfinite(scores).all() or np.any(scores < 0.0):
        raise ValueError("oracle_scores must contain one finite nonnegative score per row")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and nonnegative")
    k = min(_integer_at_least(top_k, 1, "top_k"), len(X))
    near_cap = _integer_at_least(max_near_candidates, 1, "max_near_candidates")
    top_order = np.argsort(-scores, kind="stable")
    first = int(top_order[0])
    near = top_order[scores[top_order] >= scores[first] / (1.0 + epsilon)
                     - _SCORE_TOLERANCE / (1.0 + epsilon)]
    failures: list[str] = []
    tested = 0
    first_margin = set_margin = order_margin = None
    if len(X) == 1:
        first_weak = first_strict = near_weak = near_strict = True
        near_index = first
        set_strict = order_strict = True
        near_status = "vacuous"
    else:
        first_margin = _top1_margin(X, first, failures)
        first_weak, first_strict = _weak(first_margin), _strict(first_margin)
        tested = 1
        near_strict = first_strict is True
        near_weak = first_weak is True
        near_index = first if near_strict else None
        near_unknown = first_margin is None
        if not near_strict:
            for candidate in near[1:near_cap]:
                index = int(candidate)
                margin = _top1_margin(X, index, failures)
                tested += 1
                near_unknown |= margin is None
                near_weak |= _weak(margin) is True
                if _strict(margin) is True:
                    near_index = index
                    near_strict = True
                    break
        if near_strict:
            near_status = "strict_witness"
        elif tested < len(near):
            near_status = "partial_limit"
            near_strict = None
            near_weak = True if near_weak else None
        elif near_unknown:
            near_status = "solver_failure"
            near_strict = None
            near_weak = True if near_weak else None
        else:
            near_status = "exhaustive"
        if k == 1:
            set_margin = order_margin = first_margin
            set_strict = order_strict = first_strict
        else:
            set_margin = _top_k_margin(X, top_order[:k], False, failures) if k < len(X) else None
            set_strict = _strict(set_margin) if k < len(X) else True
            order_margin = _top_k_margin(X, top_order[:k], True, failures)
            order_strict = _strict(order_margin)
    return {
        "status": "partial" if failures or near_status == "partial_limit" else "complete",
        "top_k": k,
        "exact_top1_index": first,
        "exact_top1_weak": first_weak,
        "exact_top1_strict": first_strict,
        "exact_top1_margin": first_margin,
        "epsilon_near_top1_weak": near_weak,
        "epsilon_near_top1_strict": near_strict,
        "epsilon_near_top1_strict_index": near_index,
        "epsilon_near_status": near_status,
        "epsilon_near_candidates": len(near),
        "epsilon_near_tested": tested,
        "exact_top_k_set_strict": set_strict,
        "exact_top_k_set_margin": set_margin,
        "exact_top_k_order_strict": order_strict,
        "exact_top_k_order_margin": order_margin,
        "lp_failures": failures,
    }
