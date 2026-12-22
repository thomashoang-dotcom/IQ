"""Continuous shared-power validation of candidate Lagrange multipliers.

The LP mesh in ``search_dual`` proposes multipliers only. Its primal answer is
never a certificate or a learned utility. Every proposed dual is checked on
the complete continuous power interval by Taylor interval bounds. Thus the
certificate still covers individually varying continuous powers, including
powers between search points.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse


def exponential_sum_lower_bounds(values, coefficients, lower, upper, *, intervals=32,
                                 deadline=None, dimension_block=256):
    """Bound min_m sum_j c_j*x[j,i]**m for each attribute i.

    Every closed interval in a complete partition is enclosed using Taylor's
    theorem: f(c)-|f'(c)|r-0.5*sup|f''|*r**2. Powers remain continuous;
    endpoint evaluation or a local optimizer alone is never used as proof.
    Zero coordinates contribute identically zero for positive powers.
    """
    values = np.asarray(values, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    lower, upper = np.broadcast_arrays(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
    if (values.ndim != 2 or coefficients.shape != (values.shape[0],)
            or lower.shape != (values.shape[1],) or upper.shape != lower.shape
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
            or not np.isfinite(coefficients).all() or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower <= 0) or np.any(upper < lower)
            or isinstance(intervals, (bool, np.bool_)) or not isinstance(intervals, (int, np.integer))
            or intervals < 1):
        raise ValueError("invalid continuous exponential bound arguments")
    result = np.empty(values.shape[1])
    max_rounding_guard = 0.
    for start in range(0, values.shape[1], dimension_block):
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        stop = min(values.shape[1], start + dimension_block)
        x = values[:, start:stop]
        log_x = np.zeros_like(x)
        np.log(x, out=log_x, where=x > 0)
        low, high = lower[start:stop], upper[start:stop]
        radius = (high - low) / (2. * intervals)
        best = np.full(stop - start, np.inf)
        # This scale bounds each elementary term and its derivatives across
        # the whole range. Outward guards absorb arithmetic and log/pow error.
        scale = np.sum(np.abs(coefficients[:, None]) * (1. + np.abs(log_x) + log_x**2)
                       * np.power(x, low), axis=0)
        rounding = 1e-10 * np.maximum(1., scale)
        max_rounding_guard = max(max_rounding_guard, float(rounding.max(initial=0.)))
        for interval in range(intervals):
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            left = low + (high - low) * (interval / intervals)
            center = left + radius
            exp_center = np.power(x, center)
            f = np.sum(coefficients[:, None] * exp_center, axis=0)
            derivative = np.sum(coefficients[:, None] * exp_center * log_x, axis=0)
            second_bound = np.sum(np.abs(coefficients[:, None]) * np.power(x, left)
                                  * log_x**2, axis=0)
            enclosure = f - np.abs(derivative) * radius - .5 * second_bound * radius**2 - rounding
            best = np.minimum(best, enclosure)
        result[start:stop] = best
    return result, max_rounding_guard


def shared_power_dual_bound(anchor, candidate, coefficient, winners, losers,
                            lower, upper, literal_A, rhs, marginals, *, intervals=32,
                            deadline=None):
    """Reconstruct a valid simplex dual over the original continuous family.

    Constraint rows are literal mass rows followed by -comparison differences.
    For y<=0, any admissible (w,m) satisfies objective >= b@y +
    min_i min_m [f_i(m)-sum_t lambda_t*comparison_ti(m)-A_literal.T@y].
    The reconstructed dual uses arbitrary finite multipliers, not primal LP
    objectives, solver success, or hidden truth.
    """
    rhs = np.asarray(rhs, dtype=float)
    y = np.asarray(marginals, dtype=float) if marginals is not None else np.empty(0)
    if y.shape != rhs.shape or not np.isfinite(y).all():
        return None
    y = np.minimum(y, 0.)
    literal_count = literal_A.shape[0]
    feedback_y = y[literal_count:]
    if len(feedback_y) != len(winners) or len(winners) != len(losers):
        return None
    # lambda=-y for -difference<=rhs; subtract lambda*difference.
    values = np.vstack((np.asarray(anchor)[None, :], np.asarray(candidate)[None, :], winners, losers))
    coefficients = np.r_[1., -coefficient, feedback_y, -feedback_y]
    bounded = exponential_sum_lower_bounds(values, coefficients, lower, upper,
                                           intervals=intervals, deadline=deadline)
    if bounded is None:
        return None
    marginal_lower, interval_guard = bounded
    if literal_count:
        marginal_lower -= np.asarray(literal_A.T @ y[:literal_count]).reshape(-1)
    constant = float(rhs @ y)
    bound = constant + float(np.min(marginal_lower))
    magnitude = max(1., abs(constant), float(np.abs(rhs * y).sum()),
                    float(np.max(np.abs(marginal_lower))))
    if literal_count and literal_A.nnz:
        magnitude = max(magnitude, float(np.abs(y[:literal_count]).sum())
                        * float(np.max(np.abs(literal_A.data))))
    guard = 1e-8 * magnitude + interval_guard
    if not np.isfinite(bound) or not np.isfinite(guard):
        return None
    return bound, guard


def search_dual(anchor, candidate, coefficient, winners, losers, lower, upper,
                literal_A, rhs, solve, *, points=9, deadline=None):
    """Propose multipliers on a small mesh; continuous validation is mandatory.

    A mesh primal objective, its feasibility status or its sampled minimizer
    must never be used to remove a catalog item.
    """
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    d = len(anchor)
    mesh = lower[:, None] + (upper - lower)[:, None] * np.linspace(0., 1., points)[None, :]
    objective = (np.asarray(anchor)[:, None] ** mesh
                 - coefficient * np.asarray(candidate)[:, None] ** mesh).reshape(-1)
    rows = []
    if literal_A.shape[0]:
        rows.append(sparse.csr_matrix(np.repeat(literal_A.toarray(), points, axis=1)))
    if len(winners):
        differences = (np.asarray(winners)[:, :, None] ** mesh[None, :, :]
                       - np.asarray(losers)[:, :, None] ** mesh[None, :, :])
        rows.append(sparse.csr_matrix(-differences.reshape(len(winners), -1)))
    A = sparse.vstack(rows, format="csr") if rows else sparse.csr_matrix((0, d * points))
    remaining = float("inf") if deadline is None else deadline - time.perf_counter()
    if remaining <= 0:
        return None
    try:
        solved = solve(objective, A_ub=A, b_ub=rhs,
                       A_eq=sparse.csr_matrix(np.ones((1, d * points))), b_eq=[1.],
                       bounds=(0., None), method="highs",
                       options={} if deadline is None else {"time_limit": max(1e-4, remaining)})
    except (RuntimeError, ValueError, MemoryError):
        return None
    return getattr(getattr(solved, "ineqlin", None), "marginals", None)
