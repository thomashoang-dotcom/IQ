"""Coverage-safe outer membership for unknown continuous weights and powers.

This is a conservative classifier, not a finite-ensemble approximation. For a
truthful comparison a >= b, each true weight vector satisfies w @ U >= 0,
where U_i=max_m(a_i**m-b_i**m) over that attribute's elicited interval. These
necessary weight constraints retain the true model without fixing its powers.

For a candidate p and a real catalog anchor q, let
L_i=min_m(q_i**m-(1+epsilon)*p_i**m). If a certified LP lower bound on min_w
w @ L is strictly positive, q defeats p for every feasible true model and p
can safely be excluded. A feasible weight may not correspond to a common
power vector satisfying every comparison, so this relaxation can remain broad.
The bounded tightening stage reconstructs Lagrange bounds while restoring the
same continuous attribute power across the target and every comparison. Its
scalar exponential sums are enclosed over the complete allowed interval;
optional sampled LPs only propose multipliers, never membership decisions.
Unresolved cases are retained. It never promises a small returned set or alpha.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse

from .iod_lp import linprog
from .joint_evaluation import certified_range_envelope
from .joint_continuous_dual import shared_power_dual_bound, search_dual

SCOPE = "continuous_range_feedback_outer"
METHOD = "analytic_extrema_weight_duals_and_continuous_shared_power_lagrangian_certificates"
_CUT_GUARD = 1e-10
_EXCLUSION_GUARD = 1e-9


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def continuous_power_difference_bounds(a, b, coefficient, power_range):
    """Analytic extrema of a**m-coefficient*b**m, with outward rounding guard.

    The only interior stationary point is
    log(coefficient*log(b)/log(a))/(log(a)-log(b)). Endpoints plus this point
    exhaust the extrema. Zero, one, equal coordinates and constant intervals
    are handled without taking log(0). Intervals may be per-attribute arrays.
    """
    if isinstance(coefficient, (bool, np.bool_)) or not np.isscalar(coefficient):
        raise ValueError("coefficient must be a positive finite scalar")
    coefficient = float(coefficient)
    if not np.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("coefficient must be a positive finite scalar")
    if not isinstance(power_range, (tuple, list, np.ndarray)) or len(power_range) != 2:
        raise ValueError("power_range must contain positive lower and upper bounds")
    try:
        a, b, lower, upper = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
            np.asarray(power_range[0], dtype=float), np.asarray(power_range[1], dtype=float))
    except (TypeError, ValueError):
        raise ValueError("power bounds and coordinates must broadcast") from None
    if (not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a < 0) or np.any(a > 1)
            or np.any(b < 0) or np.any(b > 1) or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower <= 0) or np.any(upper < lower)):
        raise ValueError("coordinates must lie in [0,1] and power intervals must be positive and ordered")
    first = np.power(a, lower) - coefficient * np.power(b, lower)
    last = np.power(a, upper) - coefficient * np.power(b, upper)
    minimum, maximum = np.asarray(np.minimum(first, last)).copy(), np.asarray(np.maximum(first, last)).copy()
    interior = (a > 0) & (a < 1) & (b > 0) & (b < 1) & (a != b)
    if np.any(interior):
        log_a, log_b = np.log(a[interior]), np.log(b[interior])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            critical = (np.log(coefficient) + np.log(-log_b) - np.log(-log_a)) / (log_a - log_b)
        inside = np.isfinite(critical) & (critical >= lower[interior]) & (critical <= upper[interior])
        if np.any(inside):
            selected_a, selected_b = a[interior], b[interior]
            value = (np.power(selected_a[inside], critical[inside])
                     - coefficient * np.power(selected_b[inside], critical[inside]))
            candidate_min, candidate_max = minimum[interior].copy(), maximum[interior].copy()
            candidate_min[inside] = np.minimum(candidate_min[inside], value)
            candidate_max[inside] = np.maximum(candidate_max[inside], value)
            minimum[interior], maximum[interior] = candidate_min, candidate_max
    # These are conservative numerical certificates. The guard absorbs power,
    # logarithm and stationary-point rounding, and is independent of truth.
    guard = (1. + coefficient) * (1e-12 + 64. * np.finfo(float).eps)
    return minimum - guard, maximum + guard


def _history(history, n):
    if not isinstance(history, (tuple, list)):
        raise ValueError("history must be a list of observed comparison records")
    result = []
    for entry in history:
        if not isinstance(entry, dict):
            raise ValueError("each history record must contain an observed pair and choice")
        pair = entry.get("pair", (entry.get("a"), entry.get("b")))
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError("each observed pair must contain two catalog indices")
        a, b = [_integer(value, "pair index") for value in pair]
        if a >= n or b >= n or a == b:
            raise ValueError("observed pair indices must be distinct and inside the catalog")
        choice = entry.get("choice")
        if isinstance(choice, (bool, np.bool_)) or not isinstance(choice, (int, np.integer)) or choice not in (-1, 0, 1):
            raise ValueError("observed choice must be -1, 0 or 1")
        result.append((a, b, int(choice)))
    return result


def _literal_evidence(parsed, names, d, bounds):
    lower, upper = np.full(d, bounds[0]), np.full(d, bounds[1])
    rows, rhs = [], []
    counts = {"mass_orders": 0, "mass_ratios": 0, "curvature": 0}
    if parsed is None:
        return rows, rhs, lower, upper, counts, None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("input"), str):
        raise ValueError("parsed_preferences requires original observed input text")
    if names is None or len(names) != d or len(set(names)) != d or any(not isinstance(name, str) for name in names):
        raise ValueError("attribute_names must contain d distinct literal names")
    schema = parsed.get("schema", list(names))
    if not isinstance(schema, (tuple, list)) or any(name not in names for name in schema):
        raise ValueError("observed preference schema must use catalog attribute names")
    from .joint_language import parse_user_preferences
    # Revalidate verbatim text independently. Soft learner priors and unconfirmed
    # language-model proposals are deliberately ignored as certification facts.
    confirmed = parse_user_preferences(parsed["input"], list(schema), backend="template")
    indices = {name: index for index, name in enumerate(names)}
    for entry in confirmed["constraints"]:
        if entry["kind"] == "attribute_mass_order":
            row = np.zeros(d)
            row[indices[entry["less"]]], row[indices[entry["more"]]] = 1., -1.
            rows.append(row); rhs.append(_CUT_GUARD); counts["mass_orders"] += 1
        elif entry["kind"] == "attribute_mass_ratio_interval":
            lo, hi = float(entry["lower"]), float(entry["upper"])
            for sign, ratio in ((1., hi), (-1., lo)):
                row = np.zeros(d)
                row[indices[entry["numerator"]]] += sign
                row[indices[entry["reference"]]] -= sign * ratio
                rows.append(row); rhs.append(_CUT_GUARD)
            counts["mass_ratios"] += 1
    for entry in confirmed["curvature"]:
        index = indices[entry["attribute"]]
        if entry["direction"] == "concave":
            upper[index] = min(upper[index], 1.)
        else:
            lower[index] = max(lower[index], 1.)
        counts["curvature"] += 1
    conflict = "literal_curvature_conflicts_with_range" if np.any(lower > upper) else None
    return rows, rhs, lower, upper, counts, conflict


def _dual_lower_bound(objective, A, rhs, result):
    """Return a reconstructed feasible dual bound, never a primal objective."""
    if not len(rhs):
        return float(np.min(objective)), _EXCLUSION_GUARD
    marginals = getattr(getattr(result, "ineqlin", None), "marginals", None)
    if marginals is None:
        return None
    y = np.asarray(marginals, dtype=float)
    if y.shape != rhs.shape or not np.isfinite(y).all():
        return None
    y = np.minimum(y, 0.)
    reduced = objective - np.asarray(A.T @ y).reshape(-1)
    bound = float(rhs @ y + np.min(reduced))
    max_A = float(np.max(np.abs(A.data))) if A.nnz else 0.
    magnitude = max(1., float(np.max(np.abs(objective))), float(np.abs(y).sum()) * max_A,
                    float(np.abs(rhs * y).sum()))
    guard = 1e-8 * magnitude
    return (bound, guard) if np.isfinite(bound) and np.isfinite(guard) else None


def certified_joint_membership(X, power_range, epsilon, history, *, empirical_selected=None,
        point_scores=None, batch_rows=64, max_lp_candidates=64, time_limit_seconds=15., anchor_count=4,
        parsed_preferences=None, attribute_names=None, coupled_candidates=8,
        coupled_intervals=32, coupled_search_points=9, coupled_search_dimension_limit=64):
    """Return a continuous-family outer answer using observed feedback only.

    Empirical predictions affect which proofs are attempted first, never whether
    an unchecked tuple is retained. Runtime/candidate limits may make the result
    broad. Inconsistent or unresolved feedback initialization falls back to the
    separately labeled range envelope and records that reason explicitly.
    """
    started = time.perf_counter()
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) < 1:
        raise ValueError("X must have nonempty (n,d) shape")
    n, d = X.shape
    bounds = np.asarray(power_range, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] <= 0 or bounds[1] < bounds[0]:
        raise ValueError("power_range must contain finite positive ordered bounds")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    epsilon = float(epsilon)
    batch_rows = _integer(batch_rows, "batch_rows", 1)
    max_lp_candidates = _integer(max_lp_candidates, "max_lp_candidates")
    anchor_count = _integer(anchor_count, "anchor_count", 1)
    coupled_candidates = _integer(coupled_candidates, "coupled_candidates")
    coupled_intervals = _integer(coupled_intervals, "coupled_intervals", 1)
    coupled_search_points = _integer(coupled_search_points, "coupled_search_points", 2)
    coupled_search_dimension_limit = _integer(coupled_search_dimension_limit, "coupled_search_dimension_limit")
    if isinstance(time_limit_seconds, (bool, np.bool_)) or not np.isscalar(time_limit_seconds) or not np.isfinite(time_limit_seconds) or time_limit_seconds < 0:
        raise ValueError("time_limit_seconds must be finite and nonnegative")
    observed = _history(history, n)
    if point_scores is not None:
        point_scores = np.asarray(point_scores, dtype=float)
        if point_scores.shape != (n,) or not np.isfinite(point_scores).all():
            raise ValueError("point_scores must contain n finite fitted scores")
    if empirical_selected is not None:
        empirical_selected = np.asarray(empirical_selected)
        if empirical_selected.shape != (n,) or empirical_selected.dtype.kind != "b":
            raise ValueError("empirical_selected must be a Boolean (n,) mask")
    # Bounded row access preserves memmap inputs and never copies an n*d table.
    envelope = certified_range_envelope(X, bounds, epsilon, batch_rows=batch_rows)
    selected = envelope["selected"].copy()
    statuses = np.where(selected, "retained_unchecked", "excluded_range_envelope").astype(object)
    initial_excluded = int((~selected).sum())
    deadline = started + float(time_limit_seconds)
    counters = {"candidates_checked": 0, "lp_calls": 0, "unresolved_count": 0,
                "simplex_excluded": 0, "feedback_dual_excluded": 0,
                "shared_power_dual_excluded": 0, "shared_power_bound_attempts": 0,
                "shared_power_search_lp_calls": 0, "anchor_tests": 0}
    examples = []
    rows, rhs, lower, upper, literal_counts, conflict = _literal_evidence(parsed_preferences, attribute_names, d, bounds)
    literal_A = sparse.csr_matrix(np.vstack(rows)) if rows else sparse.csr_matrix((0, d))
    feedback_winners, feedback_losers = [], []
    feedback_rows = 0
    feasibility_status = "not_required"
    anchor_indices = []

    def finish(reason=None, time_exhausted=False, uses_feedback=False):
        retained_all = bool(np.all(selected))
        result = {"selected": selected, "scope": SCOPE, "membership_scope": SCOPE,
            "membership_certified": True, "certified": True, "exact_membership": False,
            "certification_method": METHOD, "certificate_method": METHOD,
            "certificate_fallback_reason": reason, "uses_feedback": uses_feedback,
            "returns_all": retained_all, "retained_all": retained_all,
            "certified_excluded": int((~selected).sum()), "excluded_count": int((~selected).sum()),
            "range_envelope_excluded": initial_excluded,
            "range_envelope_set_size": int(envelope["selected"].sum()),
            "feedback_observations": len(observed), "feedback_constraint_rows": feedback_rows,
            "literal_evidence_counts": literal_counts, "literal_evidence_revalidated": parsed_preferences is not None,
            "feasibility_status": feasibility_status, "time_exhausted": bool(time_exhausted),
            "unverified_count": int(np.sum(statuses == "retained_unchecked")),
            "statuses": statuses.tolist(), "certificate_examples": examples,
            "anchor_indices": [int(index) for index in anchor_indices],
            "selectivity_status": "uninformative_full_catalog" if retained_all else "catalog_narrowed",
            "improvement_beyond_range_envelope": int((~selected).sum()) - initial_excluded,
            "shared_power_validation": {"method": "complete_interval_Taylor_enclosure_of_reconstructed_Lagrangian_dual",
                "intervals": coupled_intervals, "candidate_budget": coupled_candidates,
                "search_points": coupled_search_points, "search_dimension_limit": coupled_search_dimension_limit,
                "search_enabled_for_dimension": d <= coupled_search_dimension_limit,
                "search_mesh_is_model_restriction": False,
                "proof_scope": "entire_catalog_with_individual_continuous_powers; unchecked_candidates_retained"},
            "power_range": bounds.tolist(), "seconds": time.perf_counter() - started,
            "assumptions": "Normalized benefit attributes; nonnegative simplex weights; true continuous powers in elicited range; any used comparison or literal preference statement is truthful.",
            "limitation": "Weight relaxations and continuously verified shared-power Lagrange bounds use bounded real-anchor tests; they do not establish exact joint membership or informative narrowing at high dimension.",
            **counters}
        if empirical_selected is not None:
            result.update(empirical_set_size=int(empirical_selected.sum()),
                empirical_added_back=int(np.sum(selected & ~empirical_selected)),
                empirical_excluded_by_certificate=int(np.sum(empirical_selected & ~selected)))
        if reason is not None:
            result["fallback_scope"] = "certified_range_simplex_envelope_ignoring_feedback"
            result["certificate_method"] = "range_envelope_fallback"
            result["certification_method"] = "range_envelope_fallback"
        return result

    if conflict:
        feasibility_status = "literal_evidence_inconsistent"
        return finish(conflict)
    if time.perf_counter() >= deadline:
        return finish("certification_deadline_before_feedback", time_exhausted=True)
    for a, b, choice in observed:
        first, second = np.asarray(X[a], dtype=float), np.asarray(X[b], dtype=float)
        directions = ((first, second), (second, first)) if choice == 0 else ((first, second),) if choice == 1 else ((second, first),)
        for winner, loser in directions:
            _, maximum = continuous_power_difference_bounds(winner, loser, 1., (lower, upper))
            rows.append(-maximum); rhs.append(_CUT_GUARD); feedback_rows += 1
            feedback_winners.append(winner); feedback_losers.append(loser)
    A = sparse.csr_matrix(np.vstack(rows)) if rows else sparse.csr_matrix((0, d))
    rhs = np.asarray(rhs, dtype=float)
    feedback_winners = np.asarray(feedback_winners, dtype=float).reshape(-1, d)
    feedback_losers = np.asarray(feedback_losers, dtype=float).reshape(-1, d)
    equality = sparse.csr_matrix(np.ones((1, d)))
    if len(rhs):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return finish("certification_deadline_before_feasibility", time_exhausted=True)
        counters["lp_calls"] += 1
        try:
            feasible = linprog(np.zeros(d), A_ub=A, b_ub=rhs, A_eq=equality, b_eq=[1.], bounds=(0., None),
                method="highs", options={"time_limit": max(1e-4, remaining)})
        except (RuntimeError, ValueError, MemoryError):
            feasibility_status = "solver_error"
            counters["unresolved_count"] += 1
            return finish("feedback_feasibility_solver_error")
        if not feasible.success or feasible.x is None:
            infeasible = getattr(feasible, "status", None) == 2
            feasibility_status = "infeasible" if infeasible else "unresolved"
            counters["unresolved_count"] += int(not infeasible)
            return finish("feedback_weight_region_infeasible" if infeasible else "feedback_feasibility_unresolved",
                time_exhausted=getattr(feasible, "status", None) == 1)
        witness = np.asarray(feasible.x)
        if (witness.shape != (d,) or not np.isfinite(witness).all() or np.any(witness < -1e-7)
                or abs(witness.sum() - 1.) > 1e-7 or np.max(A @ witness - rhs) > 1e-7):
            feasibility_status = "unverified_solver_witness"
            counters["unresolved_count"] += 1
            return finish("feedback_feasibility_unverified")
        feasibility_status = "necessary_weight_region_nonempty"
    uses_feedback = bool(len(rhs) or literal_counts["curvature"])
    if point_scores is None:
        point_scores = np.empty(n)
        for start in range(0, n, batch_rows):
            block = np.asarray(X[start:start + batch_rows], dtype=float)
            point_scores[start:start + len(block)] = np.mean(block, axis=1)
    anchor_indices = np.argsort(-point_scores, kind="stable")[:min(n, anchor_count)]
    anchors = [(int(index), np.asarray(X[int(index)], dtype=float)) for index in anchor_indices]
    ordered = np.argsort(point_scores, kind="stable")
    if empirical_selected is not None:
        # First try to prove exclusions among the empirical omissions. Their
        # empirical membership never supplies an exclusion certificate itself.
        ordered = np.r_[ordered[~empirical_selected[ordered]], ordered[empirical_selected[ordered]]]
    checked = set()

    def exclude(index, anchor, kind, bound, guard, dual=None):
        selected[index] = False
        statuses[index] = kind
        if kind == "excluded_feedback_dual_certificate":
            counters["feedback_dual_excluded"] += 1
        elif kind == "excluded_shared_power_dual_certificate":
            counters["shared_power_dual_excluded"] += 1
        else:
            counters["simplex_excluded"] += 1
        if len(examples) < 128:
            examples.append({"candidate": int(index), "anchor": int(anchor), "type": kind,
                             "certified_lower_bound": float(bound), "rounding_guard": float(guard)})
            if dual is not None:
                examples[-1]["dual_multipliers"] = np.minimum(np.asarray(dual, dtype=float), 0.).tolist()

    # Attempt a bounded number of feedback LPs before scanning the whole catalog
    # for cheap simplex proofs; large scans cannot consume the entire LP budget.
    if len(rhs):
        for index in ordered:
            index = int(index)
            if not selected[index]:
                continue
            if len(checked) >= max_lp_candidates:
                break
            if time.perf_counter() >= deadline:
                return finish(time_exhausted=True, uses_feedback=uses_feedback)
            checked.add(index); counters["candidates_checked"] += 1
            statuses[index] = "retained_after_bounded_checks"
            for anchor_index, anchor in anchors:
                if index == anchor_index:
                    continue
                counters["anchor_tests"] += 1
                objective, _ = continuous_power_difference_bounds(anchor, X[index], 1. + epsilon, (lower, upper))
                simple_bound = float(np.min(objective))
                if simple_bound > _EXCLUSION_GUARD:
                    exclude(index, anchor_index, "excluded_simplex_anchor_certificate", simple_bound, _EXCLUSION_GUARD)
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return finish(time_exhausted=True, uses_feedback=uses_feedback)
                counters["lp_calls"] += 1
                try:
                    solved = linprog(objective, A_ub=A, b_ub=rhs, A_eq=equality, b_eq=[1.], bounds=(0., None),
                        method="highs", options={"time_limit": max(1e-4, remaining)})
                except (RuntimeError, ValueError, MemoryError):
                    counters["unresolved_count"] += 1
                    statuses[index] = "retained_solver_error"
                    continue
                certificate = _dual_lower_bound(objective, A, rhs, solved)
                if certificate is not None and certificate[0] > max(_EXCLUSION_GUARD, certificate[1]):
                    exclude(index, anchor_index, "excluded_feedback_dual_certificate", *certificate,
                            dual=getattr(getattr(solved, "ineqlin", None), "marginals", None))
                    break
                if (len(checked) <= coupled_candidates and len(feedback_winners)
                        and time.perf_counter() < deadline):
                    # Reuse the root LP's dual, but restore each attribute's
                    # common power across all answers before validating it.
                    marginals = getattr(getattr(solved, "ineqlin", None), "marginals", None)
                    counters["shared_power_bound_attempts"] += 1
                    coupled = shared_power_dual_bound(anchor, X[index], 1. + epsilon,
                        feedback_winners, feedback_losers, lower, upper, literal_A, rhs, marginals,
                        intervals=coupled_intervals, deadline=deadline)
                    if coupled is not None and coupled[0] > max(_EXCLUSION_GUARD, coupled[1]):
                        exclude(index, anchor_index, "excluded_shared_power_dual_certificate", *coupled, dual=marginals)
                        break
                    # The bounded mesh proposes only multipliers. No mesh
                    # objective/feasibility result can itself exclude a tuple.
                    if d <= coupled_search_dimension_limit and time.perf_counter() < deadline:
                        counters["lp_calls"] += 1
                        counters["shared_power_search_lp_calls"] += 1
                        marginals = search_dual(anchor, X[index], 1. + epsilon,
                            feedback_winners, feedback_losers, lower, upper, literal_A, rhs, linprog,
                            points=coupled_search_points, deadline=deadline)
                        counters["shared_power_bound_attempts"] += 1
                        coupled = shared_power_dual_bound(anchor, X[index], 1. + epsilon,
                            feedback_winners, feedback_losers, lower, upper, literal_A, rhs, marginals,
                            intervals=coupled_intervals, deadline=deadline)
                        if coupled is not None and coupled[0] > max(_EXCLUSION_GUARD, coupled[1]):
                            exclude(index, anchor_index, "excluded_shared_power_dual_certificate", *coupled, dual=marginals)
                            break
                if not solved.success:
                    counters["unresolved_count"] += 1
                    statuses[index] = "retained_unresolved_solver"
    # Blocked analytic extrema give inexpensive additional safe exclusions.
    for anchor_index, anchor in anchors:
        for start in range(0, n, batch_rows):
            if time.perf_counter() >= deadline:
                return finish(time_exhausted=True, uses_feedback=uses_feedback)
            indices = np.arange(start, min(n, start + batch_rows))
            indices = indices[selected[indices] & (indices != anchor_index)]
            if not len(indices):
                continue
            objective, _ = continuous_power_difference_bounds(anchor[None, :], X[indices], 1. + epsilon, (lower, upper))
            lower_bounds = np.min(objective, axis=1)
            for index, bound in zip(indices[lower_bounds > _EXCLUSION_GUARD], lower_bounds[lower_bounds > _EXCLUSION_GUARD]):
                exclude(int(index), anchor_index, "excluded_simplex_anchor_certificate", bound, _EXCLUSION_GUARD)
    return finish(uses_feedback=uses_feedback)
