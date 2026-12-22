"""One ranking-aware question scorer for observed IQ and AMPLe score scenarios.

A scenario is one plausible, already fitted scoring rule, represented only by
its scores on the observed catalog. Treat the scenarios as equally likely. A
query's predicted response is first, second, or tied, using the benchmark's
noiseless comparison convention. The scorer measures how much that response
would reveal about the identity of the top item and membership in the top-k.
"""

from __future__ import annotations

import numbers

import numpy as np


TIE_TOLERANCE = 1e-12


def _entropy(probabilities: np.ndarray, axis: int) -> np.ndarray:
    logs = np.zeros_like(probabilities, dtype=float)
    np.log2(probabilities, out=logs, where=probabilities > 0)
    return -np.sum(probabilities * logs, axis=axis)


def _conditional_probabilities(
    responses: np.ndarray, counts: np.ndarray, targets: np.ndarray,
) -> np.ndarray:
    joint_counts = responses @ targets
    denominators = counts[..., None]
    return np.divide(
        joint_counts, denominators, out=np.zeros_like(joint_counts), where=denominators > 0,
    )


def _information_scores(
    pairs: np.ndarray, scenarios: np.ndarray, top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Use the benchmark's stable ranking for items with equal estimated scores.
    ranked = np.argsort(-scenarios, axis=1, kind="stable")[:, :top_k]
    n_scenarios = len(scenarios)

    with np.errstate(over="ignore"):
        margins = scenarios[:, pairs[:, 0]] - scenarios[:, pairs[:, 1]]
    signs = (margins > TIE_TOLERANCE).astype(np.int8) - (margins < -TIE_TOLERANCE)
    responses = (signs.T[:, None, :] == np.arange(-1, 2)[None, :, None]).astype(float)
    counts = responses.sum(axis=2)
    response_probabilities = counts / n_scenarios
    information = np.zeros(len(pairs), dtype=float)
    terms = 0

    champions, champion_indices = np.unique(ranked[:, 0], return_inverse=True)
    if len(champions) > 1:
        champion_targets = np.eye(len(champions))[champion_indices]
        prior = _entropy(champion_targets.mean(axis=0), axis=0)
        conditioned = _conditional_probabilities(responses, counts, champion_targets)
        remaining = (_entropy(conditioned, axis=2) * response_probabilities).sum(axis=1)
        information += np.clip(1.0 - remaining / prior, 0.0, 1.0)
        terms += 1

    # Only items seen in at least one scenario's top-k can contribute. Items
    # always present have zero entropy and can also be omitted. Dividing total
    # membership information by total prior entropy gives uncertain items
    # weight without diluting the objective with the rest of the catalog.
    contenders, contender_indices = np.unique(ranked, return_inverse=True)
    membership = np.zeros((n_scenarios, len(contenders)), dtype=float)
    membership[np.arange(n_scenarios)[:, None], contender_indices.reshape(ranked.shape)] = 1.0
    frequency = membership.mean(axis=0)
    uncertain = (frequency > 0) & (frequency < 1)
    if np.any(uncertain):
        frequency = frequency[uncertain]
        prior = _entropy(np.stack((frequency, 1.0 - frequency)), axis=0).sum()
        conditioned = _conditional_probabilities(responses, counts, membership[:, uncertain])
        per_answer = _entropy(np.stack((conditioned, 1.0 - conditioned)), axis=0).sum(axis=2)
        remaining = (per_answer * response_probabilities).sum(axis=1)
        information += np.clip(1.0 - remaining / prior, 0.0, 1.0)
        terms += 1

    if terms:
        information /= terms
    return information, _entropy(response_probabilities, axis=1)


def rank_information_choice(
    X: np.ndarray,
    pairs: np.ndarray,
    scenario_scores: np.ndarray,
    estimated_scores: np.ndarray,
    *,
    top_k: int = 10,
) -> tuple[int, float]:
    """Return the index and normalized decision information of the best pair.

    If both objectives are uncertain, take the mean of normalized mutual
    information about the top-one identity and the uncertain top-k inclusion
    indicators. Break ties by response entropy, then the point estimate's
    mean pair score, then unordered row IDs. The latter rules also select a
    question when the supplied scenarios agree on the full ranking task.
    """
    catalog = np.asarray(X)
    candidates = np.asarray(pairs)
    scenarios = np.asarray(scenario_scores, dtype=float)
    point_scores = np.asarray(estimated_scores, dtype=float)
    if catalog.ndim != 2 or min(catalog.shape) < 1:
        raise ValueError("X must have nonempty (n_items, n_features) shape")
    n_items = catalog.shape[0]
    if (candidates.ndim != 2 or candidates.shape[1] != 2 or not len(candidates)
            or candidates.dtype.kind not in "iu" or np.any(candidates < 0)
            or np.any(candidates >= n_items) or np.any(candidates[:, 0] == candidates[:, 1])):
        raise ValueError("Each candidate pair must contain two distinct valid catalog indices")
    if (scenarios.ndim != 2 or scenarios.shape[1] != n_items or not len(scenarios)
            or not np.isfinite(scenarios).all()):
        raise ValueError("Scenario scores must be finite and cover the observed catalog")
    if point_scores.shape != (n_items,) or not np.isfinite(point_scores).all():
        raise ValueError("Estimated scores must be finite and cover the observed catalog")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, numbers.Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    information, entropy = _information_scores(candidates, scenarios, min(int(top_k), n_items))
    pair_relevance = 0.5 * point_scores[candidates[:, 0]] + 0.5 * point_scores[candidates[:, 1]]
    first = np.minimum(candidates[:, 0], candidates[:, 1])
    second = np.maximum(candidates[:, 0], candidates[:, 1])
    # Round information quantities only in tie-breaking, so exact partitions
    # represented in different response orders do not pick a different pair.
    ordering = np.lexsort((second, first, -pair_relevance, -entropy.round(12), -information.round(12)))
    chosen = int(ordering[0])
    return chosen, float(information[chosen])


def rank_policy_self_test() -> dict[str, bool]:
    """Small fixtures for the posterior decision objective and shared interface."""
    catalog = np.arange(6, dtype=float).reshape(-1, 1)
    scenarios = np.array([
        [1.0, 0.6, 0.9, 0.2, 0.4, 0.1],
        [1.0, 0.6, 0.9, 0.2, 0.1, 0.4],
        [0.6, 1.0, 0.2, 0.9, 0.4, 0.1],
        [0.6, 1.0, 0.2, 0.9, 0.1, 0.4],
    ])
    pairs = np.array([[4, 5], [2, 3]])
    scores, entropy = _information_scores(pairs, scenarios, top_k=2)
    assert np.allclose(entropy, [1, 1]) and np.allclose(scores, [0, 1])
    assert rank_information_choice(catalog, pairs, scenarios, scenarios.mean(axis=0), top_k=2) == (1, 1.0)
    assert rank_information_choice(catalog, pairs[:, ::-1], scenarios, scenarios.mean(axis=0), top_k=2) == (1, 1.0)

    three_responses = np.array([
        [1.0, 0.5, 0.5, 0.2, 0.3, 0.1],
        [0.5, 1.0, 0.5, 0.2, 0.2 + 1e-13, 0.1],
        [0.5, 0.5, 1.0, 0.3, 0.2, 0.1],
    ])
    chosen, score = rank_information_choice(
        catalog, np.array([[3, 4], [3, 5]]), three_responses, three_responses.mean(axis=0), top_k=1,
    )
    assert chosen == 0 and abs(score - 1.0) < 1e-12

    consensus = np.array([[1.0, 0.9, 0.8, 0.7, 0.1, 0.2], [1.0, 0.9, 0.8, 0.7, 0.2, 0.1]])
    assert rank_information_choice(catalog, pairs, consensus, consensus.mean(axis=0), top_k=2) == (0, 0.0)
    assert rank_information_choice(catalog, pairs, consensus[:1], np.ones(6), top_k=20) == (1, 0.0)
    assert rank_information_choice(catalog, pairs, scenarios, scenarios.mean(axis=0), top_k=6) == (1, 1.0)

    return {
        "decision_information_beats_pure_response_entropy": True,
        "reversing_display_order_preserves_scores": True,
        "ties_are_a_predicted_response": True,
        "ranking_consensus_has_a_deterministic_fallback": True,
        "top_one_remains_informative_when_top_k_covers_every_item": True,
    }
