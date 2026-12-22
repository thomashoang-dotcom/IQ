"""AMPLe vol-mo for a shared rental catalog.

The linear model, modified Bayesian target, uniform proposal, volume query
criterion and sampled MAP estimator follow Oh et al. (2025), Section 4, and
ml-postech/AMPLe main.py at 0cad341f6a9e77063ef451c27732bf5c1534c797.
This adapter uses NumPy float64 log-space likelihoods and seeded RNG streams.
It queries each pair at most once, over either a fixed shared menu or the
catalog comparison's bounded adaptive proposer. Its learned utility remains
linear in both protocols. The optional ranking policy uses posterior sample
rankings to choose questions and shares its objective with IQ.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from time import perf_counter
from types import SimpleNamespace
from typing import Callable

import numpy as np


AMPLE_COMMIT = "0cad341f6a9e77063ef451c27732bf5c1534c797"
AMPLE_PAPER = "https://aclanthology.org/2025.acl-long.1590/"
AMPLE_SOURCE = f"https://github.com/ml-postech/AMPLe/blob/{AMPLE_COMMIT}/main.py"
PROPOSAL_CAP = 32
PROBE_CAP = 256


@dataclass(frozen=True)
class AmpLeConfig:
    """Reference sampling budget and declared gamma for the rental benchmark."""

    samples: int = 1000
    burnin: int = 50_000
    thin: int = 10
    gamma: float = 0.2

    def __post_init__(self) -> None:
        for name, minimum in [("samples", 1), ("burnin", 0), ("thin", 1)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer at least {minimum}")
        if not 0.0 < self.gamma < 0.5:
            raise ValueError("vol-mo requires 0 < gamma < 0.5")

    @classmethod
    def quick(cls) -> AmpLeConfig:
        """Smaller development budget, separate from the reference results."""
        return cls(samples=128, burnin=256, thin=2)


def _log_likelihood(weights: np.ndarray, signed_diffs: np.ndarray, gamma: float) -> np.ndarray:
    """Equation 4 at beta=infinity. Every row is oriented toward the chosen item."""
    if signed_diffs.shape[0] == 0:
        return np.zeros(weights.shape[0], dtype=np.float64)
    margins = np.einsum("sd,qd->sq", weights, signed_diffs)
    agreements = np.count_nonzero(margins > 0, axis=1)
    disagreements = np.count_nonzero(margins < 0, axis=1)
    ties = signed_diffs.shape[0] - agreements - disagreements
    return agreements * np.log1p(-gamma) + disagreements * np.log(gamma) - ties * np.log(2.0)


def _acceptance_path(log_probs: np.ndarray, log_uniforms: np.ndarray, initial_log_prob: float) -> np.ndarray:
    """State after each independent uniform-proposal Metropolis transition."""
    path = np.empty(log_probs.size, dtype=np.intp)
    current_idx = -1
    current_log_prob = initial_log_prob
    for i, (proposed, log_uniform) in enumerate(zip(log_probs, log_uniforms)):
        if log_uniform < proposed - current_log_prob:
            current_idx, current_log_prob = i, proposed
        path[i] = current_idx
    return path


def _sample_posterior(
    signed_diffs: np.ndarray,
    init: np.ndarray,
    config: AmpLeConfig,
    propose_rng: np.random.Generator,
    accept_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    # Match the author's burn-in, thinning and trailing proposal count when
    # thin >= 2. At thin=1, keep the requested sample count as well.
    keep = config.burnin + config.thin * np.arange(config.samples)
    steps = max(config.burnin + config.thin * config.samples - 1, int(keep[-1]) + 1)
    proposals = propose_rng.dirichlet(np.ones(init.size), size=steps)
    log_probs = _log_likelihood(proposals, signed_diffs, config.gamma)
    init_log_prob = _log_likelihood(init[None, :], signed_diffs, config.gamma)[0]
    with np.errstate(divide="ignore"):
        log_uniforms = np.log(accept_rng.random(steps))
    path = _acceptance_path(log_probs, log_uniforms, init_log_prob)
    proposal_indices = path[keep]
    sampled_weights = proposals[proposal_indices]
    sampled_log_probs = log_probs[proposal_indices]
    sampled_weights[proposal_indices == -1] = init
    sampled_log_probs[proposal_indices == -1] = init_log_prob
    return sampled_weights, sampled_log_probs, float(np.count_nonzero(path == np.arange(steps)) / steps)


def _volume(samples: np.ndarray, differences: np.ndarray) -> np.ndarray:
    """Released volume scores, calculated in bounded batches of candidate pairs."""
    raw = np.empty(len(differences), dtype=np.float64)
    batch = 512
    for start in range(0, len(differences), batch):
        end = min(start + batch, len(differences))
        margins = np.einsum("sd,qd->sq", samples, differences[start:end])
        # Count in half-vote units so orientations and equally balanced pairs
        # tie exactly. Subtracting a float p from 1 can split a tie by an ulp.
        first = 2 * np.count_nonzero(margins > 0, axis=0) + np.count_nonzero(margins == 0, axis=0)
        raw[start:end] = np.minimum(first, 2 * len(samples) - first) / (2 * len(samples))
    # The paper's volume applies gamma + (1 - 2 gamma) * raw. The positive
    # affine transform has the same exact ordering and is applied for reporting.
    return raw


def run_ample(
    X: np.ndarray,
    pairs: np.ndarray | None,
    answer: Callable[[int, int], int],
    *,
    seed: int,
    questions: int = 15,
    config: AmpLeConfig | None = None,
    acquisition: str = "shared_pool",
    epsilon: float = 0.05,
    ensemble_size: int = 8,
    selector: str = "volume",
    rank_top_k: int = 10,
    acquisition_seed: int | None = None,
) -> dict:
    """Learn a linear utility with AMPLe's modified posterior.

    In bounded adaptive mode the common rental proposer receives only the
    observable catalog and AMPLe's current linear predictions. The default
    volume selector uses all posterior samples. The ranking selector uses the
    existing seeded subset to match the other learner's scenario count. Both
    selectors fit and report the same kind of sampled MAP utility. The
    empirical union is a separate catalog adapter without a coverage certificate.
    """
    started = perf_counter()
    X = np.asarray(X, dtype=np.float64)
    config = config if config is not None else AmpLeConfig()
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("X must be a finite feature matrix with at least two rows")
    if np.any(X < 0) or np.any(X > 1):
        raise ValueError("X must use the shared nonnegative [0,1] scale")
    if acquisition not in {"shared_pool", "bounded_adaptive"}:
        raise ValueError("acquisition must be shared_pool or bounded_adaptive")
    if selector not in {"volume", "rank_information"}:
        raise ValueError("selector must be volume or rank_information")
    if selector == "rank_information":
        if (isinstance(rank_top_k, (bool, np.bool_))
                or not isinstance(rank_top_k, (int, np.integer)) or rank_top_k < 1):
            raise ValueError("rank_top_k must be a positive integer")
        rank_top_k = int(rank_top_k)
        from rental_rank_policy import rank_information_choice
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if isinstance(ensemble_size, (bool, np.bool_)) or not isinstance(ensemble_size, (int, np.integer)) or ensemble_size < 1:
        raise ValueError("ensemble_size must be a positive integer")
    if isinstance(questions, (bool, np.bool_)) or not isinstance(questions, (int, np.integer)):
        raise ValueError("comparison budget must be an integer")
    if acquisition == "shared_pool":
        pairs = np.asarray(pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
            raise ValueError("pairs must be a two-column array of integer row indices")
        if np.any(pairs < 0) or np.any(pairs >= X.shape[0]) or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("each pair must contain two distinct valid catalog row indices")
        if len(np.unique(np.sort(pairs, axis=1), axis=0)) != len(pairs):
            raise ValueError("the shared pair pool must have no unordered duplicates")
        available_pairs = len(pairs)
        differences = X[pairs[:, 0]] - X[pairs[:, 1]]
        unused = np.ones(available_pairs, dtype=bool)
    else:
        if pairs is not None:
            raise ValueError("bounded_adaptive proposes its own pairs. Pass pairs=None.")
        from utility_compare.joint_policy import propose_joint_pairs

        available_pairs = len(X) * (len(X) - 1) // 2
        candidate_seed = seed + 17001 if acquisition_seed is None else acquisition_seed
        candidate_rng = np.random.default_rng(candidate_seed)
        asked: set[tuple[int, int]] = set()
    if not 0 <= questions <= available_pairs:
        raise ValueError("comparison budget must fit the available pairs")
    propose_rng, accept_rng, tie_rng, ensemble_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(4)
    ]
    signed_diffs = np.empty((questions, X.shape[1]), dtype=np.float64)
    known = 0
    history = []
    times = {"preparation_seconds": perf_counter() - started, "fit_seconds": 0.0,
             "acquisition_seconds": 0.0, "answer_seconds": 0.0, "scoring_seconds": 0.0}

    step_started = perf_counter()
    prior = np.full(X.shape[1], 1 / X.shape[1], dtype=np.float64)
    samples, _, prior_acceptance = _sample_posterior(signed_diffs[:0], prior, config, propose_rng, accept_rng)
    weights = samples.mean(axis=0)
    sample_count = min(ensemble_size, len(samples))
    sampled_indices = ensemble_rng.choice(len(samples), size=sample_count, replace=False)
    sampled_weights = samples[sampled_indices]
    times["fit_seconds"] += perf_counter() - step_started
    # Full-catalog scores and unions are deferred so audit exports do not
    # inflate the corresponding online recommendation checkpoint.
    checkpoint_weights = {0: weights}
    checkpoint_ensembles = {0: (sampled_indices, sampled_weights)}
    learner_elapsed = {0: perf_counter() - started}
    for turn in range(1, questions + 1):
        step_started = perf_counter()
        if acquisition == "shared_pool":
            candidate_ids = np.flatnonzero(unused)
            proposals = pairs[candidate_ids]
            candidate_differences = differences[candidate_ids]
            proposal_cap, probe_count = available_pairs, None
        else:
            learner = SimpleNamespace(
                predict=lambda features: features @ weights,
                predict_particles=lambda features: sampled_weights @ features.T,
            )
            proposed, probe_cache = propose_joint_pairs(
                X, learner, asked, candidate_rng, pool_size=PROPOSAL_CAP,
                return_scores=True, acquisition_items=PROBE_CAP,
            )
            if not proposed:
                break
            proposals = np.asarray(proposed, dtype=np.intp)
            candidate_differences = X[proposals[:, 0]] - X[proposals[:, 1]]
            proposal_cap, probe_count = PROPOSAL_CAP, len(probe_cache["indices"])
        if selector == "volume":
            volumes = _volume(samples, candidate_differences)
            tie_ids = np.flatnonzero(volumes == volumes.max())
            position = int(tie_rng.choice(tie_ids))
            acquisition_score = float(config.gamma + (1.0 - 2.0 * config.gamma) * volumes[position])
        else:
            position, acquisition_score = rank_information_choice(
                X, proposals, sampled_weights @ X.T, X @ weights, top_k=rank_top_k,
            )
        i, j = (int(index) for index in proposals[position])
        if acquisition == "shared_pool":
            unused[candidate_ids[position]] = False
        else:
            asked.add(tuple(sorted((i, j))))
        proposal_digest = hashlib.sha256(np.asarray(proposals, dtype="<i8").tobytes()).hexdigest()
        acquisition_seconds = perf_counter() - step_started
        times["acquisition_seconds"] += acquisition_seconds

        step_started = perf_counter()
        response = answer(i, j)
        answer_seconds = perf_counter() - step_started
        times["answer_seconds"] += answer_seconds
        if not isinstance(response, (int, np.integer)) or isinstance(response, (bool, np.bool_)) or response not in (-1, 0, 1):
            raise ValueError("comparison callback must return an integer in {-1,0,1}")
        response = int(response)
        # An abstention consumes a question and supplies a constant likelihood.
        if response:
            signed_diffs[known] = response * candidate_differences[position]
            known += 1

        step_started = perf_counter()
        # The released --init=previous uses the previous sample mean even when
        # the reported point estimate uses sampled MAP with random tie breaks.
        samples, likelihood, acceptance = _sample_posterior(
            signed_diffs[:known], samples.mean(axis=0), config, propose_rng, accept_rng
        )
        tied_map = np.flatnonzero(likelihood == likelihood.max())
        weights = samples[int(tie_rng.choice(tied_map))].copy()
        sampled_indices = ensemble_rng.choice(len(samples), size=sample_count, replace=False)
        sampled_weights = samples[sampled_indices]
        fit_seconds = perf_counter() - step_started
        times["fit_seconds"] += fit_seconds

        history.append({"round": turn, "i": i, "j": j, "answer": response,
                        "acquisition_score": acquisition_score, "selector": selector,
                        "proposal_count": len(proposals), "proposal_sha256": proposal_digest,
                        "proposal_cap": proposal_cap, "proposal_probe_count": probe_count,
                        "acquisition_seconds": acquisition_seconds, "fit_seconds": fit_seconds,
                        "answer_seconds": answer_seconds, "posterior_acceptance": acceptance})
        checkpoint_weights[turn] = weights
        checkpoint_ensembles[turn] = sampled_indices, sampled_weights
        learner_elapsed[turn] = perf_counter() - started - times["answer_seconds"]

    checkpoints = {}
    checkpoint_seconds = {}
    scoring_elapsed = {}
    for turn, point_weights in checkpoint_weights.items():
        step_started = perf_counter()
        checkpoints[turn] = X @ point_weights
        scoring_elapsed[turn] = perf_counter() - step_started
        checkpoint_seconds[turn] = learner_elapsed[turn] + scoring_elapsed[turn]
    completed = len(history)
    times["scoring_seconds"] = scoring_elapsed[completed]
    times["audit_scoring_seconds"] = sum(scoring_elapsed.values()) - scoring_elapsed[completed]
    union_checkpoints = {}
    union_seconds = {}
    for turn in sorted({min(14, completed), completed}):
        union_started = perf_counter()
        particle_scores = checkpoint_ensembles[turn][1] @ X.T
        if turn == completed:
            final_scenario_scores = particle_scores
            final_scenario_scoring_seconds = perf_counter() - union_started
        point_scores = checkpoints[turn]
        selected = (1. + epsilon) * point_scores >= point_scores.max() - 1e-12
        selected |= np.any((1. + epsilon) * particle_scores >= particle_scores.max(axis=1, keepdims=True) - 1e-12,
                           axis=0)
        union_checkpoints[turn] = np.flatnonzero(selected)
        union_seconds[turn] = perf_counter() - union_started
    return {"scores": checkpoints[completed], "scenario_scores": final_scenario_scores,
            "weights": weights, "powers": np.ones(X.shape[1]),
            "history": history, "checkpoints": checkpoints,
            "checkpoint_weights": checkpoint_weights,
            "empirical_union_set": union_checkpoints[completed], "empirical_union_checkpoints": union_checkpoints,
            "diagnostics": {"algorithm": ("AMPLe vol-mo linear weighted utility" if selector == "volume"
                                          else "AMPLe linear weighted utility with shared rank-information selection"),
                            "inference_beta": "inf", "selector": selector,
                            "rank_top_k": rank_top_k if selector == "rank_information" else None,
                            "rank_scenario_count": sample_count if selector == "rank_information" else None,
                            "source_commit": AMPLE_COMMIT, "source": AMPLE_SOURCE, "paper": AMPLE_PAPER,
                            "config": asdict(config), "pool_size": available_pairs if acquisition == "shared_pool" else None,
                            "acquisition": acquisition, "proposal_cap": available_pairs if acquisition == "shared_pool" else PROPOSAL_CAP,
                            "probe_cap": None if acquisition == "shared_pool" else PROBE_CAP,
                            "comparison_count": completed, "requested_comparison_count": questions,
                            "nonabstaining_comparisons": known, "prior_acceptance": prior_acceptance,
                            "checkpoint_seconds": checkpoint_seconds, "timing": times,
                            "checkpoint_scoring_seconds": scoring_elapsed,
                            "acquisition_seed": candidate_seed if acquisition == "bounded_adaptive" else None,
                            "online_seconds": checkpoint_seconds[completed],
                            "scenario_scoring_seconds": final_scenario_scoring_seconds,
                            "empirical_ensemble_size": sample_count,
                            "empirical_ensemble_sample_indices": {
                                turn: checkpoint_ensembles[turn][0].tolist() for turn in union_checkpoints},
                            "empirical_ensemble_seconds": union_seconds[completed],
                            "empirical_ensemble_online_seconds": checkpoint_seconds[completed] + union_seconds[completed],
                            "empirical_ensemble_checkpoint_seconds": {
                                turn: checkpoint_seconds[turn] + duration for turn, duration in union_seconds.items()},
                            "empirical_ensemble_scope": "MAP point plus a seeded subset of posterior samples, no coverage certificate"}}


def ample_self_test() -> dict[str, bool]:
    """Analytic posterior, acquisition and source-compatible transition fixtures."""
    gamma = 0.2
    midpoints = (np.arange(2000) + 0.5) / 2000
    profiles = np.column_stack([midpoints, 1 - midpoints])
    pair_difference = np.array([[1.0, -1.0]])
    posterior = np.exp(_log_likelihood(profiles, pair_difference, gamma))
    posterior /= posterior.sum()
    assert np.isclose(posterior[midpoints > 0.5].sum(), 0.8)
    assert np.isclose(posterior @ midpoints, 0.65)
    reversed_pair = np.concatenate([pair_difference, -pair_difference])
    assert np.allclose(np.exp(_log_likelihood(profiles, reversed_pair, gamma)), 0.16)
    assert np.isclose(np.exp(_log_likelihood(np.array([[0.5, 0.5]]), pair_difference, gamma))[0], 0.5)
    scores = _volume(profiles, np.array([[1.0, -1.0], [1.0, 0.0], [-1.0, 1.0]]))
    assert np.array_equal(scores, [0.5, 0.0, 0.5])
    asymmetric = np.repeat([[0.8, 0.2], [0.2, 0.8]], [3, 7], axis=0)
    assert np.array_equal(_volume(asymmetric, np.vstack((pair_difference, -pair_difference))), [0.3, 0.3])

    # A scalar implementation of the reference ratio transition with the same
    # proposals and uniforms must make the same decisions as the log-space port.
    candidate_likelihoods = np.array([0.8, 0.2, 0.5, 0.2, 0.8])
    draws = np.array([0.4, 0.6, 0.2, 0.3, 0.8])
    expected = []
    current_i, current_p = -1, 0.5
    for index, (proposal, draw) in enumerate(zip(candidate_likelihoods, draws)):
        if draw < min(1.0, proposal / current_p):
            current_i, current_p = index, proposal
        expected.append(current_i)
    assert np.array_equal(_acceptance_path(np.log(candidate_likelihoods), np.log(draws), np.log(0.5)), expected)

    config = AmpLeConfig(samples=200, burnin=500, thin=10, gamma=gamma)
    samples, _, acceptance = _sample_posterior(pair_difference, np.array([0.5, 0.5]), config,
                                               np.random.default_rng(91), np.random.default_rng(7))
    assert samples.shape == (config.samples, 2) and 0.0 < acceptance < 1.0
    assert abs(samples[:, 0].mean() - 0.65) < 0.07
    assert np.allclose(samples.sum(axis=1), 1)

    items = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.6]])
    pair_pool = np.array([[0, 1], [0, 2], [1, 2]])
    answers = {(0, 1): 1, (0, 2): 0, (1, 2): -1}
    first = run_ample(items, pair_pool, lambda i, j: answers[i, j], seed=600, questions=3, config=AmpLeConfig.quick())
    second = run_ample(items, pair_pool, lambda i, j: answers[i, j], seed=600, questions=3, config=AmpLeConfig.quick())
    assert list(first["checkpoints"]) == [0, 1, 2, 3]
    assert all(np.array_equal(first["checkpoints"][k], second["checkpoints"][k]) for k in first["checkpoints"])
    assert len({(p["i"], p["j"]) for p in first["history"]}) == 3
    assert first["diagnostics"]["nonabstaining_comparisons"] == 2
    assert np.isclose(first["weights"].sum(), 1)
    assert all(p["answer"] == answers[p["i"], p["j"]] for p in first["history"])

    catalog = np.random.default_rng(100).random((PROBE_CAP + 25, 3))
    utility = catalog @ np.array([0.2, 0.3, 0.5])
    def observed_answer(i, j):
        return int(np.sign(utility[i] - utility[j]))

    def adaptive_run():
        return run_ample(catalog, None, observed_answer, acquisition="bounded_adaptive",
                         seed=17, questions=15, config=AmpLeConfig.quick(), ensemble_size=8)

    adaptive = adaptive_run()
    repeat = adaptive_run()
    questions_asked = {(row["i"], row["j"]) for row in adaptive["history"]}
    assert len(questions_asked) == len(adaptive["history"]) == 15
    assert all(i < j for i, j in questions_asked)
    assert all(0 < row["proposal_count"] <= PROPOSAL_CAP and row["proposal_probe_count"] == PROBE_CAP
               for row in adaptive["history"])
    assert [row["proposal_sha256"] for row in adaptive["history"]] == [
        row["proposal_sha256"] for row in repeat["history"]]
    assert np.array_equal(adaptive["scores"], repeat["scores"])
    assert np.array_equal(adaptive["powers"], np.ones(catalog.shape[1]))
    assert set(adaptive["empirical_union_checkpoints"]) == {14, 15}
    for turn, union in adaptive["empirical_union_checkpoints"].items():
        point = adaptive["checkpoints"][turn]
        near = np.flatnonzero(1.05 * point >= point.max() - 1e-12)
        assert np.all(np.isin(near, union))

    ranked = run_ample(catalog, None, observed_answer, acquisition="bounded_adaptive",
                       seed=17, questions=4, config=AmpLeConfig.quick(), ensemble_size=4,
                       selector="rank_information", rank_top_k=5)
    assert ranked["diagnostics"]["rank_scenario_count"] == 4
    assert ranked["diagnostics"]["rank_top_k"] == 5
    assert len({(row["i"], row["j"]) for row in ranked["history"]}) == 4
    assert all(row["selector"] == "rank_information" and np.isfinite(row["acquisition_score"])
               for row in ranked["history"])
    np.testing.assert_allclose(ranked["scores"], catalog @ ranked["weights"])
    np.testing.assert_array_equal(ranked["powers"], np.ones(catalog.shape[1]))
    assert ranked["scenario_scores"].shape == (4, len(catalog))
    assert 0. <= ranked["diagnostics"]["scenario_scoring_seconds"] <= ranked["diagnostics"]["empirical_ensemble_seconds"]
    return {"analytic_posterior": True, "orientation": True, "volume": True, "reference_ratio_path": True,
            "sampling_budget": True, "seeded_checkpoints": True, "abstentions": True,
            "bounded_adaptive": True, "empirical_union": True, "rank_information": True}
