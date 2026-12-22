"""Paper-aligned AMPLe volume arm for the IQ v4 rental benchmark."""

from __future__ import annotations

from time import perf_counter
from typing import Callable

import numpy as np

from ample_baseline import AmpLeConfig, _sample_posterior, _volume, run_ample


AMPLE_METHOD = "AMPLe vol-mo (rental adapter)"
AMPLE_CHECKPOINTS = (14, 15)


def run_v4_ample(
    X: np.ndarray,
    answer: Callable[[int, int], int],
    *,
    seed: int,
    epsilon: float = 0.05,
    config: AmpLeConfig | None = None,
    sampling: str = "reference",
    acquisition_seed: int | None = None,
) -> dict:
    """Learn on the observed catalog only and export two cuts of one trajectory.

    AMPLe's native volume criterion acts on the common bounded adaptive
    rental proposer. The point decoder is sampled MAP. The empirical union
    uses the MAP and eight retained posterior draws. Its extra time is
    reported separately from the point output.
    """
    if sampling not in {"reference", "quick"}:
        raise ValueError("AMPLe sampling must be 'reference' or 'quick'")
    config = config if config is not None else (AmpLeConfig() if sampling == "reference" else AmpLeConfig.quick())
    result = run_ample(
        X, None, answer, seed=seed, questions=AMPLE_CHECKPOINTS[-1], config=config,
        acquisition="bounded_adaptive", epsilon=epsilon, ensemble_size=8,
        selector="volume", acquisition_seed=acquisition_seed,
    )
    history = result["history"]
    diagnostics = result["diagnostics"]
    diagnostics.update({
        "sampling_profile": (
            "reference" if config == AmpLeConfig() else "quick" if config == AmpLeConfig.quick() else "custom"
        ),
        "opening_preference_evidence": "unused_by_native_volume_arm",
        "empirical_union_certified": False,
        "proposal_rule": "IQ v4 bounded probes and anchors on method-visible scores",
    })
    checkpoints = {}
    for turn in AMPLE_CHECKPOINTS:
        if turn > len(history):
            continue
        scores = result["checkpoints"][turn]
        mask_started = perf_counter()
        empirical = np.zeros(len(scores), dtype=bool)
        empirical[result["empirical_union_checkpoints"][turn]] = True
        empirical_seconds = (diagnostics["empirical_ensemble_checkpoint_seconds"][turn]
                             - diagnostics["checkpoint_seconds"][turn] + perf_counter() - mask_started)
        checkpoints[turn] = {
            "method": AMPLE_METHOD,
            "status": "completed",
            "scores": scores,
            "weights": result["checkpoint_weights"][turn],
            "powers": result["powers"],
            "history": history[:turn],
            "comparisons": turn,
            "charged_turns": turn,
            "range_questions": 0,
            "online_seconds": diagnostics["checkpoint_seconds"][turn],
            "score_seconds": diagnostics["checkpoint_scoring_seconds"][turn],
            "empirical_selected": empirical,
            "empirical_seconds": empirical_seconds,
        }
    return {"method": AMPLE_METHOD, "checkpoints": checkpoints, "history": history,
            "diagnostics": diagnostics, "status": "completed" if len(history) == AMPLE_CHECKPOINTS[-1] else "incomplete"}


def validate_ample_replay() -> dict:
    """Check fifteen rounds with shared draws against the source equations.

    Direct probabilities follow the release's compute_probs, Target.likelihood,
    metropolis_hastings and volume score. Test the log-space NumPy port with
    identical draws rather than relying on unrelated Torch and NumPy RNGs.
    """
    from types import SimpleNamespace

    rng = np.random.default_rng(314159)
    config = AmpLeConfig(samples=48, burnin=96, thin=10)
    draws = config.burnin + config.thin * config.samples - 1
    catalog = rng.integers(0, 17, size=(18, 4)) / 16.
    pairs = np.array([(i, j) for i in range(len(catalog)) for j in range(i + 1, len(catalog))])
    signed_diffs = []
    known = np.empty((0, catalog.shape[1]))
    reference_init = np.full(catalog.shape[1], 1 / catalog.shape[1])
    port_init = reference_init.copy()

    def source_probability(weights):
        margins = weights @ known.T
        step = (margins > 0) + 0.5 * (margins == 0)
        return ((1. - 2. * config.gamma) * step + config.gamma).prod(axis=-1)

    for turn in range(16):
        # Simplex coordinates use dyadic fractions to make exact score ties
        # well-defined in both the direct and vectorized arithmetic.
        proposals = rng.multinomial(64, reference_init * 0 + 0.25, size=draws) / 64.
        uniforms = rng.random(draws)
        proposed_probabilities = source_probability(proposals)
        reference_path = []
        current, current_probability = reference_init, source_probability(reference_init)
        for proposal, probability, draw in zip(proposals, proposed_probabilities, uniforms):
            if draw < min(1., probability / current_probability):
                current, current_probability = proposal, probability
            reference_path.append((current, current_probability))
        kept = reference_path[config.burnin::config.thin]
        reference_samples = np.stack([row[0] for row in kept])
        direct_probabilities = np.array([row[1] for row in kept])
        samples, log_probabilities, _ = _sample_posterior(
            known, port_init, config,
            SimpleNamespace(dirichlet=lambda alpha, size: proposals),
            SimpleNamespace(random=lambda size: uniforms),
        )
        np.testing.assert_array_equal(samples, reference_samples)
        np.testing.assert_allclose(np.exp(log_probabilities), direct_probabilities, rtol=1e-12, atol=0)
        # Sequential probability products may differ by a few ULPs across
        # permutations with equal counts. Compare the mathematical tie set.
        reference_map = np.flatnonzero(np.isclose(direct_probabilities, direct_probabilities.max(), rtol=1e-12, atol=0))
        np.testing.assert_array_equal(np.flatnonzero(log_probabilities == log_probabilities.max()), reference_map)
        port_init, reference_init = samples.mean(axis=0), reference_samples.mean(axis=0)
        if turn == 15:
            break

        candidate_diffs = catalog[pairs[:, 0]] - catalog[pairs[:, 1]]
        margins = reference_samples @ candidate_diffs.T
        p_left = (margins > 0) + 0.5 * (margins == 0)
        p_right = (margins < 0) + 0.5 * (margins == 0)
        reference_volume = (1. - np.stack([p_left, p_right], axis=-1)).mean(axis=0).min(axis=-1)
        volume = _volume(samples, candidate_diffs)
        np.testing.assert_allclose(volume, reference_volume, rtol=1e-12, atol=0)
        tied = np.flatnonzero(reference_volume == reference_volume.max())
        np.testing.assert_array_equal(np.flatnonzero(volume == volume.max()), tied)
        selected = rng.choice(tied)
        response = 0 if turn == 4 else 1 if turn % 3 == 0 else -1
        if response:
            signed_diffs.append(response * candidate_diffs[selected])
            known = np.stack(signed_diffs)
        pairs = np.delete(pairs, selected, axis=0)

    return {"status": "passed", "rounds": 15, "chain_updates_including_prior": 16,
            "retained_draws_per_chain": config.samples, "scope": "injected draws, source equations",
            "checks": ["retained draws", "likelihood", "sampled MAP ties", "previous mean", "volume ties"]}
