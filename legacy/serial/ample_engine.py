"""AMPLe vol-mo catalog adapter with read-only prefixes of one adaptive run.

Both uploaded notebooks contain the same ample_baseline.py (SHA-256
d35b80b9f29ce66dc0187dcb445aa9c4090886bc94fc509af3f3fe37fb993322).
Use its sampler, volume scorer and bounded proposer, with the same sequence
of pseudorandom draws. Expose additional prefixes after the last answer.
No result computed at a later turn is used to score an earlier turn.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import ample_baseline as base
from utility_compare.joint_policy import propose_joint_pairs
from v4_rental_ample import validate_ample_replay

CHECKPOINTS = (4, 5, 7, 8, 9, 10, 11, 12, 14, 15)
TURNS = 15
ENSEMBLE = 8


def _posterior_seed(learner_seed):
    # rental_runner.derived_seed("ample-v4", learner_seed) and NYC's _sampling_seed
    payload = json.dumps(["ample-v4", learner_seed], separators=(",", ":")).encode()
    return int.from_bytes(sha256(payload).digest()[:4], "little")


def _integer(value):
    if (not isinstance(value, (int, np.integer)) or
            isinstance(value, (bool, np.bool_)) or value < 0):
        raise ValueError("Expected a nonnegative integer seed")
    return int(value)


def run_ample(catalog, answer, *, seed, acquisition_seed=None, epsilon=.05):
    """Run reference sampling on visible X. Seed is the original learner seed.

    answer(i, j) returns 1 for first, -1 for second, 0 for a neutral response.
    All 15 answers are charged. The input matrix may also be supplied directly.
    """
    return _trajectory(getattr(catalog, "X", catalog), answer, _integer(seed),
                       acquisition_seed, epsilon, base.AmpLeConfig())


def _trajectory(X, answer, seed, acquisition_seed, epsilon, config):
    start = perf_counter()
    X = np.asarray(X, dtype=np.float64)
    if (X.ndim != 2 or X.shape[0] < 6 or X.shape[1] == 0 or
            not np.isfinite(X).all() or (X < 0).any() or (X > 1).any()):
        raise ValueError("A 15-comparison session needs at least six rows of normalized benefits")
    if not callable(answer) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Invalid answer callback or tolerance")
    acq_seed = seed + 17001 if acquisition_seed is None else _integer(acquisition_seed)
    candidate_rng = np.random.default_rng(acq_seed)
    posterior_seed = _posterior_seed(seed)
    propose_rng, accept_rng, tie_rng, ensemble_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(posterior_seed).spawn(4)
    )
    n, d = X.shape
    signed = np.empty((TURNS, d), dtype=np.float64)
    known = 0
    asked = set()
    trace, saved = [], {}
    elapsed_answers = elapsed_fit = elapsed_acquisition = 0.
    prepare = perf_counter() - start
    tick = perf_counter()
    prior = np.full(d, 1 / d, dtype=np.float64)
    samples, _, prior_acceptance = base._sample_posterior(
        signed[:0], prior, config, propose_rng, accept_rng)
    weights = samples.mean(axis=0)
    count = min(ENSEMBLE, len(samples))
    indices = ensemble_rng.choice(len(samples), size=count, replace=False)
    particles = samples[indices]
    elapsed_fit += perf_counter() - tick

    for turn in range(1, TURNS + 1):
        tick = perf_counter()
        learner = SimpleNamespace(predict=lambda features: features @ weights,
                                  predict_particles=lambda features: particles @ features.T)
        proposed, probes = propose_joint_pairs(
            X, learner, asked, candidate_rng, pool_size=base.PROPOSAL_CAP,
            return_scores=True, acquisition_items=base.PROBE_CAP)
        if not proposed:
            raise RuntimeError(f"AMPLe exhausted the bounded pair pool after {turn - 1} answers")
        pairs = np.asarray(proposed, dtype=np.intp)
        diffs = X[pairs[:, 0]] - X[pairs[:, 1]]
        volumes = base._volume(samples, diffs)
        position = int(tie_rng.choice(np.flatnonzero(volumes == volumes.max())))
        volume = float(config.gamma + (1.0 - 2.0 * config.gamma) * volumes[position])
        i, j = map(int, pairs[position])
        key = min(i, j), max(i, j)
        if i == j or key in asked:
            raise RuntimeError("AMPLe proposed an invalid or repeated pair")
        asked.add(key)
        digest = sha256(np.asarray(pairs, dtype="<i8").tobytes()).hexdigest()
        acquisition = perf_counter() - tick
        elapsed_acquisition += acquisition

        tick = perf_counter()
        response = answer(i, j)
        wait = perf_counter() - tick
        elapsed_answers += wait
        if (not isinstance(response, (int, np.integer)) or
                isinstance(response, (bool, np.bool_)) or response not in (-1, 0, 1)):
            raise ValueError("Expected an integer reply in {-1,0,1}")
        response = int(response)
        if response:
            signed[known] = response * diffs[position]
            known += 1

        tick = perf_counter()
        # Use the previous mean to start the next chain, sampled MAP to rank.
        samples, likelihood, acceptance = base._sample_posterior(
            signed[:known], samples.mean(axis=0), config, propose_rng, accept_rng)
        tied = np.flatnonzero(likelihood == likelihood.max())
        weights = samples[int(tie_rng.choice(tied))].copy()
        indices = ensemble_rng.choice(len(samples), size=count, replace=False)
        particles = samples[indices]
        fit = perf_counter() - tick
        elapsed_fit += fit
        trace.append(dict(round=turn, i=i, j=j, answer=response,
                          acquisition_score=volume, selector="volume",
                          proposal_count=len(proposed), proposal_sha256=digest,
                          proposal_cap=base.PROPOSAL_CAP, proposal_probe_count=len(probes["indices"]),
                          acquisition_seconds=acquisition, fit_seconds=fit, answer_seconds=wait,
                          posterior_acceptance=acceptance))
        if turn in CHECKPOINTS:
            # New arrays replace each of these on the next turn. Nothing in
            # this tuple references future posterior draws or future answers.
            saved[turn] = (weights, particles, indices, elapsed_fit, elapsed_acquisition,
                           elapsed_answers, perf_counter() - start - elapsed_answers)

    snapshots, sample_ids = {}, {}
    for turn, (w, draws, idx, fit_s, acq_s, wait_s, learner_s) in saved.items():
        tick = perf_counter()
        scores = X @ w
        score_s = perf_counter() - tick
        tick = perf_counter()
        scenario = draws @ X.T
        selected = (1 + epsilon) * scores >= scores.max() - 1e-12
        selected |= np.any((1 + epsilon) * scenario >=
                           scenario.max(axis=1, keepdims=True) - 1e-12, axis=0)
        union_s = perf_counter() - tick
        sample_ids[turn] = idx.tolist()
        snapshots[turn] = dict(
            method="AMPLe", status="completed", scores=scores, weights=w, powers=np.ones(d),
            empirical_selected=selected, comparisons=turn, charged_turns=turn, range_questions=0,
            online_seconds=learner_s + score_s, score_seconds=score_s, empirical_seconds=union_s,
            stage_times=dict(preparation_seconds=prepare, fit_seconds=fit_s,
                             acquisition_seconds=acq_s, answer_seconds=wait_s,
                             scoring_seconds=score_s, empirical_seconds=union_s))
    last = snapshots[TURNS]
    diagnostics = dict(
        algorithm="AMPLe vol-mo catalog adapter, sampled MAP, linear simplex utility",
        sampling_profile="reference" if config == base.AmpLeConfig() else "preflight",
        config=asdict(config), prior_acceptance=prior_acceptance,
        source_commit=base.AMPLE_COMMIT, source=base.AMPLE_SOURCE, paper=base.AMPLE_PAPER,
        learner_seed=seed, posterior_seed=posterior_seed, acquisition_seed=acq_seed,
        selector="volume", acquisition="bounded_adaptive", proposal_cap=base.PROPOSAL_CAP,
        probe_cap=base.PROBE_CAP, comparison_count=len(trace), nonabstaining_comparisons=known,
        neutral_answers=len(trace) - known, empirical_ensemble_size=count,
        empirical_ensemble_sample_indices=sample_ids, empirical_union_certified=False,
        native_seconds=last["online_seconds"] + last["empirical_seconds"],
        timing=last["stage_times"], answer_seconds_excluded=elapsed_answers,
        timing_scope=("Warm initialization and prefix acquisition/fitting plus that prefix's "
                      "full scoring. Oracle time and all other prefix scores excluded. "
                      "Empirical union is a separate increment. Final native time includes it."))
    return dict(method="AMPLe", status="completed", history=trace,
                snapshots=snapshots, diagnostics=diagnostics)


def preflight():
    """Verify equation parity and independent stops against the unmodified adapter."""
    equations = validate_ample_replay()
    X = np.random.default_rng(202612).uniform(size=(63, 6))
    replies = [1, 0, -1, 1, -1] * 3
    config = base.AmpLeConfig.quick()
    seed = 73137
    reply = iter(replies)
    current = _trajectory(X, lambda i, j: next(reply), seed, None, .05, config)
    if tuple(current["snapshots"]) != CHECKPOINTS or len(current["history"]) != TURNS:
        raise AssertionError("Missing AMPLe prefixes")
    for k, snap in current["snapshots"].items():
        reply = iter(replies[:k])
        independent = base.run_ample(
            X, None, lambda i, j: next(reply), seed=_posterior_seed(seed),
            questions=k, config=config, acquisition="bounded_adaptive",
            epsilon=.05, ensemble_size=ENSEMBLE, selector="volume",
            acquisition_seed=seed + 17001)
        for left, right in zip(current["history"][:k], independent["history"], strict=True):
            for field in ("i", "j", "answer", "proposal_sha256", "posterior_acceptance"):
                if left[field] != right[field]:
                    raise AssertionError(f"AMPLe prefix {k} diverged at {field}")
        np.testing.assert_array_equal(snap["scores"], independent["scores"])
        np.testing.assert_array_equal(snap["weights"], independent["weights"])
        np.testing.assert_array_equal(np.flatnonzero(snap["empirical_selected"]),
                                      independent["empirical_union_set"])
    return {"status": "passed", "injected_draws": equations,
            "independent_stops": list(CHECKPOINTS), "prefix_test_sampling": "quick"}
