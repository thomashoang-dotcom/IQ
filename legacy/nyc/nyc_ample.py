"""NYC catalog adapter for the serial notebook's pinned AMPLe vol-mo method.

run_ample(X, ids, ask, config, workdir) runs one neutral trajectory, retaining
its 14-answer checkpoint. X is a normalized benefit matrix. ask(i,j) receives
only public row indices and returns 'A', 'B', or 'tie'. Configuration keys are
seed (shared learner seed), epsilon (membership threshold), and ample_sampling
('reference' by default or explicitly 'smoke'). The driver owns persistence.
The bundled benchmark sources must already be on the Python import path.
"""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from ample_baseline import AMPLE_COMMIT, AMPLE_PAPER, AMPLE_SOURCE
from v4_rental_ample import run_v4_ample, validate_ample_replay


# Match rental_runner.derived_seed("ample-v4", learner_seed) in the CPU benchmark.
def _sampling_seed(learner_seed):
    data = json.dumps(["ample-v4", learner_seed], separators=(",", ":")).encode()
    return int.from_bytes(sha256(data).digest()[:4], "little")


def check_ample_parity():
    """Check the source probability, retained draws, MAP ties and volume ties with shared draws."""
    return validate_ample_replay()


def _checkpoint(snapshot, public_ids, epsilon, sampling, learner_seed, native):
    scores = np.asarray(snapshot["scores"], dtype=np.float64)
    started = perf_counter()
    point = np.flatnonzero((1.0 + epsilon) * scores >= scores.max() - 1e-12).tolist()
    point_decode = perf_counter() - started
    started = perf_counter()
    # The archived catalog adapter orders equal fitted scores by textual listing ID.
    order = np.lexsort((public_ids, -scores))
    top = order[:10].tolist()
    rank_decode = perf_counter() - started
    started = perf_counter()
    empirical = np.flatnonzero(snapshot["empirical_selected"]).tolist()
    empirical_decode = perf_counter() - started
    trace = []
    for row in snapshot["history"]:
        signed = int(row["answer"])
        trace.append({
            "round": int(row["round"]), "i": int(row["i"]), "j": int(row["j"]),
            "answer": {1: "A", -1: "B", 0: "tie"}[signed], "signed_choice": signed,
            "proposal_count": int(row["proposal_count"]),
            "proposal_sha256": row["proposal_sha256"],
            "acquisition_score": float(row["acquisition_score"]),
            "posterior_acceptance": float(row["posterior_acceptance"]),
        })
    online = float(snapshot["online_seconds"])
    timing = {
        "point_output_seconds": online + point_decode,
        "top10_output_seconds": online + rank_decode,
        "empirical_output_seconds": online + float(snapshot["empirical_seconds"]) + empirical_decode,
        "point_scoring_seconds": float(snapshot["score_seconds"]),
        "point_decoding_seconds": point_decode,
        "acquisition_seconds": sum(r["acquisition_seconds"] for r in snapshot["history"]),
        "answer_wait_seconds": sum(r["answer_seconds"] for r in snapshot["history"]),
    }
    return {
        "method": "AMPLe", "status": snapshot["status"],
        "outputs": {"point_set": point, "empirical_set": empirical, "top10": top},
        "recommendation": top[0], "scores": scores.tolist(),
        "fit": {"weights": snapshot["weights"].tolist(), "powers": snapshot["powers"].tolist()},
        "transcript": trace, "comparisons": len(trace), "charged_turns": len(trace), "range_questions": 0,
        "timing": timing,
        "timing_scope": {
            "point_output_seconds": "warm native initialization, adaptive acquisition, posterior fits, full scoring and point selection; response wait excluded",
            "top10_output_seconds": "same native checkpoint through ranking with listing-ID tie break; response wait excluded",
            "empirical_output_seconds": "same native checkpoint plus posterior-subset union and index conversion; response wait excluded",
            "answer_wait_seconds": "callback time, excluded from the three online output times",
        },
        "provenance": {
            "algorithm": "catalog AMPLe vol-mo, sampled MAP, independent simplex proposals",
            "source_commit": AMPLE_COMMIT, "source": AMPLE_SOURCE, "paper": AMPLE_PAPER,
            "epsilon": epsilon, "sampling": sampling, "sampler": dict(native["config"]),
            "learner_seed": learner_seed, "posterior_seed": _sampling_seed(learner_seed),
            "acquisition_seed": int(native["acquisition_seed"]), "acquisition": native["acquisition"],
            "proposal_cap": native["proposal_cap"], "probe_cap": native["probe_cap"],
            "empirical_ensemble_size": native["empirical_ensemble_size"],
            "tie_handling": "charged, signed choice zero, no signed comparison likelihood factor",
            "has_coverage_certificate": False,
        },
    }


def run_ample(X, ids, ask, config, workdir):
    """Call the original bounded volume adapter on one 15-comparison path."""
    if not callable(ask):
        raise TypeError("ask must accept two public row indices")
    public_ids = np.asarray(ids, dtype=str)
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 6 or matrix.shape[1] == 0:
        raise ValueError("A 15-comparison trajectory requires at least six rows and one benefit attribute")
    if public_ids.shape != (len(matrix),) or len(set(public_ids)) != len(matrix):
        raise ValueError("Each catalog row needs a unique listing ID with a distinct textual representation")
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError("All observable catalog features must be finite benefits in [0,1]")
    config = {} if config is None else config
    seed = config.get("seed", 42)
    if isinstance(seed, (bool,np.bool_)) or not isinstance(seed, (int,np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    epsilon = float(config.get("epsilon", 0.05))
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    sampling = config.get("ample_sampling", "reference")
    if sampling not in {"reference","smoke"}:
        raise ValueError("ample_sampling must be 'reference' or 'smoke'")
    def answer(i, j):
        reply = ask(int(i), int(j))
        if reply not in {"A", "B", "tie"}:
            raise ValueError("ask must return 'A', 'B', or 'tie'")
        return {"A":1,"B":-1,"tie":0}[reply]

    result = run_v4_ample(matrix, answer, seed=_sampling_seed(seed), acquisition_seed=seed + 17001,
                          epsilon=epsilon, sampling="reference" if sampling=="reference" else "quick")
    if result["status"] != "completed" or set(result["checkpoints"]) != {14,15}:
        raise RuntimeError("The native bounded proposer exhausted its available comparisons before checkpoint 15")
    snapshots = {
        count: _checkpoint(snapshot, public_ids, epsilon, sampling, seed, result["diagnostics"])
        for count,snapshot in result["checkpoints"].items()
    }
    final = snapshots[15]
    final["checkpoint14"] = snapshots[14]
    return final
