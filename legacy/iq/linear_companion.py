"""Configure the published-model linear companion to the v4 nonlinear sweep."""

from dataclasses import replace
from pathlib import Path

from linear_runner_core import Case, Config, run_benchmark, validate_smoke


DEFAULT_TUPLE_COUNTS = (5_000, 10_000, 15_000)
AUTHOR_REQUIREMENTS = {
    "torch": "torch>=2.4,<3",
    "swiglpk": "swiglpk>=5,<6",
    "cvxpy": "cvxpy>=1.4,<2",
    "qpsolvers": "qpsolvers[osqp]>=4,<5",
    "osqp": "osqp>=0.6,<2",
    "threadpoolctl": "threadpoolctl>=3,<4",
    "psutil": "psutil>=5.9,<8",
}


def linear_config(
    profile="full", *, tuple_counts=DEFAULT_TUPLE_COUNTS, seed=42, include_500=False,
    backend="template", model_name=None, model_provenance=None, ensemble_workers=1,
):
    """Declare matched cases. The separate nonlinear runner is intentionally absent."""
    if profile == "smoke":
        config = Config(
            "linear-smoke",
            (Case("linear-smoke-24x4", 24, 4, "linear", seed),
             Case("linear-smoke-32x20", 32, 20, "linear", seed)),
            policy_episodes=8, policy_d=8, particles=3, fit_steps=12,
            ensemble_steps=4, certify_seconds=2., certify_candidates=16,
            iod_timeout=20., iod_membership_seconds=2., iod_membership_candidates=12,
            aa_episodes=28, aa_training_seconds=40., aa_online_seconds=20.,
            aa_train_turn_cap=28,
        )
    elif profile == "full":
        shapes = [(n, d) for d in (4, 20) for n in tuple_counts]
        if include_500:
            shapes += [(n, 500) for n in tuple_counts]
        config = Config(
            "linear-full",
            tuple(Case(f"linear-{n}x{d}", n, d, "linear", seed) for n, d in shapes),
        )
    else:
        raise ValueError("The linear comparison profile must be smoke or full.")
    if backend not in ("template", "huggingface"):
        raise ValueError("Use template or huggingface for the linear companion's v4 method.")
    if backend == "huggingface" and not model_name:
        raise ValueError("The Hugging Face backend requires the prepared v4 model directory.")
    return replace(config, backend=backend, model_name=str(model_name) if model_name else None,
                   ensemble_workers=ensemble_workers, model_provenance=model_provenance or {})


def run_linear_companion(output_root, *, profile="full", existing_author_repo=None, **config_options):
    """Run a fair, matched v4/IOD/AA/EA comparison and record the linear source boundary."""
    config = linear_config(profile, **config_options)
    result = run_benchmark(config, Path(output_root), existing_author_repo=existing_author_repo)
    if profile == "smoke":
        result["validation_counts"] = validate_smoke(result)
    return result
