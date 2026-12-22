"""Visible L4 generator excerpt. See LICENSE-IQ.txt."""
import numpy as np

# Copyright (c) 2026 Thomas Hoang. MIT license in LICENSE-IQ.txt.
# Observable-only data law from the author's notebook, utility_compare/joint_data.py.
# Inputs come from each archived manifest. No hidden preferences are generated.
FAMILIES = ("independent", "correlated_clusters", "anti_correlated", "mixture")


def _generation_plan(n, d, seed, distribution):
    if distribution != "mixed" and distribution not in FAMILIES:
        raise ValueError("distribution must be mixed or one of " + ", ".join(FAMILIES))
    streams = np.random.SeedSequence([seed, 18317]).spawn(5)
    hyper, latent_rng, independent, noise, row_rng = map(np.random.default_rng, streams)
    family = str(hyper.choice(FAMILIES)) if distribution == "mixed" else distribution
    k = min(d, int(hyper.integers(2, 17)))
    alpha = np.exp(hyper.normal(.25, .6, size=d))
    beta = np.exp(hyper.normal(.25, .6, size=d))
    clusters = hyper.integers(0, k, size=d)
    flips = hyper.random(d) < float(hyper.uniform(.1, .45))
    noise_scale = np.exp(hyper.normal(-3., .55, size=d))
    latent_alpha, latent_beta = float(np.exp(hyper.normal())), float(np.exp(hyper.normal()))
    latent = latent_rng.beta(latent_alpha, latent_beta, size=(n, k))
    base = row_rng.random((n, 1))
    anti_sign = hyper.random(d) < .5
    anti_sign[0] = False
    mixture_probability = float(hyper.uniform(.2, .8))
    mixture_rows = row_rng.random(n) < mixture_probability
    plan = {"family": family, "alpha": alpha, "beta": beta, "clusters": clusters,
            "flips": flips, "noise_scale": noise_scale, "latent": latent, "base": base,
            "anti_sign": anti_sign, "mixture_rows": mixture_rows,
            "independent_rng": independent, "noise_rng": noise}
    metadata = {"selected_family": family, "requested_distribution": distribution,
                "cluster_count": k, "latent_alpha": latent_alpha, "latent_beta": latent_beta,
                "mixture_probability": mixture_probability,
                "noise_scale_min": float(noise_scale.min()), "noise_scale_max": float(noise_scale.max()),
                "generator_seed": seed, "stream_namespace": 18317}
    parameters = {name: plan[name] for name in ("alpha", "beta", "clusters", "flips", "noise_scale", "anti_sign")}
    return plan, metadata, parameters


def _blocks(plan, n, d, block_rows):
    family = plan["family"]
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        shape = (stop-start, d)
        if family in {"independent", "mixture"}:
            independent = plan["independent_rng"].beta(plan["alpha"], plan["beta"], size=shape)
        if family in {"correlated_clusters", "mixture"}:
            values = plan["latent"][start:stop, plan["clusters"]]
            correlated = np.where(plan["flips"][None, :], 1.-values, values)
            correlated = np.clip(correlated + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        if family == "independent":
            block = independent
        elif family == "correlated_clusters":
            block = correlated
        elif family == "anti_correlated":
            base = np.broadcast_to(plan["base"][start:stop], shape)
            block = np.where(plan["anti_sign"][None, :], 1.-base, base)
            block = np.clip(block + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        else:
            block = np.where(plan["mixture_rows"][start:stop, None], independent, correlated)
        yield start, np.asarray(block, dtype=np.float64)


