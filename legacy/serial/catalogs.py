"""Pinned inputs for matched IQ / AMPLe comparisons.

The rental snapshots store normalized records only once per listing, their
seeded order, the two observed amenity midpoints and affirmative source spans.
Property and controlled inputs are regenerated locally. All 159 original
manifest entries must match the archive feature digests and target sets.
Profile arrays, hidden membership and gold feature matrices stay on the
simulation/evaluation side. Pass only the catalog, allowed opening, power
range and an independent pair callback to a learner.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import hashlib
import json
import lzma
import numpy as np

from rental_runner import derived_seed, score_digest
from v4_rental_inputs import (
    EvaluationOracle, ObservedCatalog, Opening, PreparedCase, RANGE_ANSWER, RentalCase,
    make_opening,
)

DATA = Path(__file__).resolve().parent / "datasets"
STANDARD = (73137, 73139, 73141)
EXTRA = (84031, 84037, 84047)
REGIMES = ("linear", "mild", "strong_concave", "strong_convex", "mixed")
STRESS_SIZE = {"London": 1000, "Dallas": 1000, "Denver": 1000,
               "Controlled": 1000, "500D": 128, "NYC": 17167}


@lru_cache(maxsize=4)
def _asset(name):
    if name not in ("London", "Dallas", "Denver", "origins"):
        raise ValueError(name)
    with lzma.open(DATA / (name + ".json.xz"), "rt", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _original():
    return {r["spec"]["case_id"]: r for r in _asset("origins")["originals"]}


def plan(include_stress=True):
    """159 archived conditions and an optional 90 paired curvature probes.

    Each stress block reuses one structured matrix and one new weight draw
    over five power regimes. Profile IDs name the block. Case IDs are unique.
    """
    cases, extra = [], []
    for k, row in _original().items():
        r = row["spec"]
        protocol = "nyc" if r["dataset"] == "nyc" else "serial"
        trusted = r["input_mode"] == "structured" or r["dataset"] == "synthetic"
        weight_id = f"{r['dataset']}_{r['city']}_{r['seed']}"
        cases.append(dict(r, protocol=protocol, regime=r["truth"], trusted=trusted,
                          source_case_id=k, weight_id=weight_id, source_seed=r["seed"]))
        if (not include_stress or r["input_mode"] != "structured"
                or r["truth"] != "linear" or STRESS_SIZE.get(r["city"]) != r["n"]):
            continue
        seed = EXTRA[STANDARD.index(r["seed"])]
        pid = f"stress_{r['city'].lower()}_s{seed}"
        for regime in REGIMES:
            extra.append(dict(cases[-1], case_id=f"{pid}_{regime}", protocol="stress",
                              truth="linear" if regime == "linear" else "nonlinear",
                              regime=regime, seed=seed, profile_id=pid, weight_id=pid))
    if (len(cases) != 159 or len(extra) != (90 if include_stress else 0)
            or len({c["case_id"] for c in cases + extra}) != len(cases) + len(extra)):
        raise ValueError("Incomplete or duplicate catalog plan")
    return cases + extra


@lru_cache(maxsize=1)
def _specs():
    return {c["case_id"]: c for c in plan()}


def _digest_ids(ids):
    return hashlib.sha256("\n".join(ids).encode("utf8")).hexdigest()


class _Properties(ObservedCatalog):
    def read_paragraph(self, index):
        facts = "; ".join(f"{key}={float(x)!r}" for key, x in zip(self.names, self.X[index]))
        return f"Property T{index} has normalized benefits {facts}."


class _ExactOracle(EvaluationOracle):
    """NYC used exact ties in the original comparison simulator."""

    def new_feedback(self):
        scores, used = self.scores, set()

        def ask(i, j):
            i, j = int(i), int(j)
            key = tuple(sorted((i, j)))
            if not 0 <= key[0] < key[1] < len(scores) or key in used:
                raise ValueError("Illegal NYC pair or a repeated comparison")
            used.add(key)
            answer = int(np.sign(scores[i] - scores[j]))
            ask.log.append(dict(round=len(ask.log)+1, i=i, j=j, answer=answer))
            return answer
        ask.log = []
        return ask


@lru_cache(maxsize=1)
def _nyc():
    from nyc_full_catalog import full_catalog_for
    x, ids, names, holdout, test_ids = full_catalog_for(202412, 128)
    if set(ids).intersection(test_ids) or holdout.shape != (128, 4):
        raise ValueError("Unexpected external NYC test sample")
    return _Properties(x, tuple(names), tuple(ids)), holdout


def nyc_holdout():
    """2023 evaluator-only parcels with frozen 2024 percentile transforms."""
    return _nyc()[1]


def _rental(row):
    spec = row["spec"]
    s = _asset(spec["city"])
    picked = s["prefix"][str(spec["seed"])][:spec["n"]]
    rows = [s["rows"][j] for j in picked]
    ids = tuple(r[0] for r in rows)
    x = np.asarray([r[1:7] for r in rows], dtype=np.float64)
    gold, extra = x, dict(s["source"])
    text = spec["input_mode"] == "listing_text"
    if text:
        x = gold.copy()
        x[:, 4:] = [r[7:9] for r in rows]
        extra["description_evidence"] = [dict(listing_id=r[0], mentions=r[9]) for r in rows if r[9]]
    extra.update(imputation="midpoint between affirmative cue fraction and one" if text else "none",
                 uncertain_feature_cells=int((x[:, 4:] < 1).sum()) if text else 0,
                 trusted_features=not text, ids_sha256=_digest_ids(ids),
                 item_input_model="pinned normalized public listing features",
                 text_scope="saved cue spans, original quotes and normalized values only")
    catalog = ObservedCatalog(x, tuple(extra["feature_schema"]), ids)
    req = RentalCase(**{k:spec[k] for k in RentalCase.__annotations__})
    return catalog, gold, make_opening(req, catalog.names, None), RANGE_ANSWER, extra


@lru_cache(maxsize=6)
def _matrix(seed, d):
    """Use the original seeded generators. Freeze exp-derived parameters to
    remove CPU-dependent last-bit differences in NumPy vectorized exp."""
    from utility_compare.joint_data import _generation_plan, _blocks
    n = 128 if d == 500 else 5000
    frozen = _asset("origins")["generators"][str(seed)]
    g, meta, _ = _generation_plan(n, d, seed, "mixed")
    for name in ("alpha", "beta", "noise_scale"):
        g[name] = np.asarray(frozen[name], dtype=np.float64)
    latent_rng = np.random.default_rng(np.random.SeedSequence([seed, 18317]).spawn(5)[1])
    g["latent"] = latent_rng.beta(frozen["latent_alpha"], frozen["latent_beta"],
                                  size=g["latent"].shape)
    x = np.empty((n, d), dtype=np.float64)
    for start, chunk in _blocks(g, n, d, 64):
        x[start:start+len(chunk)] = chunk
    x.setflags(write=False)
    return x, meta["selected_family"]


def _synthetic(row):
    from v4_rental_synthetic import SyntheticCatalog, load_synthetic_case
    from utility_compare.joint_data import attribute_names, parse_paragraph, render_paragraph
    s = row["spec"]
    if s["dataset"] == "synthetic_concave":
        generated = load_synthetic_case(RentalCase(**{k:s[k] for k in RentalCase.__annotations__}))
        return (generated.catalog, generated.oracle.gold_X, generated.opening,
                generated.range_answer, generated.metadata)
    n, d = s["n"], s["d"]
    full, family = _matrix(row["seeds"]["catalog"], d)
    gold = full[:n]
    cls, visible = ObservedCatalog, gold
    start = perf_counter()
    if s["input_mode"] == "listing_text":
        cls = SyntheticCatalog
        visible = np.vstack([parse_paragraph(render_paragraph(i, r), d) for i, r in enumerate(gold)])
        if not np.array_equal(visible, gold):
            raise ValueError("Controlled prose changed catalog values")
    info = dict(synthetic_generator="IQ v4 mixed", catalog_population_size=len(full),
                selected_family=family, trusted_features=True,
                text_parse_seconds=perf_counter()-start if cls is SyntheticCatalog else 0.)
    shown = cls(visible, tuple(attribute_names(d)), tuple(f"T{i:05d}" for i in range(n)))
    opening = Opening("I am comparing complete records and have no fixed priority order. "
                      "I would like to decide by comparing options.", (), ())
    return shown, gold, opening, RANGE_ANSWER, info


def _stress_profile(d, seed, regime):
    """One matched Dirichlet weight vector and distinct powers, independent of answers."""
    wrng, prng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    weights, u = wrng.dirichlet(np.ones(d)), prng.random(d)
    if regime == "linear":
        powers = np.ones(d)
    elif regime == "mild":
        powers = .90 + .20*u
    elif regime == "strong_concave":
        powers = .50 + .20*u
    elif regime == "strong_convex":
        powers = 1.30 + .20*u
    elif regime == "mixed":
        # Balanced sign pattern chosen without looking at weights, catalog or results.
        powers = np.where(prng.permutation(d) < d // 2, .50 + .20*u, 1.30 + .20*u)
    else:
        raise ValueError(regime)
    return weights, powers


def prepare(spec, cache_dir=None):
    """Build a case without network access. No preference or hidden facts enter X."""
    start = perf_counter()
    if spec != _specs().get(spec["case_id"]):
        raise ValueError("Expected an unmodified condition from catalogs.plan()")
    original = _original()[spec["source_case_id"]]
    ds = spec["dataset"]
    if ds == "nyc":
        catalog, holdout = _nyc()
        gold = catalog.X
        opening = Opening("I am comparing properties and have not stated any definite priorities yet.",
                          catalog.names, ())
        reply = "All of my attribute powers lie between 0.5 and 1.5."
        info = dict(source="NYC Department of Finance annualized 2024 residential sales",
                    holdout_source="2023 sales with disjoint parcel IDs", holdout_count=len(holdout),
                    holdout_sha256=score_digest(holdout), normalization="2024 full-catalog mid-ranks")
    elif ds in ("london", "uci"):
        catalog, gold, opening, reply, info = _rental(original)
    else:
        catalog, gold, opening, reply, info = _synthetic(original)
    xhash, ghash = score_digest(catalog.X), score_digest(gold)
    if (catalog.X.shape != (spec["n"], spec["d"]) or xhash != original["x"]
            or ghash != original["g"] or _digest_ids(catalog.ids) != original["ids"]
            or len(set(catalog.ids)) != catalog.n):
        raise ValueError(f"Feature or ID drift in {spec['case_id']}")
    seeds = dict(original["seeds"])
    stress = spec["protocol"] == "stress"
    if stress:
        for name in ("truth", "learner", "feedback"):
            seeds[name] = derived_seed("IQ-AMPLe-stress-1", name, spec["city"], spec["seed"])
        w, p = _stress_profile(spec["d"], seeds["truth"], spec["regime"])
    else:
        w, p = np.array(original["w"]), np.array(original["p"])
    seeds["ample"] = derived_seed("ample-v4", seeds["learner"])
    seeds["acquisition"] = seeds["learner"] + 17001
    if not (w.shape == p.shape == (spec["d"],) and np.all(w >= 0)
            and abs(w.sum()-1) < 1e-12 and np.all((p >= .5) & (p <= 1.5))):
        raise ValueError("Invalid oracle")
    if ds.startswith("synthetic"):
        from utility_compare.joint_data import score_values
        scores = score_values(gold, w, p)
    else:
        scores = np.power(gold, p) @ w
    mask_hash = score_digest(1.05*scores >= scores.max() - 1e-12)
    if not stress and mask_hash != original["target_mask"]:
        raise ValueError(f"Archived target membership changed in {spec['case_id']}")
    for a in (catalog.X, gold, w, p, scores):
        a.setflags(write=False)
    answer_type = _ExactOracle if ds == "nyc" else EvaluationOracle
    oracle = answer_type(gold, w, p, scores, seeds["feedback"])
    info.update(spec, trusted_features=spec["trusted"], feature_schema=list(catalog.names),
                observable_matrix_sha256=xhash, reference_matrix_sha256=ghash,
                oracle_scores_sha256=score_digest(scores), target_sha256=mask_hash,
                source_archives_sha256=_asset("origins")["files"], original_profile=not stress,
                opening_policy="neutral", opening_judgments=0, opening_charged_turns=0,
                tie_threshold=0.0 if ds == "nyc" else 1e-12,
                input_stage="embedded catalog preparation, feature and identity checks",
                reference_metadata_scope="simulator and evaluator only")
    return PreparedCase(catalog, oracle, opening, reply, info, perf_counter()-start, seeds)


def audit_rental_sources(cache_dir):
    """Optional independent source verification. Requires py7zr==1.1.0 plus
    network access or the pinned raw archives in cache_dir. No model is run.
    Compare each city's largest prefix in both views. Shorter catalogs use
    identical prefixes plus the per-case ID and matrix hashes in prepare()."""
    from v4_rental_inputs import load_case
    verified = []
    for key, r in _original().items():
        s = r["spec"]
        if s["dataset"] not in ("london", "uci") or s["truth"] != "linear":
            continue
        if s["n"] != (15000 if s["dataset"] == "london" else 1000):
            continue
        live = load_case(RentalCase(**{k:s[k] for k in RentalCase.__annotations__}), Path(cache_dir))
        packed = prepare(_specs()[key])
        if (not np.array_equal(live.catalog.X, packed.catalog.X)
                or not np.array_equal(live.oracle.gold_X, packed.oracle.gold_X)
                or live.catalog.ids != packed.catalog.ids
                or live.metadata["description_evidence"] != packed.metadata.get("description_evidence", [])):
            raise ValueError(f"Raw release mismatch for {key}")
        verified.append(key)
    return verified
