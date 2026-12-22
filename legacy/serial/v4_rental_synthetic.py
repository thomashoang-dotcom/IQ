"""Controlled synthetic cases for the same IQ v4 and AMPLe interface."""

from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np

from rental_runner import POWER_BOUNDS, derived_seed, score_digest
from v4_rental_inputs import (
    ITEM_MODES,
    OPENING_MODES,
    RANGE_ANSWER,
    TRUTH_FAMILIES,
    EvaluationOracle,
    ObservedCatalog,
    Opening,
    PreparedCase,
    RentalCase,
    make_opening,
)


SYNTHETIC_DATASETS = ("synthetic", "synthetic_high_dim", "synthetic_concave")
CONTROLLED_SIZES = (500, 1000, 5000)
CONTROLLED_POPULATION = 5000
SYNTHETIC_SEEDS = (73137, 73139, 73141)


def plan_synthetic_cases(*, scope="full", input_mode="both", truth="both", seeds=SYNTHETIC_SEEDS,
                         openings=OPENING_MODES, include_high_dim=True, include_stress=True, sizes=None):
    """List the controlled comparisons and separately labelled stress cases."""
    if scope not in {"pilot", "grid", "full"}:
        raise ValueError("Choose pilot, grid, or full for synthetic cases")
    if input_mode not in (*ITEM_MODES, "both") or truth not in (*TRUTH_FAMILIES, "both"):
        raise ValueError("Choose declared input modes and truth families")
    seeds, openings = tuple(seeds), tuple(openings)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Synthetic seeds must be distinct nonnegative integers")
    if not openings or not set(openings) <= set(OPENING_MODES) or len(set(openings)) != len(openings):
        raise ValueError("Choose distinct neutral and/or volunteered opening modes")
    sizes = ((128,) if scope == "pilot" else CONTROLLED_SIZES) if sizes is None else tuple(sizes)
    if (not sizes or any(type(size) is not int or not 16 <= size <= CONTROLLED_POPULATION for size in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError(f"Controlled synthetic sizes must be distinct integers from 16 to {CONTROLLED_POPULATION}")
    modes = ITEM_MODES if input_mode == "both" else (input_mode,)
    families = TRUTH_FAMILIES if truth == "both" else (truth,)
    cases = [RentalCase("synthetic", "Controlled", n, mode, family, seed, opening)
             for n, mode, family, seed, opening in product(sizes, modes, families, seeds, openings)]
    if "structured" in modes and include_high_dim:
        cases.extend(RentalCase("synthetic_high_dim", "500D", 128, "structured", family, seed, opening)
                     for family, seed, opening in product(families, seeds, openings))
    if "structured" in modes and "nonlinear" in families and include_stress:
        cases.extend(RentalCase("synthetic_concave", "Concave", 128, "structured", "nonlinear", seed, opening)
                     for seed, opening in product(seeds, openings))
    return cases


class SyntheticCatalog(ObservedCatalog):
    """Expose exact observable measurements using the original synthetic prose."""

    def read_paragraph(self, index):
        from utility_compare.joint_data import render_paragraph

        return render_paragraph(int(index), self.X[index])


def _controlled_data(case, seeds):
    from utility_compare.joint_data import attribute_names, draw_joint_matrix, make_joint_truth

    wide = case.dataset == "synthetic_high_dim"
    d = 500 if wide else 6
    # The v4 mixed generator can use a size-dependent random stream. Generate
    # a common bank before slicing so every smaller controlled catalog is a prefix.
    population = case.n if wide else CONTROLLED_POPULATION
    if not 16 <= case.n <= population:
        raise ValueError("The controlled case must fit its declared catalog population")
    gold = draw_joint_matrix(population, d, seed=seeds["catalog"], distribution="mixed")[:case.n]
    truth = make_joint_truth(d, seed=seeds["truth"], power_range=POWER_BOUNDS)
    powers = np.ones(d) if case.truth == "linear" else truth["powers"]
    names = tuple(attribute_names(d))
    ids = tuple(f"T{i:05d}" for i in range(case.n))
    metadata = {"synthetic_generator": "IQ v4 mixed benefit catalog", "catalog_population_size": population,
                "utility_population": truth["population"], "analytically_linear_excluded_top_k": None}
    return gold, names, ids, truth["weights"], powers, metadata


def _concave_data(case):
    from rental_ranking_benchmark import RankCase, structural_catalog

    rank_case = RankCase("stress", "concave_corners", "Synthetic", case.n, "structured", "nonlinear", case.seed)
    structure, weights, powers = structural_catalog(rank_case)
    return structure.gold_X, structure.names, structure.ids, weights, powers, structure.metadata


def load_synthetic_case(case: RentalCase) -> PreparedCase:
    """Keep utility identity and evaluator scores outside the catalog passed to either learner."""
    from utility_compare.joint_data import parse_paragraph, render_paragraph, score_values

    if case.dataset not in SYNTHETIC_DATASETS or case.truth not in TRUTH_FAMILIES or case.input_mode not in ITEM_MODES:
        raise ValueError("Expected a scheduled synthetic case")
    if case.dataset == "synthetic_concave" and (case.truth != "nonlinear" or case.input_mode != "structured"):
        raise ValueError("The concave structural witness requires nonlinear truth and complete structured features")
    started = perf_counter()
    seeds = {name: derived_seed("iq-ample-v4-synthetic", name, case.dataset, case.seed)
             for name in ("catalog", "truth", "learner", "feedback")}
    if case.dataset == "synthetic_concave":
        gold, names, ids, weights, powers, data_metadata = _concave_data(case)
        # Match the exact seeded generator already used by the structural test.
        seeds["catalog"] = seeds["truth"] = derived_seed("concave_corners_v1", case.seed, 0)
    else:
        gold, names, ids, weights, powers, data_metadata = _controlled_data(case, seeds)

    values = gold
    text_seconds = 0.0
    if case.input_mode == "listing_text":
        text_started = perf_counter()
        values = np.vstack([parse_paragraph(render_paragraph(i, row), gold.shape[1])
                            for i, row in enumerate(gold)])
        text_seconds = perf_counter() - text_started
        if not np.array_equal(values, gold):
            raise RuntimeError("Independent synthetic prose parsing changed an observed measurement")
    scores = score_values(gold, weights, powers)
    for array in (values, gold, weights, powers, scores):
        array.setflags(write=False)
    catalog_class = SyntheticCatalog if case.input_mode == "listing_text" else ObservedCatalog
    catalog = catalog_class(values, names, ids)
    oracle = EvaluationOracle(gold, weights, powers, scores, seeds["feedback"])
    if case.opening == "neutral":
        opening = Opening("I am comparing complete records and have no fixed priority order. "
                          "I would like to decide by comparing options.", (), ())
    else:
        opening = make_opening(case, names, oracle)
    metadata = {**data_metadata, "case_id": case.case_id, "profile_id": case.profile_id,
                "input_mode": case.input_mode, "attributes": catalog.d, "trusted_features": True,
                "observable_matrix_sha256": score_digest(values), "reference_matrix_sha256": score_digest(gold),
                "oracle_scores_sha256": score_digest(scores), "feature_schema": list(names),
                "opening_policy": case.opening, "opening_judgments": opening.count, "opening_charged_turns": 0,
                "opening_provenance": "simulation-generated ordinal utility evidence" if opening.count else "neutral",
                "text_parse_seconds": text_seconds,
                "item_input_model": "independently parsed lossless controlled prose"
                if case.input_mode == "listing_text" else "complete structured measurements",
                "reference_metadata_scope": "offline evaluation and audit only"}
    return PreparedCase(catalog, oracle, opening, RANGE_ANSWER, metadata, perf_counter() - started, seeds)
