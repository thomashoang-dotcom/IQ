"""Pinned rental cases, public model inputs, and offline simulated preferences."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from rental_data import load_catalog
from rental_runner import POWER_BOUNDS, FeedbackOracle, derived_seed, generate_profile, score_digest


RANGE_ANSWER = f"All my attribute powers lie between {POWER_BOUNDS[0]} and {POWER_BOUNDS[1]}."
OPENING_MODES = ("neutral", "volunteered")
ITEM_MODES = ("structured", "listing_text")
TRUTH_FAMILIES = ("linear", "nonlinear")


@dataclass(frozen=True)
class RentalCase:
    dataset: str
    city: str
    n: int
    input_mode: str
    truth: str
    seed: int
    opening: str

    @property
    def case_id(self) -> str:
        return f"{self.dataset}_{self.city.lower()}_n{self.n}_{self.input_mode}_{self.truth}_s{self.seed}_{self.opening}"

    @property
    def label(self) -> str:
        return self.case_id

    @property
    def profile_id(self) -> str:
        return f"{self.dataset}_{self.city.lower()}_{self.truth}_s{self.seed}"


def plan_cases(*, scope: str = "pilot", dataset: str = "both", input_mode: str = "both",
               truth: str = "both", seeds=(73131,), openings=OPENING_MODES,
               include_denver: bool = False, london_scaling: bool = False) -> list[RentalCase]:
    if scope not in {"pilot", "grid"} or dataset not in {"london", "uci", "both"}:
        raise ValueError("Use scope pilot or grid, and dataset london, uci or both")
    if input_mode not in (*ITEM_MODES, "both") or truth not in (*TRUTH_FAMILIES, "both"):
        raise ValueError("Choose a declared input mode and utility family, or both")
    seeds, openings = tuple(seeds), tuple(openings)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if not openings or any(opening not in OPENING_MODES for opening in openings) or len(set(openings)) != len(openings):
        raise ValueError("Choose distinct neutral and/or volunteered opening modes")

    sizes = (128,) if scope == "pilot" else (500, 1000)
    sources = []
    if dataset in ("london", "both"):
        london_sizes = sizes + (5000, 10000, 15000) if scope == "grid" and london_scaling else sizes
        sources.append(("london", "London", london_sizes))
    if dataset in ("uci", "both"):
        cities = ("Dallas", "Denver") if include_denver else ("Dallas",)
        sources.extend(("uci", city, sizes) for city in cities)
    modes = ITEM_MODES if input_mode == "both" else (input_mode,)
    truths = TRUTH_FAMILIES if truth == "both" else (truth,)
    return [RentalCase(key, city, n, mode, family, seed, opening)
            for key, city, ns in sources
            for n, mode, family, seed, opening in product(ns, modes, truths, seeds, openings)]


@dataclass(frozen=True)
class ObservedCatalog:
    """Model-facing data with no reference amenities or evaluator parameters."""

    X: np.ndarray
    names: tuple[str, ...]
    ids: tuple[str, ...]

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def d(self) -> int:
        return len(self.names)

    @property
    def attribute_names(self) -> tuple[str, ...]:
        return self.names

    def row(self, index: int) -> np.ndarray:
        return self.X[index].copy()

    def read_paragraph(self, index: int) -> str:
        facts = "; ".join(f"{name}={float(value)!r}" for name, value in zip(self.names, self.X[index]))
        return f"Rental listing T{index} has the normalized model inputs {facts}. Higher values are better."


@dataclass(frozen=True)
class Opening:
    text: str
    schema: tuple[str, ...]
    evidence: tuple[dict, ...]

    @property
    def count(self) -> int:
        return len(self.evidence)


@dataclass(frozen=True)
class EvaluationOracle:
    gold_X: np.ndarray
    weights: np.ndarray
    powers: np.ndarray
    scores: np.ndarray
    feedback_seed: int

    def new_feedback(self) -> FeedbackOracle:
        """Start one method's transcript with deterministic truthful feedback."""
        return FeedbackOracle(self.scores, np.inf, self.feedback_seed, pairs=None)


@dataclass(frozen=True)
class PreparedCase:
    catalog: ObservedCatalog
    oracle: EvaluationOracle
    opening: Opening
    range_answer: str
    metadata: dict
    setup_seconds: float
    seeds: dict[str, int]


def make_opening(case: RentalCase, names: tuple[str, ...], oracle: EvaluationOracle) -> Opening:
    if case.opening == "neutral":
        return Opening("I want to compare the available places to rent. I have no fixed priority order, "
                       "and I would like to decide by comparing options.", names, ())
    if case.opening != "volunteered":
        raise ValueError(f"Unexpected opening mode: {case.opening}")
    from utility_compare.joint_data import preference_paragraph

    volunteered = preference_paragraph({"weights": oracle.weights, "powers": oracle.powers}, list(names))
    return Opening(volunteered["text"], tuple(volunteered["schema"]), tuple(volunteered["evidence"]))


def load_case(case: RentalCase, cache_dir: Path) -> PreparedCase:
    """Load shared features and split the oracle from the model-facing catalog."""
    if case.truth not in TRUTH_FAMILIES:
        raise ValueError(f"Unexpected utility family: {case.truth}")
    started = perf_counter()
    # Mode and catalog size share a user. Catalog size uses a prefix of the same sampled ordering.
    population = case.dataset, case.city, case.seed
    seeds = {name: derived_seed("iq-ample-v4-rentals", name, *population)
             for name in ("catalog", "truth", "learner", "feedback")}
    source = load_catalog(case.dataset, case.n, seeds["catalog"], cache_dir, city=case.city,
                          input_mode=case.input_mode)
    values, gold = source.X, source.gold_X
    if values.shape != (case.n, source.d) or gold.shape != values.shape or len(set(source.ids)) != case.n:
        raise ValueError("Listing IDs and reference features must align with the complete observed catalog")
    if not all(np.all(np.isfinite(matrix) & (matrix >= 0) & (matrix <= 1)) for matrix in (values, gold)):
        raise ValueError("All public and evaluator features must be finite normalized benefits")
    if case.input_mode == "structured" and not np.array_equal(values, gold):
        raise ValueError("Structured features must be complete and match the reference features")

    weights, powers = generate_profile(source.d, case.truth, seeds["truth"])
    scores = np.power(gold, powers) @ weights
    for array in (weights, powers, scores):
        array.setflags(write=False)
    public = ObservedCatalog(values, source.names, source.ids)
    oracle = EvaluationOracle(gold, weights, powers, scores, seeds["feedback"])
    opening = make_opening(case, public.names, oracle)

    evidence = []
    for listing_id, body, entries in zip(source.ids, source.descriptions, source.text_evidence, strict=True):
        if entries:
            evidence.append({"listing_id": listing_id,
                             "mentions": [{**entry, "quote": body[slice(*entry["span"])]} for entry in entries]})
    metadata = {
        **source.metadata,
        "case_id": case.case_id,
        "profile_id": case.profile_id,
        "observable_matrix_sha256": score_digest(public.X),
        "oracle_scores_sha256": score_digest(scores),
        "reference_matrix_sha256": score_digest(gold),
        "feature_schema": list(public.names),
        "opening_policy": case.opening,
        "opening_judgments": opening.count,
        "opening_charged_turns": 0,
        "opening_provenance": "simulation-generated top-three swing order and selected curvature statements"
        if opening.count else "neutral benchmark wording independent of user profile",
        "item_graph_document_source": "normalized observable features rendered as source-grounded catalog paragraphs",
        "description_evidence": evidence,
        "item_input_model": "shared audited feature adapter",
        "reference_metadata_scope": "offline evaluation and audit only",
    }
    return PreparedCase(public, oracle, opening, RANGE_ANSWER, metadata, perf_counter() - started, seeds)
