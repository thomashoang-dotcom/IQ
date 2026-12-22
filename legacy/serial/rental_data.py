"""Pinned rental datasets and shared feature preparation for IQ and AMPLe."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np


@dataclass(frozen=True)
class Source:
    url: str
    filename: str
    sha256: str
    records: int


SOURCES = {
    "london": Source(
        "https://data.insideairbnb.com/united-kingdom/england/london/2026-09-17/data/listings.csv.gz",
        "inside_airbnb_london_2026-09-17.csv.gz",
        "8017870734a9bffa1b424937372e5f02f8c4a114e5060534d7423be5fd718b4c",
        91_954,
    ),
    "uci": Source(
        "https://archive.ics.uci.edu/static/public/555/apartment+for+rent+classified.zip",
        "uci_apartment_for_rent.zip",
        "32c34f1cbcb2a9b39670577fab1d1cb8cafa6e61f9914301b7a8b229a8a8f754",
        100_000,
    ),
}

NUMERIC_FEATURES = {
    "london": (
        ("nightly_affordability", 40.0, 700.0, "cost", "GBP per night"),
        ("bedrooms", 0.0, 6.0, "benefit", "rooms"),
        ("guest_capacity", 2.0, 12.0, "benefit", "guests"),
        ("review_rating", 0.0, 5.0, "benefit", "host listing rating"),
    ),
    "uci": (
        ("monthly_affordability", 400.0, 5_000.0, "cost", "USD per month"),
        ("floor_area", 250.0, 2_500.0, "benefit", "square feet"),
        ("bedrooms", 0.0, 6.0, "benefit", "rooms"),
        ("bathrooms", 0.0, 4.0, "benefit", "rooms"),
    ),
}

# Exact reported amenity aliases and bounded description cues are intentionally
# different. Nearby facilities in free text are not a listing's own amenities.
AMENITY_GROUPS = {
    "london": {
        "home_conveniences": (
            ("kitchen", ("kitchen",), r"\b(?:full |private |equipped )?kitchen\b"),
            ("washer", ("washer", "washing machine"), r"\b(?:washer|washing machine)\b"),
            ("dryer", ("dryer", "tumble dryer"), r"\b(?:tumble dryer|dryer)\b"),
            ("dishwasher", ("dishwasher",), r"\bdishwasher\b"),
            ("air_conditioning", ("air conditioning", "central air conditioning"), r"\bair conditioning\b"),
        ),
        "work_and_leisure_amenities": (
            ("wifi", ("wifi", "wireless internet"), r"\b(?:wi[\s-]?fi|wireless internet)\b"),
            ("workspace", ("dedicated workspace",), r"\b(?:dedicated workspace|work desk)\b"),
            ("tv", ("tv", "hdtv"), r"\b(?:smart tv|television|tv)\b"),
            ("balcony", ("patio or balcony", "balcony"), r"\b(?:patio|balcony)\b"),
            ("on_premises_parking", ("free parking on premises", "paid parking on premises"),
             r"\b(?:on[- ]site parking|on[- ]premises parking|private parking)\b"),
        ),
    },
    "uci": {
        "home_conveniences": (
            ("air_conditioning", ("ac", "air conditioning"), r"\b(?:air conditioning|central ac)\b"),
            ("dishwasher", ("dishwasher",), r"\bdishwasher\b"),
            ("laundry", ("washer dryer", "washer/dryer", "washer", "laundry"),
             r"\b(?:washer and dryer|in[- ]unit laundry|washing machine|washer)\b"),
            ("refrigerator", ("refrigerator",), r"\b(?:refrigerator|fridge)\b"),
            ("patio", ("patio/deck", "patio", "deck", "balcony"), r"\b(?:patio|deck|balcony)\b"),
        ),
        "building_amenities": (
            ("gym", ("gym", "fitness center"), r"\b(?:fitness cent(?:er|re)|gym)\b"),
            ("pool", ("pool", "swimming pool"), r"\b(?:swimming pool|pool)\b"),
            ("parking", ("parking", "garage"), r"\b(?:on[- ]site parking|assigned parking|parking garage|garage)\b"),
            ("elevator", ("elevator",), r"\b(?:elevator|lift access)\b"),
            ("clubhouse", ("clubhouse",), r"\bclubhouse\b"),
        ),
    },
}

_MISSING = {"", "-", "n/a", "na", "none", "null", "nan", "unknown"}
_CLAUSE = re.compile(r"[^.!?;<>\r\n]+")
_POSITIVE = re.compile(
    r"\b(?:includes?|features?|equipped|has|have|with|provided|offers?|comes with|"
    r"on[- ]site|in[- ]unit|private|dedicated|free|complimentary)\b", re.I,
)
_AMBIGUOUS = re.compile(
    r"\b(?:no|not|without|none|near|nearby|away|walk to|distance to|optional|"
    r"on request|subject to|off[- ]site|may|could)\b", re.I,
)


@dataclass(frozen=True)
class Listing:
    id: str
    description: str
    values: tuple[float, ...]
    amenities: frozenset[str]


@dataclass(frozen=True)
class RentalCatalog:
    """Shared observable matrix and separately identified evaluator features."""

    X: np.ndarray
    gold_X: np.ndarray
    names: tuple[str, ...]
    ids: tuple[str, ...]
    descriptions: tuple[str, ...]
    metadata: dict
    feature_lower: np.ndarray
    feature_upper: np.ndarray
    known_mask: np.ndarray
    text_evidence: tuple[tuple[dict, ...], ...]

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def d(self) -> int:
        return len(self.names)

    @property
    def X_numeric(self) -> np.ndarray:
        """Reference field name consumed by the upstream IQ evaluator."""
        return self.gold_X

    def row_values(self, index: int) -> np.ndarray:
        return self.X[index].copy()

    def row(self, index: int) -> np.ndarray:
        return self.row_values(index)

    def read_paragraph(self, index: int) -> str:
        """Render only observable model inputs for the upstream IQ graph."""
        facts = "; ".join(f"{name}={float(value)!r}" for name, value in zip(self.names, self.X[index]))
        return f"Rental listing T{index}. Normalized model inputs: {facts}."


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ensure_source(source: Source, directory: Path) -> tuple[Path, bool]:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source.filename
    if destination.is_file():
        if _sha256(destination) != source.sha256:
            raise ValueError(f"Cached source checksum differs from the pinned release: {destination}")
        return destination, True
    request = Request(source.url, headers={"User-Agent": "IQ-AMPLe-rental-benchmark/1.0"})
    for attempt in range(2):
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".download", delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    with urlopen(request, timeout=60) as response:
                        shutil.copyfileobj(response, handle, length=1024 * 1024)
                    handle.flush()
                    if _sha256(temporary) != source.sha256:
                        raise ValueError(f"Downloaded source checksum differs from the pinned release: {source.url}")
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            return destination, False
        except (URLError, TimeoutError, OSError) as error:
            if attempt == 1:
                raise RuntimeError(
                    f"Could not download {source.url}. Cache the official file as {destination}."
                ) from error
    raise AssertionError("Unreachable download state")


def _read_london(path: Path) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _read_uci(path: Path) -> Iterator[dict[str, str]]:
    try:
        import py7zr
    except ImportError as error:
        raise RuntimeError("UCI extraction needs py7zr==1.1.0. Install the benchmark requirements.") from error

    outer_name = "apartments_for_rent_classified_100K.7z"
    csv_name = "apartments_for_rent_classified_100K.csv"
    with tempfile.TemporaryDirectory(prefix="iq-rental-uci-") as temporary, zipfile.ZipFile(path) as outer:
        directory = Path(temporary)
        members = [name for name in outer.namelist() if Path(name).name == outer_name]
        if len(members) != 1:
            raise ValueError(f"Expected exactly one {outer_name} in the pinned UCI archive")
        with outer.open(members[0]) as incoming, (directory / outer_name).open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        with py7zr.SevenZipFile(directory / outer_name, "r") as archive:
            if archive.getnames() != [csv_name]:
                raise ValueError(f"Unexpected contents in {outer_name}: {archive.getnames()}")
            archive.extract(path=directory, targets=[csv_name])
        with (directory / csv_name).open(encoding="latin-1", newline="") as handle:
            reader = csv.reader(handle, delimiter=";", quoting=csv.QUOTE_NONE)
            names = next(reader)
            if len(names) != 22 or len(set(names)) != 22:
                raise ValueError("The pinned UCI release must contain 22 distinct columns")
            for line, row in enumerate(reader, start=2):
                if len(row) != len(names):
                    raise ValueError(f"UCI source row {line} has {len(row)} columns. Expected {len(names)}.")
                yield dict(zip(names, row))


def _number(value: str) -> float:
    text = value.strip()
    if text[:1] in {"£", "$"}:
        text = text[1:]
    try:
        number = float(text.replace(",", ""))
    except (ValueError, TypeError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _canonical(value: str) -> str:
    return " ".join(value.casefold().split())


def _london_listing(row: dict[str, str]) -> Listing | None:
    description = row["description"].strip()
    if row["room_type"] != "Entire home/apt" or _canonical(description) in _MISSING:
        return None
    values = tuple(_number(row[field]) for field in ("price", "bedrooms", "accommodates", "review_scores_rating"))
    price, bedrooms, capacity, rating = values
    if not all(map(math.isfinite, values)) or price <= 0 or bedrooms < 0 or capacity < 2 or not 0 < rating <= 5:
        return None
    try:
        amenities = json.loads(row["amenities"])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(amenities, list) or not all(isinstance(value, str) for value in amenities):
        return None
    return Listing(row["id"], description, values, frozenset(_canonical(item) for item in amenities))


def _uci_listing(row: dict[str, str]) -> Listing | None:
    description = row["body"].strip()
    amenity_text = row["amenities"].strip()
    if (row["category"] != "housing/rent/apartment" or row["currency"].upper() != "USD"
            or row["price_type"].strip().casefold() != "monthly"
            or _canonical(description) in _MISSING or _canonical(amenity_text) in _MISSING):
        return None
    values = tuple(_number(row[field]) for field in ("price", "square_feet", "bedrooms", "bathrooms"))
    if not all(map(math.isfinite, values)) or values[0] <= 0 or values[1] <= 0 or min(values[2:]) < 0:
        return None
    amenities = frozenset(value for item in amenity_text.split(",") if (value := _canonical(item)) not in _MISSING)
    return Listing(row["id"], description, values, amenities) if amenities else None


def _city_parts(city: str) -> tuple[str, str | None]:
    name, _, state = city.partition(",")
    choices = {"dallas": "tx", "denver": "co", "los angeles": "ca"}
    return _canonical(name), _canonical(state) or choices.get(_canonical(name))


@lru_cache(maxsize=6)
def _load_pool(dataset: str, path: Path, city: str, source_sha256: str) -> tuple[tuple[Listing, ...], dict]:
    reader = _read_london(path) if dataset == "london" else _read_uci(path)
    parse = _london_listing if dataset == "london" else _uci_listing
    city_name, city_state = _city_parts(city)
    ids: set[str] = set()
    fingerprints: set[tuple] = set()
    listings = []
    observed_states: set[str] = set()
    original_count = in_city_count = eligible_count = invalid_ids = duplicate_ids = duplicate_posts = 0
    for row in reader:
        original_count += 1
        if dataset == "uci":
            if _canonical(row["cityname"]) != city_name or (city_state and _canonical(row["state"]) != city_state):
                continue
            observed_states.add(_canonical(row["state"]))
        in_city_count += 1
        listing = parse(row)
        if listing is None:
            continue
        eligible_count += 1
        if not listing.id.isdecimal():
            invalid_ids += 1
            continue
        if listing.id in ids:
            duplicate_ids += 1
            continue
        ids.add(listing.id)
        # Preserve identical templated descriptions if listing facts differ.
        signature = (_canonical(listing.description), listing.values, listing.amenities)
        if signature in fingerprints:
            duplicate_posts += 1
            continue
        fingerprints.add(signature)
        listings.append(listing)
    if not city_state and dataset == "uci" and len(observed_states) > 1:
        raise ValueError(f"The UCI city {city!r} appears in multiple states. Specify 'City, ST'.")
    if original_count != SOURCES[dataset].records:
        raise ValueError(f"Expected {SOURCES[dataset].records:,} source rows. Parsed {original_count:,}.")
    if not listings:
        raise ValueError(f"No eligible rows found for {dataset} city {city!r}")
    audit = {
        "source_sha256": source_sha256,
        "source_record_count": original_count,
        "city_record_count": in_city_count,
        "complete_eligible_before_deduplication": eligible_count,
        "invalid_id_count": invalid_ids,
        "duplicate_id_count": duplicate_ids,
        "duplicate_listing_fingerprint_count": duplicate_posts,
        "eligible_after_deduplication": len(listings),
    }
    return tuple(sorted(listings, key=lambda listing: int(listing.id))), audit


@lru_cache(maxsize=2)
def _description_rules(dataset: str) -> tuple:
    return tuple(tuple((name, re.compile(pattern, re.I)) for name, _, pattern in group)
                 for group in AMENITY_GROUPS[dataset].values())


def _description_bounds(description: str, rules: tuple) -> tuple[float, float, tuple[dict, ...]]:
    """Record affirmative cues with source spans. Unknown terms stay in bounds."""
    supporting = {}
    for clause in _CLAUSE.finditer(description):
        phrase = clause.group()
        if _AMBIGUOUS.search(phrase) or not _POSITIVE.search(phrase):
            continue
        for name, pattern in rules:
            match = pattern.search(phrase)
            if match is not None and name not in supporting:
                supporting[name] = {"amenity": name, "span": [clause.start() + match.start(), clause.start() + match.end()],
                                    "policy": "affirmative_listing_clause"}
    return len(supporting) / len(rules), 1.0, tuple(supporting.values())


def _normalize(values: np.ndarray, features: tuple) -> tuple[np.ndarray, dict]:
    low = np.array([field[1] for field in features], dtype=np.float64)
    high = np.array([field[2] for field in features], dtype=np.float64)
    clipped = np.clip((values - low) / (high - low), 0.0, 1.0)
    cost = np.array([field[3] == "cost" for field in features])
    clipped[:, cost] = 1.0 - clipped[:, cost]
    counts = {field[0]: {"lower": int(np.sum(values[:, column] < low[column])),
                         "upper": int(np.sum(values[:, column] > high[column]))}
              for column, field in enumerate(features)}
    return clipped, counts


def load_catalog(dataset: str, n: int, seed: int, cache_dir: Path, *, city: str | None = None,
                 input_mode: str = "structured") -> RentalCatalog:
    """Download and verify one snapshot, then return a deterministic catalog sample."""
    if dataset not in SOURCES or input_mode not in {"structured", "listing_text"}:
        raise ValueError("Use dataset london or uci and input_mode structured or listing_text")
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 2:
        raise ValueError("Catalog size must be an integer >= 2")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    city = city or ("London" if dataset == "london" else "Dallas")
    if dataset == "london" and _canonical(city) != "london":
        raise ValueError("The pinned Inside Airbnb snapshot is for London only")
    if not _city_parts(city)[0]:
        raise ValueError("A nonempty rental city is required")

    source = SOURCES[dataset]
    start = time.perf_counter()
    path, source_cached = _ensure_source(source, Path(cache_dir).resolve())
    source_seconds = time.perf_counter() - start
    preprocess_start = time.perf_counter()
    cache_hits_before = _load_pool.cache_info().hits
    pool, audit = _load_pool(dataset, path, city, source.sha256)
    parsed_pool_cached = _load_pool.cache_info().hits > cache_hits_before
    if len(pool) < n:
        raise ValueError(f"Only {len(pool):,} eligible {city} listings remain after filtering and deduplication. Requested {n:,}.")
    selected = tuple(pool[index] for index in np.random.default_rng(seed).permutation(len(pool))[:n])
    numeric_features = NUMERIC_FEATURES[dataset]
    group_names, groups = tuple(AMENITY_GROUPS[dataset]), tuple(AMENITY_GROUPS[dataset].values())
    numeric, clipping = _normalize(np.asarray([listing.values for listing in selected], dtype=np.float64), numeric_features)
    amenity_scores = np.array([
        [sum(bool(listing.amenities.intersection(aliases)) for _, aliases, _ in group) / len(group) for group in groups]
        for listing in selected
    ], dtype=np.float64)
    gold = np.column_stack((numeric, amenity_scores))
    lower, upper = gold.copy(), gold.copy()
    evidence: list[tuple[dict, ...]] = [()] * n
    if input_mode == "listing_text":
        rules = _description_rules(dataset)
        for index, listing in enumerate(selected):
            entry = []
            for offset, (group, rule) in enumerate(zip(group_names, rules), start=len(numeric_features)):
                lower[index, offset], upper[index, offset], occurrences = _description_bounds(listing.description, rule)
                entry.extend({"feature": group, **occurrence} for occurrence in occurrences)
            evidence[index] = tuple(entry)

    observed = (lower + upper) / 2.0
    known = lower == upper
    for matrix in (observed, gold, lower, upper, known):
        matrix.setflags(write=False)
    ids = tuple(listing.id for listing in selected)
    meta = {
        **audit,
        "dataset": dataset,
        "city": city,
        "source_url": source.url,
        "source_filename": source.filename,
        "source_cache_hit": source_cached,
        "parsed_pool_cache_hit": parsed_pool_cached,
        "input_mode": input_mode,
        "n": int(n),
        "seed": int(seed),
        "ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "normalization": {name: {"lower": low, "upper": high, "direction": direction, "unit": unit}
                          for name, low, high, direction, unit in numeric_features},
        "selected_clipping_counts": clipping,
        "amenity_checklists": {name: [item[0] for item in group] for name, group in zip(group_names, groups)},
        "structured_amenity_definition": "fraction of checklist amenities reported in the listing field",
        "text_amenity_definition": None if input_mode == "structured" else
            "affirmative original-description spans support a lower bound. Other mentions stay unknown. "
            "Point learners receive the interval midpoint. Text cues are heuristic and do not certify catalog facts.",
        "uncertain_feature_cells": int(np.count_nonzero(~known)),
        "input_envelope_contains_reference_for_evaluation": bool(np.all((gold >= lower) & (gold <= upper))),
        "source_seconds": source_seconds,
        "preprocess_seconds": time.perf_counter() - preprocess_start,
    }
    names = tuple(field[0] for field in numeric_features) + group_names
    return RentalCatalog(observed, gold, names, ids, tuple(listing.description for listing in selected),
                         meta, lower, upper, known, tuple(evidence))
