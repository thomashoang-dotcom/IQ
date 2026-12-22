"""Full 2024 NYC catalog with an independent, evaluator-only 2023 sample."""

from collections import Counter
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from nyc_data import RAW_NAMES, ROW_COUNT, SOURCES, SOURCE_PAGE, load_catalog, numeric, read_snapshot


HERE = Path(__file__).resolve().parent
HOLDOUT_CSV = "nyc_holdout_2023.csv"
HOLDOUT_PROVENANCE = "nyc_holdout_2023_provenance.json"
HOLDOUT_COUNT = 128
HOLDOUT_SHA256 = "a95903c5336efb6c242cc20056912b3f35163465fba488adf4ff57ea92944b30"
URL_PREFIX = "https://www.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/"
WORKBOOK_HASHES_2023 = {
    "manhattan": "fba9da2ebf2f71dc9f25d04c3d74787ea200517cd5d6e9620b6c6b5cadb3c766",
    "bronx": "8693c76f2c4db4737a625ed7e96e07039973116d96a089b39cdf685409297617",
    "brooklyn": "a96b0f9a4417e549e63080e2186f91a19e751e10ef03833d92e10245c8715129",
    "queens": "920965914abdbdb163abaa2dfc9a630b79df48def3bb69c1ba1b30b024c3a594",
    "staten_island": "a1785db4a860715e66e9372f1d9b3583dae5c22434e3852ad71c2a018c57f7e1",
}
ORDER_PREFIX = "IQ-NYC-independent-holdout-2023-v1|"


def _sample_order(bbl):
    return hashlib.sha256((ORDER_PREFIX + bbl).encode("ascii")).digest(), bbl


def _transform(reference, new_rows):
    """Apply the original population midrank using only the 2024 reference."""
    result = np.empty(new_rows.shape, dtype=np.float64)
    for j, col in enumerate(reference.T):
        ordered = np.sort(col)
        low = np.searchsorted(ordered, new_rows[:, j], side="left")
        high = np.searchsorted(ordered, new_rows[:, j], side="right")
        result[:, j] = (low + high) / (2.0 * len(reference))
    result[:, 0] = 1.0 - result[:, 0]
    return result


def full_catalog_for(catalog_seed=202412, holdout_count=HOLDOUT_COUNT):
    """Return all eligible 2024 rows plus an evaluator-only 2023 holdout.

    The five return values match nyc_runner.catalog_for. No 2024 sale is
    reserved. Hash-based 2023 test ordering is independent of catalog_seed.
    """
    if (isinstance(holdout_count, bool) or not isinstance(holdout_count, (int, np.integer))
            or not 1 <= holdout_count <= HOLDOUT_COUNT):
        raise ValueError("Choose 1–128 rows from the frozen external 2023 sample")
    X, ids, names = load_catalog(None, seed=catalog_seed)
    reference, reference_ids = read_snapshot()
    if len(X) != ROW_COUNT or len(set(ids)) != ROW_COUNT or set(ids) != set(reference_ids):
        raise ValueError("Full 2024 eligible inventory is incomplete")
    payload = (HERE / HOLDOUT_CSV).read_bytes()
    meta = json.loads((HERE / HOLDOUT_PROVENANCE).read_bytes())
    if not (hashlib.sha256(payload).hexdigest() == meta["sample_csv_sha256"] == HOLDOUT_SHA256):
        raise ValueError("Frozen 2023 sample checksum mismatch")
    reader = csv.reader(io.StringIO(payload.decode("ascii")))
    if tuple(next(reader)) != ("parcel_id", *RAW_NAMES):
        raise ValueError("Unexpected external sample columns")
    holdout = list(reader)
    test_ids = [row[0] for row in holdout]
    if (len(holdout) != HOLDOUT_COUNT or len(set(test_ids)) != HOLDOUT_COUNT
            or set(test_ids).intersection(ids) or sorted(test_ids, key=_sample_order) != test_ids):
        raise ValueError("External sample IDs overlap, repeat, or have changed order")
    raw = np.asarray([row[1:] for row in holdout[:holdout_count]], dtype=np.float64)
    if raw.shape != (holdout_count, 4) or not np.isfinite(raw).all():
        raise ValueError("Incomplete raw 2023 features")
    external = _transform(reference, raw)
    X.setflags(write=False)
    external.setflags(write=False)
    return X, ids, list(names), external, test_ids[:holdout_count]


def _official_rows(path, borough, year, expected_hash):
    """Yield dated sale rows from one pinned official workbook; rebuild only."""
    import openpyxl

    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"NYC workbook checksum mismatch: {path.name}")
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.values
        header = next(row for row in rows if row[0] == "BOROUGH")
        header = [re.sub(r"\s+", " ", str(x)).strip() for x in header]
        columns = ("BOROUGH", "BLOCK", "LOT", "BUILDING CLASS CATEGORY",
                   "RESIDENTIAL UNITS", "COMMERCIAL UNITS", "LAND SQUARE FEET",
                   "GROSS SQUARE FEET", "YEAR BUILT", "SALE PRICE", "SALE DATE")
        offsets = [header.index(k) for k in columns]
        for raw in rows:
            b, block, lot, category, units, commercial, land, gross, built, price, sold = (
                raw[i] for i in offsets)
            if not isinstance(sold, date) or sold.year != year:
                continue
            b, block, lot = map(numeric, (b, block, lot))
            if b != borough or not (block.is_integer() and lot.is_integer()
                                    and 0 < block <= 99999 and 0 < lot <= 9999):
                raise ValueError(f"Invalid BBL on dated row in {path.name}")
            yield (f"{borough}{int(block):05d}{int(lot):04d}", str(category).strip()[:2],
                   numeric(units), numeric(commercial), numeric(land), numeric(gross),
                   numeric(built), numeric(price))
    finally:
        workbook.close()


def rebuild_external(raw_dir, output_dir):
    """Recreate the external 128-parcel sample from the ten official XLSX files.

    Use the names and URLs recorded in the shipped provenance. Full-catalog
    runs read only the compact included CSV and never need these workbooks.
    """
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    all_2024, selected_2023, by_borough, workbooks = set(), {}, {}, {}
    for borough, (code, hash_2024) in SOURCES.items():
        counts = Counter()
        for year, digest in ((2024, hash_2024), (2023, WORKBOOK_HASHES_2023[borough])):
            filename = f"{year}_{borough}.xlsx"
            workbooks[filename] = {"url": f"{URL_PREFIX}{year}/{filename}", "sha256": digest}
            frequency, values = Counter(), {}
            for bbl, category, units, commercial, land, gross, built, price in _official_rows(
                    raw_dir / filename, code, year, digest):
                counts[f"dated_{year}"] += 1
                if year == 2024:
                    all_2024.add(bbl)
                    continue
                if category not in {"01", "02", "03"}:
                    continue
                counts["class_eligible_2023"] += 1
                if not (commercial == 0 and 1 <= units <= 3):
                    continue
                counts["unit_eligible_2023"] += 1
                if not (land > 0 and gross > 0 and 1600 <= built <= 2023):
                    continue
                counts["area_year_eligible_2023"] += 1
                if price < 100000 or not np.isfinite(price):
                    continue
                counts["price_eligible_2023"] += 1
                frequency[bbl] += 1
                values[bbl] = (price, gross, land, built)
            if year == 2023:
                single = {bbl: row for bbl, row in values.items() if frequency[bbl] == 1}
                counts["single_qualifying_sale_2023"] = len(single)
                selected_2023.update(single)
        by_borough[borough] = dict(sorted(counts.items()))
    pool = sorted(set(selected_2023) - all_2024, key=_sample_order)
    chosen = pool[:HOLDOUT_COUNT]
    if len(chosen) != HOLDOUT_COUNT or set(chosen).intersection(all_2024):
        raise ValueError("Independent 2023 holdout construction failed")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / HOLDOUT_CSV
    with csv_path.open("w", encoding="ascii", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(("parcel_id", *RAW_NAMES))
        for bbl in chosen:
            writer.writerow((bbl, *(format(x, ".17g") for x in selected_2023[bbl])))
    metadata = {
        "landing_page": SOURCE_PAGE, "source_year": 2023, "catalog_year": 2024,
        "purpose": "Offline evaluation of the fitted utility on separate parcels",
        "filters": "Same as 2024; transaction and latest eligible year built are 2023.",
        "exclusion": "Exclude every BBL with any dated 2024 sale in the five raw city workbooks.",
        "ordering": f"Sort by SHA-256 of ASCII '{ORDER_PREFIX}' plus BBL, then BBL. Use the first 128.",
        "normalization": "Midranks against the entire frozen 2024 eligible catalog for all four features, complementing price. Never refit on 2023.",
        "counts_by_borough": by_borough, "distinct_bbl_all_2024_sales": len(all_2024),
        "single_qualifying_sale_2023": len(selected_2023),
        "excluded_due_to_any_2024_sale": len(selected_2023) - len(pool),
        "independent_2023_pool": len(pool), "sample_count": len(chosen),
        "sample_counts_by_borough_code": dict(sorted(Counter(bbl[0] for bbl in chosen).items())),
        "sample_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "workbooks": workbooks,
    }
    (output_dir / HOLDOUT_PROVENANCE).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate the independent 2023 holdout")
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(rebuild_external(args.raw_dir, args.output_dir), indent=2))
