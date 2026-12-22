"""Restore the historical three-experiment rental inputs from official sources.

The standard IQ v15 verification and CPU studies do not call this tool.
Run beside catalogs.py in a private working copy. Keep local data out of Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import tempfile

from rental_data import SOURCES
from v4_rental_inputs import RentalCase, load_case

DATA = Path(__file__).resolve().parent / "datasets"
# SHA-256 of JSON after decompression, independent of the host liblzma version.
EXPECTED = {
    "London": "82c8836f89018b48a94882f4dbb6ceff6814fe6080dbbda23995dd8a44f21202",
    "Dallas": "9612b4515bbc4aeb28304b6567ee6534eb8859584201d5e434f2ecea810c5f8a",
    "Denver": "0607d25ecb2545432e685fe78b2afb414387cabbc07a37dd59ba11334433d61f",
}
SOURCE_FIELDS = (
    "source_url", "source_filename", "source_sha256", "source_record_count",
    "feature_schema", "amenity_checklists", "normalization", "text_amenity_definition",
    "structured_amenity_definition", "eligible_after_deduplication",
)


def build(city: str, specs: list[dict], cache: Path) -> bytes:
    """Restore one union of the three maximum city prefixes in numeric ID order."""
    records = {}
    by_seed = {}
    metadata = None
    for spec in specs:
        if (spec["city"] != city or spec["truth"] != "linear"
                or spec["input_mode"] != "listing_text"
                or spec["n"] != (15000 if city == "London" else 1000)):
            continue
        case = RentalCase(**{k: spec[k] for k in RentalCase.__annotations__})
        prepared = load_case(case, cache)
        data = prepared.metadata
        current = {k: data[k] for k in SOURCE_FIELDS}
        if metadata is not None and metadata != current:
            raise ValueError(f"Metadata drift for {city}")
        metadata = current
        mentions = {r["listing_id"]: r["mentions"] for r in data["description_evidence"]}
        by_seed[spec["seed"]] = prepared.catalog.ids
        for i, key in enumerate(prepared.catalog.ids):
            row = [key, *prepared.oracle.gold_X[i].tolist(),
                   *prepared.catalog.X[i, 4:].tolist(), mentions.get(key, [])]
            if records.setdefault(key, row) != row:
                raise ValueError(f"Conflicting features in {city}")
    if sorted(by_seed) != [73137, 73139, 73141]:
        raise ValueError(f"Unexpected case list for {city}")
    keys = sorted(records, key=int)
    index = {key: i for i, key in enumerate(keys)}
    prefix = {str(s): [index[k] for k in by_seed[s]] for s in sorted(by_seed)}
    payload = {"source": metadata, "rows": [records[k] for k in keys], "prefix": prefix}
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def validate(city: str, raw: bytes) -> None:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED[city]:
        raise ValueError(f"{city} differs from the recorded JSON. Observed SHA-256 {digest}")
    print(f"{city} verified  {digest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Private directory for the two provider files")
    parser.add_argument("--download", action="store_true", help="Fetch missing files once from the pinned URLs")
    parser.add_argument("--check", action="store_true", help="Only validate the existing three local files")
    args = parser.parse_args()
    if args.check and (args.download or args.cache):
        parser.error("Use --check alone.")
    if not args.check and args.cache is None:
        parser.error("Pass --cache PATH to build inputs, or --check for existing inputs.")
    targets = {city: DATA / (city + ".json.xz") for city in EXPECTED}
    for city, path in targets.items():
        if args.check or path.exists():
            validate(city, lzma.decompress(path.read_bytes()))
    if args.check or all(p.exists() for p in targets.values()):
        return
    with lzma.open(DATA / "origins.json.xz", "rt", encoding="utf-8") as stream:
        specs = [r["spec"] for r in json.load(stream)["originals"]]
    pending = {}
    for city, path in targets.items():
        if path.exists():
            continue
        source = SOURCES["london" if city == "London" else "uci"]
        if not args.download and not (args.cache / source.filename).is_file():
            parser.error(f"Place {source.filename} in {args.cache} or opt in with --download.")
        raw = build(city, specs, args.cache)
        validate(city, raw)
        pending[path] = lzma.compress(raw)
    # Publish validated files locally without overwriting pre-existing files.
    with tempfile.TemporaryDirectory(dir=DATA) as work:
        for path, compressed in pending.items():
            staged = Path(work) / path.name
            staged.write_bytes(compressed)
            os.link(staged, path)


if __name__ == "__main__":
    main()
