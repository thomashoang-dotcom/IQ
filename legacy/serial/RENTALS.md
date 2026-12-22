# Restore historical rental inputs

Use this only for the historical IQ–AMPLe study. The v15 CPU studies and proof checks use supplied numerical fixtures. They work without these downloads.

## Sources

Both datasets are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain each file once and retain a local cache. The source parser verifies both file hashes in [rental_data.py](rental_data.py). A different survey date or a repacked file will fail the check.

| Source | Local filename in the cache |
| --- | --- |
| Inside Airbnb, Housing Justice Data Lab. [London detailed listings, 17 September 2026](https://data.insideairbnb.com/united-kingdom/england/london/2026-09-17/data/listings.csv.gz). See the [provider’s data policies](https://insideairbnb.com/data-policies/) for archive requests. | `inside_airbnb_london_2026-09-17.csv.gz` |
| UCI Machine Learning Repository. [Apartment for Rent Classified, 2019](https://doi.org/10.24432/C5X623). Use the [outer ZIP](https://archive.ics.uci.edu/static/public/555/apartment+for+rent+classified.zip) containing the 100K archive. | `uci_apartment_for_rent.zip` |

The original parser selects eligible London, Dallas and Denver rows, removes duplicates, normalizes four numeric benefits and constructs two amenity scores. For the text view it extracts affirmative cues and uses interval midpoints. The rebuilt files include source identifiers, short cue excerpts and offsets. Keep them and the download cache private and outside commits.

## Build and check

Work in a private copy of this folder under Linux with Python 3.12, NumPy, SciPy and threadpoolctl installed. Use a cache outside the repository. If both files are already cached under the names above, run the following commands from the folder containing `catalogs.py`.

```bash
python -m pip install py7zr==1.1.0
python -B rebuild_rentals.py --cache "$HOME/iq-rental-cache"
python -B rebuild_rentals.py --check
```

To let the existing parser retrieve missing files on your behalf, add `--download` to the second command. If a source has moved, request the pinned snapshot from its provider. No other snapshot is interchangeable.

The builder takes the largest sampled prefix for each of three seeds per city from `datasets/origins.json.xz`. It preserves the original order for every shorter prefix. It verifies the uncompressed JSON against the archived digest before writing each of `London.json.xz`, `Dallas.json.xz` and `Denver.json.xz` under `datasets/`. Existing files must match. To compare the two feature views and extracted spans against the cached inputs, run the additional source audit.

```bash
python -B -c 'from pathlib import Path; import catalogs; print(catalogs.audit_rental_sources(Path.home() / "iq-rental-cache"))'
```

The packaging check reproduced all three JSON digests from the archived parsed cases. It did not fetch fresh copies of the provider archives.
