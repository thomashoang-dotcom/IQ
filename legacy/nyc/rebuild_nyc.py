"""Build NYC inputs using workbook hashes from the historical experiment."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import nyc_data as sales
import nyc_full_catalog as holdout

app = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cache", type=Path)
parser.add_argument("--download", action="store_true", help="Download any missing official annual files")
args = parser.parse_args()
cache = args.cache.resolve()
cache.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    for borough, (_, hash24) in sales.SOURCES.items():
        for year, expected in ((2024, hash24), (2023, holdout.WORKBOOK_HASHES_2023[borough])):
            file = cache / f"{year}_{borough}.xlsx"
            if not file.exists() and args.download:
                with urlopen(f"{holdout.URL_PREFIX}{year}/{file.name}", timeout=120) as response:
                    raw = response.read()
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Provider bytes changed for {file.name}")
                file.write_bytes(raw)
            if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Wrong workbook for {file.name}")
        shutil.copyfile(cache / f"2024_{borough}.xlsx", Path(tmp, f"{borough}.xlsx"))
    sales.build(tmp, app)
holdout.rebuild_external(cache, app)
print("Validated NYC catalog and held-out sample", [a.shape for a in holdout.full_catalog_for() if hasattr(a, "shape")])
