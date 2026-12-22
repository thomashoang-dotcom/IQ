"""Run the historical NYC experiment in a private, staged directory."""
import argparse
import hashlib
from pathlib import Path
from nyc_checks import preflight
from nyc_runner import preset, run

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("result", type=Path)
parser.add_argument("--full", action="store_true", help="Run all methods including EA and AA with GPU IQ")
args = parser.parse_args()
if args.result.resolve().is_relative_to(here):
    parser.error("Use a result folder outside the staged code")
cfg = preset("full" if args.full else "smoke")
cfg.update(iq_backend="qwen-gpu" if args.full else "template", execution_mode="parallel" if args.full else "serial",
           max_workers=5 if args.full else 1)
if args.full:
    from nyc_icde import _sources
    _sources(here / "icde_source" / "author")
preflight()
identity = hashlib.sha256()
for path in sorted(here.rglob("*")):
    if path.is_file() and path.suffix in (".py", ".json", ".gz", ".csv", ".ipynb"):
        identity.update(path.relative_to(here).as_posix().encode() + b"\0")
        identity.update(hashlib.sha256(path.read_bytes()).digest())
print(run(cfg, args.result, identity.hexdigest(), methods=None if args.full else ["IQ","IOD","AMPLe"],
          execution_mode=cfg["execution_mode"], max_workers=cfg["max_workers"]))
