"""Run the serial benchmark in a private, newly staged directory."""
import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

app = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("action", choices=("preflight", "ab", "c", "report"))
parser.add_argument("work", type=Path)
parser.add_argument("--full", action="store_true")
args = parser.parse_args()
work = args.work.resolve()
if work.is_relative_to(app):
    parser.error("Select a working directory outside the staged code")
work.mkdir(parents=True, exist_ok=True)
scope = "full" if args.full else "smoke"
if args.action == "c" and not args.full:
    parser.error("Phase C is enabled only with --full and requires model downloads")
paths = [p for p in app.rglob("*") if p.is_file() and (p.suffix in {".py", ".csv", ".gz", ".xz", ".json"} or p.name == "IQ_SOURCE_LICENSE")]
archive = work / "source.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(paths):
        item = zipfile.ZipInfo(p.relative_to(app).as_posix())
        z.writestr(item, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", MPLBACKEND="Agg",
           CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
           NUMEXPR_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
subprocess.run([sys.executable, "-B", "study.py", args.action, "--root", work / "run",
                "--dest", work / "results.zip", "--cache", work / "cache", "--source", archive,
                "--scope", scope, "--c-scope", "all" if args.full else "off", "--threads", "2"],
               cwd=app, env=env, check=True)
