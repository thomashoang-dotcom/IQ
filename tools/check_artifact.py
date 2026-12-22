"""Check the released files, notebook and two exported runs. Standard library only."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
VAL = ROOT / "validation"
BOOK = ROOT / "notebooks/IQ_v20_Reproduction.ipynb"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_file(base, rel, expected):
    name = PurePosixPath(rel)
    target = base / name
    require(name.parts and not name.is_absolute() and ".." not in name.parts
            and "\\" not in rel and target.resolve().is_relative_to(base.resolve())
            and not target.is_symlink(), f"Unsafe entry {rel}")
    require(digest(target) == expected, f"Checksum mismatch in {target.relative_to(ROOT)}")


def manifest(root):
    names = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(name not in names, f"Duplicate checksum entry {name}")
        check_file(root, name, expected)
        names.add(name)
    return names


def release_bytes():
    # Extract the literal strings without executing any notebook cells.
    cells = read(BOOK)["cells"]
    ids = [c["id"] for c in cells]
    require(len(set(ids)) == len(ids), "Duplicate notebook cell ID")
    pieces = []
    for cell in cells:
        if not re.fullmatch(r"payload-\d+", cell["id"]):
            continue
        node = ast.parse("".join(cell["source"])).body[0].value
        require(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "part" and len(node.args) == 2, "Unexpected payload cell")
        require(ast.literal_eval(node.args[0]) == len(pieces) + 1, "Part out of order")
        pieces.append(base64.b64decode(ast.literal_eval(node.args[1]), validate=True))
    return b"".join(pieces)


def check_run(mode, count, release_sha):
    run = VAL / mode
    job = run / "job"
    identity = read(run / "identity.json")
    runtime = read(job / "runtime.json")
    require(identity["mode"] == runtime["mode"] == mode, f"Wrong mode in {run}")
    require(identity["sha256"] == release_sha, f"Wrong notebook release in {mode}")
    require(runtime["sha256sums"] == digest(EXP / "SHA256SUMS"), "Experiment release differs")
    require(runtime["python_packages"] == identity["packages"], "Inconsistent environment")
    saved = read(run / "complete.json")["files"]
    for name, expected in saved.items():
        check_file(job, name, expected)
    stages = read(job / "complete.json")
    require(len(stages) == count, f"Incomplete {mode} run")
    for stage, expected in stages.items():
        receipt = f"_checks/{stage}.json"
        check_file(job, receipt, expected)
        record = read(job / receipt)
        check_file(job, "_logs/" + record["log"], record["log_sha256"])
        for name, h in record["files"].items():
            check_file(job, name, h)
    print(f"{mode} | {count} stage receipts and logs match the recorded run")


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or later.")
    checked = manifest(ROOT)
    print(f"Repository | {len(checked)} files match SHA256SUMS")
    reference = manifest(EXP)
    original = read(VAL / "origins.json")
    for file in (BOOK, ROOT / "notebooks/IQ_v20_Compact.ipynb"):
        require(digest(file) == original[file.name]["source_sha256"], f"Changed {file.name}")
    payload = release_bytes()
    sha256 = sha(payload)
    require(sha256 == original["IQ_v20_Experiments_and_Proofs.zip"]["source_sha256"],
            "Embedded archive differs from the recorded release")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and set(names) == reference | {"SHA256SUMS"},
                "Notebook and experiment manifest list different files")
        for name in names:
            require(z.read(name) == (EXP / name).read_bytes(), f"Notebook differs at {name}")
    print(f"Notebook | all {len(names)} files match experiments/ byte for byte")
    for mode, count in (("smoke", 12), ("verify", 42), ("new", 6)):
        check_run(mode, count, sha256)
    print("Artifact integrity passed. Use experiments/run.py verify to replay the evidence.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Artifact check failed. {error}") from error
