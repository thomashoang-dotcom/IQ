"""Run the v23 offline accounting checks with stock Python 3.10+."""
from pathlib import Path
import hashlib
import subprocess
import sys

BASE = Path(__file__).resolve().parent

def execute(script, *args):
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", script, *args],
                            cwd=BASE, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise SystemExit(f"{script} failed.\n{result.stdout}\n{result.stderr}")
    return result

def compare(actual, path):
    if actual != (BASE / path).read_text(encoding="utf-8"):
        raise SystemExit(f"Reconstructed output differs from {path}.")
    print(f"Matched {path}", flush=True)

def main():
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10+ with assertions enabled.")
    entries = (BASE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        f = BASE / name
        if f.is_symlink() or not f.resolve().is_relative_to(BASE) or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Unexpected file or checksum mismatch for {name}")
    print(f"v23 | {len(entries):,} files match SHA256SUMS", flush=True)
    summary = execute("summary.py")
    compare(summary.stdout, "results.csv")
    compare(summary.stderr, "totals.txt")
    compare(execute("audit_unresolved.py").stdout, "followup.csv")
    compare(execute("verify_selector_v22.py", "..").stdout, "selector_results.txt")
    print(execute("check_language.py", "..").stdout, end="")
    print(execute("archived/verify.py").stdout, end="")
    print("v23 accounting checks passed. For full mathematical replay see v23/README.md.")

if __name__ == "__main__":
    main()
