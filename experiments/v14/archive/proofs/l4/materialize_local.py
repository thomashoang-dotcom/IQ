"""Reconstruct the nine observed L4 input matrices and copy the signed answers.
Only an empty directory, Python 3 and NumPy are required. No model is launched.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from hashlib import sha256
import json
from restore_inputs import materialize

if len(sys.argv) != 2:
    raise SystemExit("Usage: python materialize_local.py /path/to/new/cache")
base = Path(__file__).resolve().parent
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
digests = json.loads((base / 'transcript_sha256.json').read_text())
if len(digests) != 9:
    raise ValueError('missing case')
for case, expected in sorted(digests.items()):
    name = case + '.json'
    raw = (base / 'recorded' / name).read_bytes()
    info = json.loads(raw)
    if info['case'] != case or sha256(raw).hexdigest() != expected:
        raise ValueError('corrupt record ' + case)
    sidecar = dest / name
    if sidecar.exists() and sidecar.read_bytes() != raw:
        raise ValueError('conflicting cached record ' + case)
    if not materialize(info, dest):
        raise ValueError('array digest mismatch ' + case)
    if not sidecar.exists():
        sidecar.write_bytes(raw)
