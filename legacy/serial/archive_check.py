"""Evaluator-only comparison against frozen v4 serial and NYC decisions.

The archive stores hashes and 32 evenly spaced score probes per endpoint.
It contains no timing values, user profiles, model weights or saved answers.
Passing a probe check does not prove equality of every score in the catalog.
"""
from functools import lru_cache
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

PROBES = 32
TOLERANCE = 1e-8


@lru_cache(maxsize=1)
def _references():
    with lzma.open(Path(__file__).with_name("archive_refs.json.xz"), "rt",
                   encoding="utf-8") as stream:
        doc = json.load(stream)
    if doc["format"] != 1 or doc["probes"] != PROBES or len(doc["records"]) != 477:
        raise ValueError("Unexpected historical reference format or size")
    return doc["records"]


def _digest(values):
    if values is None:
        return None
    # Explicit fixed-width integers make hashes independent of Python JSON formatting.
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def _index_hash(idx, *, ordered=False):
    if idx is None:
        return None
    array = np.asarray(idx)
    if array.ndim != 1:
        raise ValueError("Decision records must be one-dimensional")
    if array.dtype.kind == "b":
        if ordered:
            raise ValueError("Ordered Top-10 requires row positions")
        array = np.flatnonzero(array)
    if array.size and array.dtype.kind not in "iu":
        raise ValueError("Decision indices must be integers")
    return _digest(array if ordered else np.sort(array))


def _trace_hash(transcript):
    data = []
    for r in transcript:
        choice = r["answer"]
        if isinstance(choice, str):
            choice = {"A": 1, "B": -1, "tie": 0}[choice]
        if choice not in (-1, 0, 1):
            raise ValueError("Expected a signed comparison choice")
        data.append([r["i"], r["j"], choice])
    return _digest(data)


def _sample(scores):
    # The catalogs all contain at least 128 rows. Include first and last.
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite score vector")
    return a[np.linspace(0, len(a) - 1, min(PROBES, len(a)), dtype=int)]


def compare(case_id, method, turn, transcript, scores, top10, point, empirical, outer):
    """Check an already scored endpoint. Inputs use zero-based catalog positions.

    Only unmodified v4 case IDs for AMPLe at 14/15 and IQ-Full at 15 have
    references. The empirical and outer-set comparisons are separate from
    the primary match. An absent reference or omitted check has value None.
    """
    fields = ("match", "trace_match", "point_match", "top10_match", "score_match",
              "probe_count", "max_abs_error", "empirical_match", "outer_match")
    out = {f"archive_{field}": None for field in fields}
    out["archive_available"] = False
    entry = _references().get(f"{case_id}|{method}|{int(turn)}")
    if entry is None:
        return out
    out["archive_available"] = True
    out["archive_trace_match"] = _trace_hash(transcript) == entry["trace"]
    for field, actual in (("top10", top10), ("point", point),
                          ("empirical", empirical), ("outer", outer)):
        if actual is not None and entry.get(field) is not None:
            out[f"archive_{field}_match"] = (
                _index_hash(actual, ordered=field == "top10") == entry[field])
    out["archive_score_match"] = False
    out["archive_probe_count"] = 0
    if scores is not None and np.shape(scores) == (entry["n"],) and np.isfinite(scores).all():
        delta = np.abs(_sample(scores) - entry["scores"])
        maximum = float(delta.max())
        out.update(archive_probe_count=len(delta), archive_max_abs_error=maximum,
                   archive_score_match=maximum <= TOLERANCE)
    out["archive_match"] = all(out[f"archive_{field}_match"] is True
                               for field in ("trace", "top10", "point", "score"))
    return out
