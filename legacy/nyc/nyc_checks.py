"""Offline notebook preflight and read-only audit of a completed NYC run."""

from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nyc_data import FEATURE_NAMES, load_catalog
from nyc_metrics import score_case, self_test
from nyc_runner import (METHODS, accounting, array_id, catalog_for, digest, file_sha,
                        make_respondent, plain, read_json, utility, validate_submission)


def _check(condition, description):
    if not condition:
        raise ValueError(f"NYC preflight: {description}")


def _oracle_fixture():
    # At epsilon=1/4, .80 qualifies exactly and .79 does not.
    scores = np.array([1.0, .80, .79, .40])
    case = {"case_id": "known", "dataset": "four-score fixture", "family": "linear", "n": 4}
    result = {"status": "completed", "outputs": {"point_set": [0, 1, 2]},
              "recommendation": 2, "charges": {"charged_turns": 15, "comparisons": 14}}
    s = score_case(case, scores, {"IQ": result}, .25)
    _check(s["target_indices"] == [0, 1], "multiplicative boundary is wrong")
    point = next(row for row in s["sets"] if row["output"] == "point_set")
    _check(point["recall"] == 1 and point["precision"] == 2 / 3 and
           math.isclose(point["alpha"], .0125, abs_tol=1e-14), "known covered set failed")
    rec = s["recommendations"][0]
    _check(not rec["hit"] and math.isclose(rec["relative_regret"], .21),
           "native recommendation must use full-catalog relative regret")
    _check(self_test(), "zero optimum, empty and failed outputs, joint coverage or export")
    return {"targets": [0, 1], "precision": point["precision"], "recall": 1.0,
            "covered_alpha": point["alpha"], "relative_regret": rec["relative_regret"],
            "extra_checks": ["zero optimum", "empty and failed outputs", "joint-only alpha",
                             "partial IOD", "matched budgets and timing scopes"]}


def _public_iod():
    ids = ["x", "y", "z"]
    with TemporaryDirectory(prefix="nyc-check-iod-") as temp:
        journal = Path(temp) / "answers.json"
        ask, ledger = make_respondent("IOD", [1.0, .5, .5], np.array([.45, .30, .18, .07]),
                                      ids, [.5, 1.5], 8, journal)
        public = ask.initialize_iod()
        permitted = {"power_range", "mass_order", "reference", "ratio_lower", "ratio_upper",
                     "questions_total", "protocol", "ratio_edges", "exact_weights_disclosed",
                     "coordinate_powers_disclosed"}
        _check(set(public) <= permitted and public["questions_total"] == len(ledger) == 6
               and public["mass_order"] == [0, 1, 2, 3] and public["reference"] == 0
               and public["power_range"] == [.5, 1.5]
               and public["ratio_lower"] == [1., .5, .25, 0.]
               and public["ratio_upper"] == [1., .75, .5, .25],
               "IOD must receive only truthful elicited coarse initialization")
        _check(ask(0, 1) == "A" and ask(1, 2) == "tie", "choice orientation or exact tie")
        try:
            ask(0, 2)
        except RuntimeError:
            pass
        else:
            raise ValueError("IOD respondent exceeded its charged-turn budget")
        _check(read_json(journal) == ledger and accounting(ledger)["comparisons"] == 2,
               "IOD answer journal or charged count mismatch")
    return {"initialization": 6, "comparisons": 2, "tie": True, "cap_enforced": True}


def verify_saved(run_dir):
    """Check all five method receipts for each planned case, without altering the run."""
    folder = Path(run_dir)
    manifest = read_json(folder / "manifest.json")
    cfg = manifest["config"]
    totals = Counter()
    checked_cases = []
    for cid in manifest["planned_cases"]:
        base = folder / "cases" / cid
        ev, oracle = read_json(base / "evaluation.json"), read_json(base / "oracle.json")
        meta = ev["case"]
        cat = read_json(folder / "catalogs" / f"n{meta['n']}.json")
        X, ids = np.asarray(cat["X"]), cat["ids"]
        _check(ev["run_id"] == manifest["run_id"] and meta["case_id"] == cid
               and array_id(X) == cat["X_hash"] == meta["catalog_hash"]
               and digest(oracle) == ev["oracle_digest"]
               and digest([meta, ev["oracle_digest"], ids]) == ev["case_identity"],
               f"{cid}: case, catalog or oracle identity mismatch")
        scores = np.asarray(oracle["scores"])
        _check(np.allclose(utility(X, oracle["weights"], oracle["powers"]), scores,
                           rtol=0, atol=1e-12), f"{cid}: stored oracle diverges from utility")
        _check(set(ev["method_sha256"]) == set(METHODS), f"{cid}: five-method records incomplete")
        results = {}
        for m in METHODS:
            current = read_json(base / m / "current.json")
            path = base / m / current["file"]
            _check(current["sha256"] == file_sha(path) == ev["method_sha256"][m]
                   and current["identity"] == ev["case_identity"], f"{cid}/{m}: receipt mismatch")
            result = read_json(path)
            results[m] = result
            validate_submission(result, ids)
            ledger = result["answer_ledger"]
            _check(result["case_identity"] == ev["case_identity"] and
                   result["charges"] == accounting(ledger) and len(ledger) <= cfg["max_turns"],
                   f"{cid}/{m}: identity or answer count mismatch")
            if result["status"] in ("ok", "completed"):
                charges = result["charges"]
                if m == "IQ":
                    _check(charges["range_responses"] == charges["initialization_turns"] == 1
                           and charges["comparisons"] <= 14, f"{cid}: IQ charged interface")
                    journal = read_json(base / m / "native_progress.json")
                    payload = journal["payload"]
                    _check(digest(payload) == journal["payload_sha256"]
                           and digest(journal["recovery"]) == journal["recovery_sha256"]
                           and payload["identity"]["case"]["case_identity"] == ev["case_identity"],
                           f"{cid}: IQ checkpoint integrity or identity mismatch")
                    checkpoint_pairs = [(q["pair"], q["choice"]) for q in payload["history"]]
                    receipt_pairs = [([q["i"], q["j"]], {"A": 1, "B": -1, "tie": 0}[q["answer"]])
                                     for q in ledger if q["type"] == "pair"]
                    _check(checkpoint_pairs == receipt_pairs, f"{cid}: IQ checkpoint transcript")
                elif m == "IOD":
                    _check(charges["initialization_turns"] == X.shape[1] + 2 and
                           charges["range_responses"] == 1, f"{cid}: IOD charged initialization")
                elif m == "AMPLe":
                    _check(charges["comparisons"] == charges["charged_turns"] == 15 and
                           result["checkpoint14"]["answer_ledger"] == ledger[:14],
                           f"{cid}: AMPLe 14/15 checkpoint mismatch")
            for turn, entry in enumerate(ledger, 1):
                _check(entry["turn"] == turn, f"{cid}/{m}: nonsequential answer")
                if entry["type"] == "pair":
                    i, j = entry["i"], entry["j"]
                    answer = "A" if scores[i] > scores[j] else "B" if scores[j] > scores[i] else "tie"
                    _check(entry["id_a"] == ids[i] and entry["id_b"] == ids[j] and
                           entry["answer"] == answer, f"{cid}/{m}: feedback ID or sign mismatch")
            totals[result["status"]] += 1
        scored = score_case(meta, scores, results, cfg["epsilon"])
        target = np.flatnonzero((1 + cfg["epsilon"]) * scores >= max(scores) - 1e-12)
        _check(scored["target_indices"] == target.tolist(), f"{cid}: wrong oracle target")
        for pair in scored["pairs"]:
            if not pair["joint_coverage"]:
                _check(pair["iq_alpha"] is None and pair["comparator_alpha"] is None,
                       f"{cid}: alpha reported without joint coverage")
        for row in scored["recommendations"]:
            idx = row["recommended_index"]
            expected = (max(scores) - scores[idx]) / max(scores) if max(scores) > 0 else None
            _check((expected is None and row["relative_regret"] is None) or
                   (expected is not None and math.isclose(expected, row["relative_regret"], abs_tol=1e-12)),
                   f"{cid}: recommendation regret mismatch")
        for m in ("IQ", "IOD"):
            mask = results[m].get("outputs", {}).get("certified_outer")
            if mask is not None:
                _check(set(target) <= set(mask), f"{cid}/{m}: conditional outer missed a target")
        checked_cases.append({"case_id": cid, "target_size": len(target),
                              "method_statuses": {m: r["status"] for m, r in results.items()}})
    _check(len(checked_cases) > 0, "run contains no verified cases")
    return {"run_id": manifest["run_id"], "cases": checked_cases, "statuses": dict(totals)}


def preflight(run_dir=None):
    """Run offline checks. Pass a completed run directory to audit its five method records."""
    from nyc_ample import check_ample_parity
    from nyc_iq import POLICY_FILE, POLICY_SHA256
    from utility_compare.joint_policy import validate_joint_checkpoint

    X, ids, names, holdout, holdout_ids = catalog_for(32, 202412, 128)
    subset, subids, _ = load_catalog(10, seed=202412)
    _check(digest(ids) == "5e73eacc215c1ae1bd6b09502bb64d38083352312e7272f5c6a2d49c86b6ceb3"
           and ids[:10] == subids and np.array_equal(subset, X[:10]),
           "canonical parcel IDs or nested sampling changed")
    _check(tuple(names) == FEATURE_NAMES and X.shape == (32, 4) and holdout.shape == (128, 4)
           and not set(ids).intersection(holdout_ids) and
           all(np.all(np.isfinite(a) & (a >= 0) & (a <= 1)) for a in (X, holdout)),
           "normalized features or disjoint held-out sample changed")
    _check(file_sha(POLICY_FILE) == POLICY_SHA256, "archived IQ policy digest mismatch")
    policy = read_json(POLICY_FILE)
    validate_joint_checkpoint(policy)
    amp = check_ample_parity()
    _check(amp["status"] == "passed", "AMPLe source-equation parity failed")
    checks = {"catalog": {"rows_checked": 32, "attributes": names, "first_ids": ids[:4],
                          "disjoint_heldout_rows": len(holdout_ids), "nested": True},
              "metrics": _oracle_fixture(), "iod_interface": _public_iod(), "ample_parity": amp,
              "iq_policy": {"sha256": POLICY_SHA256, "training_episodes": policy["training_config"]["episodes"]}}
    if run_dir is not None:
        checks["saved_run"] = verify_saved(run_dir)
    return plain(checks)
