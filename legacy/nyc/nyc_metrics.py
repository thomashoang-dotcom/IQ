"""Evaluate frozen catalog decisions. Hidden scores enter only this reporting step."""

import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

TOL = 1e-12
METHODS = ("IQ", "IOD", "EA", "AA", "AMPLe")
SETS = {
    "point": "point_set", "point_epsilon_set": "point_set",
    "empirical": "empirical_set", "outer": "certified_outer", "certified_set": "certified_outer",
    "no_feedback": "no_feedback_outer", "range": "range_envelope",
}
CONTROLS = ("no_feedback_outer", "range_envelope", "return_all")
ENDPOINTS = {
    "point_set": "online_point_s", "native_recommendation": "online_recommendation_s",
    "certified_outer": "online_outer_s", "empirical_set": "online_empirical_s",
    "top10": "online_top10_s",
}
# protocol, IQ output, comparison method, checkpoint, comparison output
PROTOCOLS = [
    ("outer_set", "certified_outer", "IOD", "final", "certified_outer"),
    *[(protocol, output, method, "final", output) for method in ("EA", "AA")
      for protocol, output in (("native_item", "native_recommendation"), ("top10_adapter", "top10"))],
    ("equal_binary_count", "point_set", "AMPLe", "14", "point_set"),
    *[("equal_charged_turns", output, "AMPLe", "final", output)
      for output in ("point_set", "empirical_set", "top10")],
    *[("certifier_control", "certified_outer", "IQ", "final", control) for control in CONTROLS],
]
META_KEYS = ("run_id", "runtime_id", "catalog_id", "catalog_sha256", "catalog_hash", "user_id", "profile_id",
             "trial", "seed", "catalog_seed", "user_seed", "input_mode", "opening", "d", "city", "preset", "iq_backend")
GROUP_KEYS = ("dataset", "family", "n", "epsilon", "d", "input_mode", "opening", "run_id")


def _native(value):
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, np.generic):
        return _native(value.item())
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _first(mapping, *keys):
    return next((mapping[k] for k in keys if k in mapping and mapping[k] is not None), None)


def _status(value):
    raw = str(value or "missing").strip().lower().replace("-", "_")
    if raw in {"ok", "success", "complete", "completed", "completed_outer"}:
        return "completed"
    if any(tag in raw for tag in ("partial", "timeout", "timed_out", "time_limit")):
        return "partial"
    if raw in {"missing", "not_run", "not_applicable", "unavailable", "skipped", "pending"}:
        return "unavailable"
    return "failed"


def _index(value, n):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Expected a zero-based integer row index, got {value!r}")
    if not 0 <= int(value) < n:
        raise ValueError(f"Row index {value} is outside [0, {n})")
    return int(value)


def _indices(values, n):
    if isinstance(values, (str, bytes, dict)) or not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError("Outputs must be explicit sequences of zero-based row indices")
    idx = [_index(x, n) for x in values]
    if len(idx) != len(set(idx)):
        raise ValueError("A submitted output contains duplicate row indices")
    return idx


def _base(case, epsilon, n):
    case_id = _first(case, "case_id", "id")
    family = _first(case, "family", "utility_family", "truth")
    dataset = _first(case, "dataset", "dataset_id")
    if any(x is None for x in (case_id, family, dataset)):
        raise ValueError("Each case requires case_id, dataset and utility family")
    if "n" in case and case["n"] != n:
        raise ValueError("Catalog size disagrees with the oracle score vector")
    result = {k: case.get(k) for k in META_KEYS}
    result.update(case_id=str(case_id), dataset=str(dataset), family=str(family), n=n, epsilon=epsilon)
    return result


def _charges(result):
    ledger = result.get("charges", {})
    ledger = ledger if isinstance(ledger, dict) else {}
    src = {**result, **ledger}
    fields = {
        "charged_turns": ("charged_turns", "total_charged", "total_turns", "total"),
        "comparisons": ("comparisons", "pairwise", "binary_comparisons", "pairwise_comparisons"),
        "range_responses": ("range_responses", "range_turns", "range"),
        "initialization_responses": ("initialization_responses", "initialization_turns", "initialization_questions", "initialization"),
        "adaptive_comparisons": ("adaptive_comparisons", "adaptive_answered", "adaptive"),
        "ties": ("ties",), "abstentions": ("abstentions",),
        "clarifications": ("clarifications",), "opening_judgments": ("opening_judgments", "volunteered_judgments"),
    }
    counts = {}
    for field, aliases in fields.items():
        value = _first(src, *aliases)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0):
            raise ValueError(f"Invalid count for {field}: {value!r}")
        counts[field] = None if value is None else int(value)
    if counts["adaptive_comparisons"] is None:
        # The shared runner records all pair events as adaptive queries. IOD
        # swing calibration, range and ratio questions have separate ledger types.
        ledger = result.get("answer_ledger")
        if isinstance(ledger, list):
            counts["adaptive_comparisons"] = sum(event.get("type") == "pair" for event in ledger)
    return counts


def _set_metrics(scores, target, idx, epsilon):
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[idx] = True
    truth_n = int(target.sum())
    hits = int(np.count_nonzero(chosen & target))
    fp = chosen & ~target
    missed = truth_n - hits
    extra = float(np.max(scores.max() - (1 + epsilon) * scores[fp], initial=0.0))
    return dict(target_count=truth_n, returned=len(idx), hits=hits, false_positives=int(fp.sum()),
                false_negatives=missed, returned_fraction=len(idx)/len(scores),
                precision=hits/max(1, len(idx)), recall=hits/truth_n,
                full_coverage=not missed, descriptive_spill=extra,
                alpha=extra if not missed else None,
                alpha_status="defined" if not missed else "missed_targets")


def _point_metrics(scores, target, idx):
    maximum = float(scores.max())
    gap = maximum - float(scores[idx])
    return dict(recommended_index=idx, recommendation_score=float(scores[idx]), optimum=maximum,
                absolute_regret=gap, relative_regret=gap/maximum if maximum > 0 else None,
                relative_regret_status="defined" if maximum > 0 else "zero_optimum",
                hit=bool(target[idx]), exact=gap <= TOL)


def _endpoints(result, case, method, checkpoint, base):
    timing = result.get("timing") or result.get("timings") or {}
    stage_aliases = {"point_output_seconds": "online_point_s", "top10_output_seconds": "online_top10_s",
                     "empirical_output_seconds": "online_empirical_s", "recommendation_seconds": "online_recommendation_s"}
    if method == "IOD":
        stage_aliases["online_seconds"] = "online_outer_s"
    descriptors = result.get("timing_scope", {})
    rows = []
    for name, seconds in timing.items():
        if isinstance(seconds, (bool, np.bool_)) or not isinstance(seconds, (int, float, np.number)):
            continue
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid {method} duration {name}: {seconds}")
        scopes = result.get("timing_scopes", {})
        endpoint = stage_aliases.get(name, name)
        scope = (scopes.get(name) or scopes.get(endpoint)) if isinstance(scopes, dict) else None
        scope = scope or _first(result, "timing_scope_id", "runtime_scope_id") or _first(case, "timing_scope_id", "runtime_scope_id")
        if scope is not None and not isinstance(scope, str):
            scope = json.dumps(_native(scope), sort_keys=True, separators=(",", ":"))
        rows.append({**base, "method": method, "checkpoint": checkpoint,
                     "stage": name, "endpoint": endpoint, "seconds": seconds, "timing_scope_id": scope,
                     "stage_description": descriptors.get(name) if isinstance(descriptors, dict) else None})
    return rows


def score_case(case, scores, results, epsilon=0.05):
    """Score one shared catalog/user after every method has frozen its outputs.

    Input rows are positional indices into scores. Preserve native catalog IDs and
    the feature/order digest in case. The returned JSON-serializable record can
    be checkpointed and passed to report alongside other scored cases.
    """
    scores = np.asarray(scores, dtype=float)
    epsilon = float(epsilon)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected one nonempty, finite reference score per catalog row")
    if scores.min() < 0 or scores.max() > 1 + TOL or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Expected normalized nonnegative utilities and finite nonnegative epsilon")
    base = _base(case, epsilon, len(scores))
    target = (1 + epsilon) * scores >= scores.max() - TOL
    raw_methods = {}
    for supplied_name, result in results.items():
        name = str(supplied_name).lower()
        mapped = next((m for m in METHODS if name == m.lower()), None)
        if mapped is None and name in CONTROLS:
            mapped = name
        if mapped is None or mapped in raw_methods:
            raise ValueError(f"Unknown or duplicated method: {supplied_name}")
        if not isinstance(result, dict):
            raise ValueError(f"{mapped} result must be a mapping")
        if result.get("case_id", base["case_id"]) != base["case_id"]:
            raise ValueError(f"{mapped} result belongs to a different catalog/user case")
        raw_methods[mapped] = result
    identities = {r["case_identity"] for r in raw_methods.values() if r.get("case_identity")}
    if len(identities) > 1:
        raise ValueError("Methods disagree on their catalog/user identity")
    records = []
    items = []
    effort = []
    timings = []
    for method in METHODS + tuple(c for c in CONTROLS if c in raw_methods):
        final = raw_methods.get(method, {})
        snapshots = [("final", final)]
        if method == "AMPLe":
            snapshots.append(("14", final.get("checkpoint14") or {}))
        for checkpoint, result in snapshots:
            raw_status = result.get("status", final.get("status") if result else "missing")
            status = _status(raw_status)
            identity = {"method": method, "checkpoint": checkpoint, "status": status,
                        "raw_status": raw_status, "method_run_id": result.get("run_id", final.get("run_id"))}
            common = {**base, **identity}
            effort.append({**common, **_charges(result), "stopping_reason": result.get("stopping_reason"),
                           "requested_adaptive_questions": result.get("requested_adaptive_questions"),
                           "applied_comparisons": result.get("applied_comparisons"),
                           "adaptive_budget_reached": result.get("adaptive_budget_reached"),
                           "error": result.get("error") or _first(result.get("diagnostics") or {}, "error", "message")})
            timings.extend(_endpoints(result, case, method, checkpoint, common))
            if status not in ("partial", "completed"):
                continue
            seen = set()
            for name, values in (result.get("outputs") or {}).items():
                if values is None:
                    continue
                output = SETS.get(name, name)
                if output in seen:
                    raise ValueError(f"Duplicate output alias for {method}/{output}")
                seen.add(output)
                idx = _indices(values, len(scores))
                if output == "top10" and len(idx) != min(10, len(scores)):
                    raise ValueError("A top10 adapter must return min(10,n) distinct rows")
                if output == "return_all" and len(idx) != len(scores):
                    raise ValueError("A return-all control must include every catalog row")
                row = {**common, "output": output, **_set_metrics(scores, target, idx, epsilon)}
                row["topk_can_cover"] = int(target.sum()) <= min(10, len(scores)) if output == "top10" else None
                records.append(row)
            recommendation = result.get("recommendation")
            if recommendation is not None:
                idx = _index(recommendation, len(scores))
                items.append({**common, "output": "native_recommendation", **_point_metrics(scores, target, idx)})
    scored = {"case": _native(case), "identity": base, "epsilon": epsilon, "reference_scores": scores.tolist(),
              "target_indices": np.flatnonzero(target).tolist(), "methods": _native(raw_methods),
              "sets": records, "recommendations": items, "effort": effort, "timings": timings}
    scored["pairs"] = _pairs(scored)
    return _native(scored)


def _pairs(scored):
    decisions = {(r["method"], r["checkpoint"], r["output"]): r
                 for r in scored["sets"] + scored["recommendations"]}
    effort = {(r["method"], r["checkpoint"]): r for r in scored["effort"]}
    timing = {(r["method"], r["checkpoint"], r["endpoint"]): r for r in scored["timings"]}
    rows = []
    for protocol, left_output, method, checkpoint, right_output in PROTOCOLS:
        left_key = ("IQ", "final", left_output)
        right_key = (method, checkpoint, right_output)
        # Explicit control runs may have independent clocks and effort ledgers.
        if right_output in CONTROLS and right_output in scored["methods"]:
            method = right_output
            options = [k for k in decisions if k[:2] == (method, checkpoint)
                       and k[2] in {right_output, "certified_outer"}]
            right_key = options[0] if options else (method, checkpoint, right_output)
        left, right = decisions.get(left_key), decisions.get(right_key)
        le = effort["IQ", "final"]
        re = effort.get((method, checkpoint), {})
        eligible = left is not None and right is not None
        reason = None if eligible else "missing_or_unsuccessful_output"
        charge_field, expected = {"equal_binary_count": ("comparisons", 14),
                                  "equal_charged_turns": ("charged_turns", 15)}.get(protocol, (None, None))
        if eligible and charge_field:
            counts = (le.get(charge_field), re.get(charge_field))
            if counts != (expected, expected):
                eligible = False
                reason = "unverified_budget" if None in counts else "actual_budget_mismatch"
        is_set = left_output != "native_recommendation"
        row = {**scored["identity"], "protocol": protocol, "iq_output": left_output,
               "comparator": method, "comparator_output": right_output, "checkpoint": checkpoint,
               "iq_status": le["status"], "comparator_status": re.get("status", "unavailable"),
               "both_completed": le["status"] == re.get("status") == "completed",
               "eligible": eligible, "ineligible_reason": reason, "set_comparison": is_set,
               "iq_charged_turns": le.get("charged_turns"), "iq_comparisons": le.get("comparisons"),
               "comparator_charged_turns": re.get("charged_turns"), "comparator_comparisons": re.get("comparisons")}
        if method == "IQ" and right_output in CONTROLS:
            row["comparator_comparisons"] = 0 if right_output != "no_feedback_outer" else None
            if right_output == "return_all":
                row["comparator_charged_turns"] = 0
            elif right_output == "range_envelope":
                row["comparator_charged_turns"] = le.get("range_responses")
            else:
                # The no-cut replay can retain the guide derived from the answered
                # IQ session. It has no independent sequential-elicitation clock.
                row["comparator_charged_turns"] = None
        joint = bool(eligible and left["full_coverage"] and right["full_coverage"]) if is_set else None
        row["joint_coverage"] = joint
        for side, decision in (("iq", left), ("comparator", right)):
            for field in ("target_count", "precision", "recall", "full_coverage", "false_negatives",
                          "returned", "returned_fraction", "descriptive_spill", "topk_can_cover",
                          "absolute_regret", "relative_regret", "hit", "exact"):
                row[f"{side}_{field}"] = decision.get(field) if decision else None
            row[f"{side}_alpha"] = decision["alpha"] if joint else None
        row["alpha_order"] = None
        if joint:
            delta = row["iq_alpha"] - row["comparator_alpha"]
            row["alpha_order"] = "tied" if abs(delta) <= TOL else ("lower" if delta < 0 else "higher")
        left_stage = ENDPOINTS[left_output]
        right_stage = ENDPOINTS.get(right_output, f"online_{right_output}_s")
        if method in CONTROLS:
            right_stage = "online_outer_s"
        lclock = timing.get(("IQ", "final", left_stage), {})
        rclock = timing.get((method, checkpoint, right_stage), {})
        same_scope = bool(lclock.get("timing_scope_id") and
                          lclock.get("timing_scope_id") == rclock.get("timing_scope_id"))
        timed = bool(eligible and row["both_completed"] and same_scope)
        row.update(iq_timing_stage=left_stage, comparator_timing_stage=right_stage,
                   iq_seconds=lclock.get("seconds"), comparator_seconds=rclock.get("seconds"),
                   timing_eligible=timed, matched_timing_scope=lclock.get("timing_scope_id") if timed else None,
                   iq_over_comparator_time_ratio=(lclock["seconds"]/rclock["seconds"]
                                                  if timed and rclock["seconds"] > 0 else None))
        rows.append(row)
    return rows


def _group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in keys)].append(row)
    for key, group in groups.items():
        yield dict(zip(keys, key)), group


def _values(rows, field):
    return [r[field] for r in rows if r.get(field) is not None]


def _mean(rows, field):
    found = _values(rows, field)
    return mean(found) if found else None


def _users(rows):
    ids = [_first(r, "user_id", "profile_id") for r in rows]
    return {"identified_users": len({x for x in ids if x is not None}),
            "cases_without_user_id": sum(x is None for x in ids)}


def _pair_summary(pairs):
    keys = (*GROUP_KEYS, "protocol", "iq_output", "comparator", "comparator_output", "checkpoint")
    rows = []
    for tag, group in _group(pairs, keys):
        eligible = [r for r in group if r["eligible"]]
        joint = [r for r in eligible if r["joint_coverage"]]
        timed = [r for r in group if r["timing_eligible"]]
        items = not group[0]["set_comparison"]
        row = {**tag, **_users(group), "planned_pairs": len(group), "eligible_pairs": len(eligible),
               "both_completed_eligible": sum(r["both_completed"] for r in eligible),
               "with_partial_eligible": sum(not r["both_completed"] for r in eligible),
               "jointly_covered": len(joint) if not items else None,
               "jointly_covered_both_completed": sum(r["both_completed"] for r in joint) if not items else None,
               "alpha_tie_tolerance": TOL if not items else None,
               "matched_timing_pairs": len(timed)}
        for order in ("lower", "tied", "higher"):
            row[f"iq_alpha_{order}"] = sum(r["alpha_order"] == order for r in joint) if not items else None
        for side in ("iq", "comparator"):
            for field in ("precision", "recall", "returned", "returned_fraction", "relative_regret", "charged_turns", "comparisons"):
                row[f"{side}_mean_{field}"] = _mean(eligible, f"{side}_{field}")
            row[f"{side}_mean_alpha_joint_only"] = _mean(joint, f"{side}_alpha")
            cov = _values(eligible, f"{side}_full_coverage")
            row[f"{side}_covered"] = sum(cov) if cov else None
            hits = _values(eligible, f"{side}_hit")
            row[f"{side}_near_optimal_hits"] = sum(hits) if hits else None
            comps = _values(eligible, f"{side}_relative_regret")
            row[f"{side}_defined_relative_regrets"] = len(comps) if items else None
            row[f"{side}_mean_seconds_matched"] = _mean(timed, f"{side}_seconds")
        ratios = _values(timed, "iq_over_comparator_time_ratio")
        row["median_paired_iq_over_comparator_time_ratio"] = median(ratios) if ratios else None
        row["ratio_pairs_positive_denominator"] = len(ratios)
        rows.append(row)
    return rows


def _output_summary(sets, recommendations, timings, efforts):
    out = {}
    keys = (*GROUP_KEYS, "method", "checkpoint", "status")
    grouped = []
    for tag, rows in _group(sets, (*keys, "output")):
        cover = _values(rows, "full_coverage")
        feasible = _values(rows, "topk_can_cover")
        grouped.append({**tag, **_users(rows), "outputs": len(rows), "fully_covered": sum(cover),
                        "topk_feasible_cases": sum(feasible) if feasible else None,
                        "total_false_negatives": sum(_values(rows, "false_negatives")),
                        **{f"mean_{f}": _mean(rows, f) for f in ("target_count", "returned", "returned_fraction",
                                                                   "precision", "recall", "descriptive_spill")}})
    out["set_summary"] = grouped
    grouped = []
    for tag, rows in _group(recommendations, keys):
        grouped.append({**tag, **_users(rows), "recommendations": len(rows), "near_optimal_hits": sum(_values(rows, "hit")),
                        "exact_hits": sum(_values(rows, "exact")), "defined_relative_regrets": len(_values(rows, "relative_regret")),
                        "mean_relative_regret": _mean(rows, "relative_regret"), "mean_absolute_regret": _mean(rows, "absolute_regret")})
    out["recommendation_summary"] = grouped
    grouped = []
    for tag, rows in _group(timings, (*keys, "stage", "timing_scope_id")):
        values = _values(rows, "seconds")
        grouped.append({**tag, **_users(rows), "measured_cases": len(rows), "mean_seconds": mean(values),
                        "median_seconds": median(values), "min_seconds": min(values), "max_seconds": max(values)})
    out["timing_summary"] = grouped
    grouped = []
    for tag, rows in _group(efforts, keys):
        grouped.append({**tag, **_users(rows), "cases": len(rows),
                        **{f"mean_{f}": _mean(rows, f) for f in ("charged_turns", "comparisons", "range_responses",
                                 "initialization_responses", "adaptive_comparisons", "ties", "abstentions",
                                 "clarifications", "opening_judgments")}})
    out["interaction_summary"] = grouped
    return out


def _csv(path, rows, required):
    fields = dict.fromkeys([*required, *(field for row in rows for field in row)])
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        w.writerows(rows)


def _plots(summary, outdir):
    # Each curve isolates one protocol, data source, family and opening.
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    paths = {}
    for protocol, metric, ylabel in (("equal_charged_turns", "recall", "Mean target recall"),
                                     ("outer_set", "returned_fraction", "Mean fraction of catalog returned")):
        required = "point_set" if metric == "recall" else "certified_outer"
        rows = [r for r in summary if r["protocol"] == protocol and r["iq_output"] == required and r["eligible_pairs"]]
        if not rows:
            continue
        facet = tuple(k for k in GROUP_KEYS if k != "n")
        groups = list(_group(rows, facet))
        cols = min(2, len(groups))
        height = math.ceil(len(groups) / cols)
        fig, axes = plt.subplots(height, cols, squeeze=False, figsize=(5.0 * cols, 3.3 * height + .45))
        for ax, (tags, group) in zip(axes.flat, groups):
            group.sort(key=lambda r: r["n"])
            x = [r["n"] for r in group]
            for prefix, label, marker in (("iq", "IQ", "o"), ("comparator", group[0]["comparator"], "s")):
                ax.plot(x, [r[f"{prefix}_mean_{metric}"] for r in group], marker=marker, label=label)
            ax.set_title(f"{tags['dataset']} · {tags['family']} · ε={tags['epsilon']:g}" +
                         (f" · {tags['input_mode']}" if tags["input_mode"] else ""), fontsize=9)
            ax.set_xlabel("Catalog rows")
            if len(x) <= 8:
                ax.set_xticks(x)
            ax.set_ylabel(ylabel)
            ax.set_ylim(-.035, 1.035)
            ax.grid(axis="y", alpha=.25)
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        caption = ("IQ and AMPLe point sets at 15 charged turns. Means over eligible paired cases."
                   if protocol == "equal_charged_turns" else
                   "IQ and IOD outer sets. Means over eligible paired outputs, including valid partial returns.")
        fig.text(.01, .005, caption, fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, 1))
        path = outdir / f"{protocol}_{metric}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths[path.name] = str(path)
    # Native single-item regret of EA and AA may use different completed
    # subsets. Plot IQ separately in each paired panel.
    native = [r for r in summary if r["protocol"] == "native_item" and
              r["eligible_pairs"] and r["iq_defined_relative_regrets"] > 0]
    if native:
        panel = (*[k for k in GROUP_KEYS if k != "n"], "comparator")
        groups = list(_group(native, panel))
        cols = min(2, len(groups))
        fig, axes = plt.subplots(math.ceil(len(groups)/cols), cols, squeeze=False,
                                 figsize=(4.8*cols, 3*math.ceil(len(groups)/cols)+.4))
        for ax, (tag, rows) in zip(axes.flat, groups):
            rows.sort(key=lambda r: r["n"])
            for side, label, marker in (("iq", "IQ", "o"), ("comparator", tag["comparator"], "s")):
                ax.plot([r["n"] for r in rows], [100*r[f"{side}_mean_relative_regret"] for r in rows],
                        marker=marker, label=label)
            ax.set_title(f"{tag['dataset']} · {tag['family']} · IQ vs {tag['comparator']}", fontsize=9)
            ax.set_xlabel("Catalog rows")
            if len(rows) <= 8:
                ax.set_xticks([r["n"] for r in rows])
            ax.set_ylabel("Mean relative top-1 regret (%)")
            ax.grid(axis="y", alpha=.25)
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        fig.text(.01,.005,"Each panel uses the same eligible recommendations for both methods; zero optima have no relative regret.",fontsize=8)
        fig.tight_layout(rect=(0,.05,1,1))
        path = outdir / "native_recommendation_regret.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths[path.name] = str(path)
    return paths


def report(cases, output_dir, *, plots=True):
    """Write indexed per-case results, coverage-qualified comparisons, and audit records.

    cases contains outputs from score_case. CSV blanks represent unavailable or
    undefined measurements. Measured wall/stage times remain separate from the
    paired endpoint comparisons. Call again with all completed cases on resume.
    """
    cases = list(cases)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    identities = [(c["identity"].get("run_id"), c["identity"]["case_id"], c["epsilon"]) for c in cases]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate run/case/epsilon in report input")
    sets = [r for c in cases for r in c["sets"]]
    recs = [r for c in cases for r in c["recommendations"]]
    timings = [r for c in cases for r in c["timings"]]
    efforts = [r for c in cases for r in c["effort"]]
    pairs = [r for c in cases for r in c["pairs"]]
    summary = _pair_summary(pairs)
    # Evaluated alpha is published only on jointly covered pairs, even if
    # one individual method covers every target on other cases.
    tables = {"set_cases": [{k: v for k, v in r.items() if k != "alpha"} for r in sets],
              "recommendation_cases": recs, "timing_cases": timings, "interaction_cases": efforts,
              "paired_cases": pairs, "paired_summary": summary, **_output_summary(sets, recs, timings, efforts)}
    installed = {}
    with tempfile.TemporaryDirectory(prefix="report-", dir=dest) as temp:
        build = Path(temp)
        for name, rows in tables.items():
            minimum = ["dataset", "family", "n", "epsilon"]
            _csv(build / f"{name}.csv", rows, minimum)
        with (build / "case_audit.jsonl").open("w", encoding="utf-8") as handle:
            for c in cases:
                raw = {k: c[k] for k in ("case", "epsilon", "reference_scores", "target_indices", "methods")}
                handle.write(json.dumps(_native(raw), allow_nan=False, separators=(",", ":")) + "\n")
        if plots:
            _plots(summary, build)
        for path in sorted(build.iterdir()):
            final = dest / path.name
            os.replace(path, final)
            installed[path.name] = str(final)
    # A report-only rerun can use fewer cases than an earlier report.
    for known_plot in ("equal_charged_turns_recall.png", "outer_set_returned_fraction.png", "native_recommendation_regret.png"):
        if known_plot not in installed:
            (dest / known_plot).unlink(missing_ok=True)
    return installed


def self_test():
    """Guard the fixed-output evaluator, protocol pairing and report exports."""
    case = {"case_id": "guard", "dataset": "fixture", "n": 3, "family": "linear",
            "profile_id": "same user", "run_id": "run1"}
    scores = [1.0, .96, .5]
    iq = {"status": "ok", "outputs": {"point_set": [0, 1, 2], "empirical_set": [],
          "certified_outer": [0, 1, 2], "top10": [0, 1, 2]},
          "recommendation": 0, "charges": {"charged_turns": 15, "comparisons": 14},
          "timing": {"online_point_s": 4.}, "timing_scope_id": "same-host-warm-point"}
    amp = {"status": "completed", "outputs": {"point_set": [0, 1], "empirical_set": None},
           "charges": {"charged_turns": 15, "comparisons": 15}, "recommendation": 1,
           "timing": {"point_output_seconds": 2.}, "timing_scope_id": "same-host-warm-point",
           "checkpoint14": {"status": "completed", "outputs": {"point_set": [0]},
                            "charges": {"charged_turns": 14, "comparisons": 14}}}
    iod = {"status": "time_limited", "outputs": {"certified_outer": [0, 1]}, "charges": {"charged_turns": 8}}
    runs = {"IQ": iq, "AMPLe": amp, "IOD": iod, "EA": {"status": "failed", "recommendation": 2}}
    scored = score_case(case, scores, runs)
    def pair(obj, protocol, output):
        return next(r for r in obj["pairs"] if r["protocol"] == protocol and r["iq_output"] == output)
    eq = pair(scored, "equal_charged_turns", "point_set")
    assert eq["joint_coverage"] and eq["alpha_order"] == "higher"
    assert math.isclose(eq["iq_alpha"], .475) and eq["comparator_alpha"] == 0.
    assert eq["iq_over_comparator_time_ratio"] == 2.
    ec = pair(scored, "equal_binary_count", "point_set")
    assert ec["eligible"] and not ec["joint_coverage"] and ec["iq_alpha"] is None and ec["comparator_alpha"] is None
    assert not ec["timing_eligible"] and ec["comparator_charged_turns"] == 14
    assert not pair(scored, "equal_charged_turns", "empirical_set")["eligible"]
    empty = next(r for r in scored["sets"] if r["output"] == "empirical_set")
    assert empty["returned"] == 0 and empty["precision"] == 0 and empty["recall"] == 0
    assert empty["alpha"] is None and empty["false_negatives"] == 2
    assert not any(r["method"] == "EA" for r in scored["recommendations"])
    part = pair(scored, "outer_set", "certified_outer")
    assert part["joint_coverage"] and not part["both_completed"] and part["comparator_status"] == "partial"
    mismatched = score_case(case, scores, {"IQ": iq, "AMPLe": {**amp, "timing_scope_id": "other-host"}})
    assert not pair(mismatched, "equal_charged_turns", "point_set")["timing_eligible"]
    zero = score_case(case, [0.,0.,0.], {"IQ":iq})
    assert zero["target_indices"] == [0,1,2] and zero["recommendations"][0]["hit"]
    assert zero["recommendations"][0]["relative_regret"] is None
    wrong_budget = score_case(case, scores, {"IQ": iq, "AMPLe": {**amp, "charges": {"charged_turns": 14}}})
    assert pair(wrong_budget, "equal_charged_turns", "point_set")["ineligible_reason"] == "actual_budget_mismatch"
    for bad in ([3], [0,0], [True], [-1]):
        try:
            score_case(case, scores, {"IQ": {"status":"ok", "outputs":{"point_set":bad}}})
        except ValueError:
            continue
        raise AssertionError(f"Invalid row indices accepted: {bad}")
    with tempfile.TemporaryDirectory() as folder:
        files = report([scored], folder, plots=False)
        with open(files["paired_summary.csv"], newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        outer = next(r for r in rows if r["protocol"]=="outer_set")
        assert outer["identified_users"] == "1" and outer["with_partial_eligible"] == "1"
        assert outer["eligible_pairs"] == outer["jointly_covered"] == "1"
        assert "alpha" not in Path(files["set_cases.csv"]).read_text().splitlines()[0].split(",")
        assert json.loads(Path(files["case_audit.jsonl"]).read_text())["target_indices"] == [0,1]
    return True
