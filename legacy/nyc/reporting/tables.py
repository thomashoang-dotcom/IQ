"""Portable CSV views for one NYC run. Input frames are the original report tables."""
import re
import pandas as pd

from .view import execution_context


def build_score_tables(tables, manifest, execution):
    """Return score tables for this run, preserving planned, missing and partial cases."""
    primary = ("IQ", "AMPLe", "EA", "AA")
    all_methods = primary + ("IOD",)
    settings = ["dataset", "run_id", "n", "family"]
    keys = settings + ["case_id", "seed"]
    identities = ["case_id", "method", "checkpoint"]

    def frame(name):
        value = tables.get(name)
        return pd.DataFrame() if value is None else value.copy()

    def is_true(value):
        return str(value).lower() == "true"

    def final(frame_value):
        if frame_value.empty:
            return frame_value
        return frame_value.loc[frame_value["checkpoint"].astype(str).eq("final")]

    def keyed(frame_value, columns):
        if frame_value.empty:
            return {}
        return frame_value.set_index(columns, verify_integrity=True).to_dict("index")

    def group_means(data, aggregations):
        if data.empty:
            return pd.DataFrame()
        return data.groupby(settings + ["method"], as_index=False, sort=False).agg(**aggregations)

    def value(record, name):
        return record.get(name, None)

    run_id = manifest["run_id"]
    if execution.get("run_id", run_id) != run_id:
        raise ValueError("Execution summary and manifest identify different runs.")
    ctx = execution_context(manifest, execution)
    planned = []
    for case in manifest["planned_cases"]:
        match = re.fullmatch(r"nyc24-n(\d+)-p(\d+)-(.+)", case)
        if not match:
            raise ValueError(f"Unexpected NYC case identifier: {case}")
        n, seed, family = match.groups()
        planned.append(dict(dataset=manifest["dataset"], run_id=run_id, n=int(n),
                            family=family, case_id=case, seed=int(seed)))
    cases = pd.DataFrame(planned, columns=keys)

    interaction = frame("interaction_cases")
    recommendations = frame("recommendation_cases")
    submitted = frame("set_cases")
    pairs = frame("paired_cases")
    timing = frame("timing_cases")
    for name, source in [("interaction", interaction), ("recommendation", recommendations),
                         ("sets", submitted), ("pairs", pairs), ("timing", timing)]:
        if not source.empty and (not source["run_id"].astype(str).eq(run_id).all()
                                 or not source["case_id"].isin(cases["case_id"]).all()):
            raise ValueError(f"Unmatched case or run in the {name} table.")

    receipts = keyed(frame("case_status"), identities[:2])
    outer = final(submitted)
    if not outer.empty:
        outer = outer.loc[outer["output"].eq("certified_outer")]
    certified = keyed(outer, identities[:2])
    transcripts = keyed(final(interaction), identities[:2])
    recs = keyed(final(recommendations), identities[:2])
    top10 = final(submitted)
    if not top10.empty:
        top10 = top10.loc[top10["output"].eq("top10")]
    top = keyed(top10, identities[:2])
    wall = final(timing)
    if not wall.empty:
        wall = wall.loc[wall["stage"].eq("method_wall_s")]
    clocks = keyed(wall, identities[:2])
    top_pairs = final(pairs)
    if not top_pairs.empty:
        top_pairs = top_pairs.loc[top_pairs["iq_output"].eq("top10")
                                  & top_pairs["comparator"].isin(primary[1:])]
    peers = keyed(top_pairs, ["case_id", "comparator"])
    detail = []
    for context in planned:
        cid = context["case_id"]
        partners = [peers.get((cid, method), {}) for method in primary[1:]]
        eligible = all(is_true(value(row, "eligible")) for row in partners)
        joint = eligible and all(is_true(value(row, "joint_coverage")) for row in partners)
        shared = {}
        if joint:
            shared["IQ"] = float(partners[0]["iq_alpha"])
            if any(abs(float(row["iq_alpha"]) - shared["IQ"]) > 1e-12 for row in partners):
                raise ValueError(f"Inconsistent shared IQ Top-10 score in {cid}")
            shared.update({method:float(row["comparator_alpha"])
                           for method, row in zip(primary[1:], partners)})
        for method in all_methods:
            tag = (cid, method)
            transcript = transcripts.get(tag, {})
            rec = recs.get(tag, {})
            receipt = receipts.get(tag, {})
            cert = certified.get(tag, {})
            rank = top.get(tag, {})
            runtime = clocks.get(tag, {})
            row = dict(context, method=method, requested=method in manifest["methods"],
                       status=transcript.get("status", "unrecorded"),
                       recommendation_recorded=bool(rec), top10_recorded=bool(rank))
            for col in ("charged_turns", "comparisons", "range_responses", "initialization_responses",
                        "ties", "abstentions", "clarifications", "stopping_reason"):
                row[col] = value(transcript, col)
            for col in ("recommended_index", "recommendation_score", "optimum", "absolute_regret",
                        "relative_regret", "hit", "exact"):
                row[col] = value(rec, col)
            for col in ("target_count", "returned", "returned_fraction", "precision", "recall",
                        "full_coverage", "false_negatives", "topk_can_cover"):
                row["top10_" + col] = value(rank, col)
            for col in ("invocation_origin", "measurement_origin", "execution_mode", "process_id", "started_utc", "ended_utc",
                        "elapsed_wall_s", "iq_backend", "wording_mode", "model_generation_calls"):
                row["receipt_"+col] = value(receipt,col)
            row["certified_outer_recorded"] = bool(cert)
            for col in ("target_count","returned","returned_fraction","hits","false_negatives","precision","recall","full_coverage"):
                row["certified_outer_"+col] = value(cert,col)
            row["top10_four_eligible"] = eligible if method in primary else None
            row["top10_four_joint"] = joint if method in primary else None
            row["top10_alpha_four_joint_only"] = shared.get(method)
            row["whole_call_wall_s"] = value(runtime, "seconds")
            detail.append(row)
    per_case = pd.DataFrame(detail)
    measured = {}
    for col in ("charged_turns","comparisons","recommendation_score","optimum","absolute_regret",
                "relative_regret","top10_returned","top10_returned_fraction","top10_precision",
                "top10_recall","whole_call_wall_s"):
        measured["mean_" + col] = (col, "mean")
    measured.update({"planned_cases":("case_id","size"),
                     "requested_cases":("requested","sum"),
                     "recommendations_recorded":("recommendation_recorded","sum"),
                     "charged_turns_recorded":("charged_turns","count"),
                     "whole_call_wall_s_recorded":("whole_call_wall_s","count"),
                     "top10_outputs":("top10_recorded","sum"),
                     "certified_outer_outputs":("certified_outer_recorded","sum"),
                     "certified_outer_fully_covered":("certified_outer_full_coverage",lambda x:x.sum(min_count=1)),
                     "mean_certified_outer_returned":("certified_outer_returned","mean"),
                     "mean_certified_outer_returned_fraction":("certified_outer_returned_fraction","mean"),
                     "mean_certified_outer_precision":("certified_outer_precision","mean"),
                     "mean_certified_outer_recall":("certified_outer_recall","mean"),
                     "certified_outer_missed_targets":("certified_outer_false_negatives",lambda x:x.sum(min_count=1)),
                     "fully_covered_top10":("top10_full_coverage",lambda x:x.sum(min_count=1)),
                     "top10_missed_targets":("top10_false_negatives",lambda x:x.sum(min_count=1)),
                     "near_optimal_recommendations":("hit",lambda x:x.sum(min_count=1)),
                     "exact_recommendations":("exact",lambda x:x.sum(min_count=1)),
                     "four_eligible":("top10_four_eligible",lambda x:x.sum(min_count=1)),
                     "four_joint":("top10_four_joint",lambda x:x.sum(min_count=1)),
                     "mean_top10_alpha_four_joint_only":("top10_alpha_four_joint_only","mean")})
    primary_summary = group_means(per_case, measured)
    def reordered_pairs(name):
        data = frame(name)
        if data.empty:
            return data
        if ctx["execution_mode"] == "parallel":
            # Endpoint values remain informative; shared hardware prevents interpreting their ratio as isolated speedup.
            for col in ("iq_over_comparator_time_ratio","median_paired_iq_over_comparator_time_ratio","ratio_pairs_positive_denominator"):
                if col in data: data[col] = pd.NA
        order = {"native_item":0, "top10_adapter":1, "equal_binary_count":2,
                 "equal_charged_turns":2, "outer_set":4, "certifier_control":5}
        # Put the four comparable final Top-10 outputs together.
        idx = data["protocol"].map(order)
        idx = idx.mask(data["iq_output"].eq("top10"), 1)
        peer_order = {m:i for i,m in enumerate(("AMPLe","EA","AA","IOD","IQ"))}
        data["_display_group"] = idx
        data["_peer_order"] = data["comparator"].map(peer_order)
        sort = ["n","family"] + (["case_id"] if "case_id" in data else [])
        sort += ["_display_group","_peer_order","iq_output","checkpoint","comparator_output"]
        return data.sort_values(sort, kind="stable").drop(columns=["_display_group","_peer_order"])

    result = {"scores_by_setting_method": primary_summary,
            "scores_by_case_method": per_case,
            "scores_paired_by_setting": reordered_pairs("paired_summary"),
            "scores_paired_by_case": reordered_pairs("paired_cases")}
    for df in result.values():
        for field in ("execution_mode","clock_scope","max_workers","numeric_threads_per_worker"):
            df[field]=ctx[field]
    result["scores_run_execution"]=pd.DataFrame([dict(run_id=run_id, dataset=manifest.get("dataset"),
        catalog_sizes=",".join(str(n) for n in manifest.get("config",{}).get("sizes",[])), **ctx)])
    return result
