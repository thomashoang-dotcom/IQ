"""CPU benchmark for rank-focused IQ and AMPLe on rentals and a curvature stress test."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from rental_runner import (
    EPSILON, POWER_BOUNDS, FeedbackOracle, atomic_json, dependency_identity, derived_seed,
    evaluate_membership, export_results, file_sha256, generate_profile, hardware_identity,
    near_optimal, planned_cases, score_digest, source_identity, write_csv,
)


ARMS = (
    ("IQ-v4", "IQ", "reinforce", "mean"),
    ("AMPLe-volume", "AMPLe", "volume", "bayesian"),
    ("IQ-rank", "IQ", "rank_information", "mean"),
    ("IQ-rank-cumulative", "IQ", "rank_information", "sum"),
    ("AMPLe-rank", "AMPLe", "rank_information", "bayesian"),
)
PRIMARY_ARMS = "IQ-rank-cumulative", "AMPLe-rank"
DECODERS = "point", "model_mean_relative_utility"
TOP_K = 10
QUESTIONS = 14
CASE_FIELDS = ("case_id", "track", "dataset", "city", "n", "d", "input_mode", "truth", "seed")
METRIC_FIELDS = (
    *CASE_FIELDS, "arm", "method", "selector", "evidence_scaling", "decoder", "status", "comparisons",
    "range_questions", "charged_turns", "top1_exact_hit", "top1_near_hit", "relative_regret",
    "top10_contains_oracle_winner", "top10_overlap", "ndcg10", "top10_precision",
    "top10_target_recall", "top10_full_target_coverage", "top10_alpha", "top10_missing_targets",
    "rank_seconds", "selector_seconds", "oracle_seconds_excluded", "online_seconds",
    "queried_curvature_reversals", "power_mae", "error",
)
RANK_FIELDS = ("top1_exact_hit", "top1_near_hit", "relative_regret", "top10_contains_oracle_winner",
               "top10_overlap", "ndcg10", "top10_target_recall", "online_seconds")


@dataclass(frozen=True)
class RankCase:
    track: str
    dataset: str
    city: str
    n: int
    input_mode: str
    truth: str
    seed: int
    instance: int = 0

    @property
    def identifier(self):
        city = self.city.lower().replace(" ", "_")
        return f"{self.track}_{self.dataset}_{city}_n{self.n}_{self.input_mode}_{self.truth}_s{self.seed}_i{self.instance}"


def ranking_cases(args):
    cases = []
    if args.track in {"rental", "both"}:
        rental_args = SimpleNamespace(scope=args.scope, dataset=args.dataset, input_mode=args.input_mode,
                                      truth="both", seeds=args.seeds, acquisition="bounded_adaptive")
        cases.extend(RankCase("rental", dataset, city, n, mode, truth, seed)
                     for dataset, city, n, mode, seed, truth, _ in planned_cases(rental_args))
    if args.track in {"stress", "both"}:
        replicates = 2 if args.scope == "pilot" else 4
        cases.extend(RankCase("stress", "concave_corners", "Synthetic", 128, "structured", "nonlinear", seed, i)
                     for seed in args.seeds for i in range(replicates))
    return cases


def structural_catalog(case):
    """Ten mirrored extreme pairs make the unique true target unreachable in any linear Top-10."""
    rng = np.random.default_rng(derived_seed("concave_corners_v1", case.seed, case.instance))
    a = rng.uniform(.92, 1., TOP_K)
    b = rng.uniform(0., .005, TOP_K)
    center = rng.uniform(.42, .435)
    extremes = np.vstack((np.column_stack((a, b)), np.column_stack((b, a))))
    background = rng.uniform(0., .365, (case.n - len(extremes) - 1, 2))
    X = np.vstack((extremes, [center, center], background))
    ids = [f"s{i}" for i in range(case.n)]
    shuffle = rng.permutation(case.n)
    weight = rng.uniform(.47, .53)
    w = np.array([weight, 1 - weight])
    powers = rng.uniform(.50, .60, 2)
    true_score = np.power(X, powers) @ w
    expected_winner = 2 * TOP_K
    assert np.flatnonzero(near_optimal(true_score)).tolist() == [expected_winner]
    # For every point in the linear simplex, one item in each mirrored
    # pair has score at least its equal-coordinate midpoint.
    assert np.all((a + b) / 2 > (1 + EPSILON) * center)
    data = SimpleNamespace(
        X=X[shuffle], gold_X=X[shuffle], names=("feature_a", "feature_b"), ids=tuple(ids[i] for i in shuffle),
        metadata={
            "generator": "concave_corners_v1", "rows": case.n, "analytically_linear_excluded_top_k": TOP_K,
            "pair_midpoint_lower_bound": float(np.min((a + b) / 2)), "balanced_linear_utility": float(center),
            "choice_oracle": "truthful_comparisons", "stress_scope": "controlled_structural_test",
        },
    )
    return data, w, powers


def ranking_measures(scores, truth):
    predicted = np.asarray(scores, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if (predicted.shape != truth.shape or truth.ndim != 1 or not len(truth)
            or not np.isfinite(truth).all() or not np.isfinite(predicted).all() or np.any(truth < 0)):
        raise ValueError("Ranking requires same-shaped, finite score vectors and nonnegative utility truth")
    start = time.perf_counter()
    order = np.argsort(-predicted, kind="stable")[:TOP_K]
    elapsed = time.perf_counter() - start
    gold_order = np.argsort(-truth, kind="stable")[:TOP_K]
    best = float(truth[gold_order[0]])
    relative_regret = max(0., best - float(truth[order[0]])) / best if best else 0.
    discount = 1. / np.log2(np.arange(2, len(order) + 2))
    ideal = float(truth[gold_order] @ discount)
    membership = evaluate_membership(truth, order, EPSILON)
    return {
        "top1_exact_hit": bool(truth[order[0]] >= best - 1e-12),
        "top1_near_hit": bool(relative_regret <= EPSILON / (1 + EPSILON) + 1e-12),
        "relative_regret": relative_regret,
        "top10_contains_oracle_winner": bool(np.max(truth[order]) >= best - 1e-12),
        "top10_overlap": float(np.intersect1d(order, gold_order).size / len(gold_order)),
        "ndcg10": float(truth[order] @ discount) / ideal if ideal else 1.0,
        "top10_precision": membership["precision"],
        "top10_target_recall": (membership["true_targets"] - membership["missed_targets"]) / membership["true_targets"],
        "top10_full_target_coverage": membership["coverage_valid"],
        "top10_alpha": membership["alpha"],
        "top10_missing_targets": membership["missed_targets"],
        "rank_seconds": elapsed,
    }, order


def model_average_scores(scenarios):
    """Score an item by negative expected relative regret over observed-feature model scenarios."""
    u = np.asarray(scenarios, dtype=float)
    if u.ndim != 2 or min(u.shape) < 1 or not np.isfinite(u).all() or np.any(u < 0):
        raise ValueError("Expected observed utility scenarios with shape (samples, catalog size)")
    peaks = np.max(u, axis=1, keepdims=True)
    # A constant-zero utility scenario contributes zero regret for every item.
    relative = np.divide(u, peaks, out=np.ones_like(u), where=peaks > 0)
    return relative.mean(axis=0)


def case_columns(case, dimensions):
    return {"case_id":case.identifier, "track":case.track, "dataset":case.dataset, "city":case.city,
            "n":case.n, "d":dimensions, "input_mode":case.input_mode, "truth":case.truth, "seed":case.seed}


def manifest(args, cases):
    identity = {
        "scope": args.scope, "track": args.track, "input_mode": args.input_mode,
        "dataset": args.dataset, "cases": [asdict(case) for case in cases],
        "experiment": "bounded ranking comparison v1", "arms": ARMS, "decoders": DECODERS,
        "pair_answers": QUESTIONS, "IQ_range_question": 1, "probe_cap": 256, "proposal_cap": 32,
        "top_k": TOP_K, "epsilon": EPSILON, "power_bounds": POWER_BOUNDS, "threads": args.threads,
        "code": source_identity(), "hardware": hardware_identity(False),
        "dependencies": dependency_identity(), "python": sys.version,
    }
    identity = json.loads(json.dumps(identity, sort_keys=True))
    path = args.output / "run_manifest.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != identity or not args.resume:
            raise ValueError("Use --resume with the same manifest or choose an empty output directory")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use an empty output directory for a new benchmark")
        atomic_json(path, identity)


def prepare_case(case, cache):
    if case.track == "stress":
        return structural_catalog(case)
    from rental_data import load_catalog

    data = load_catalog(case.dataset, case.n, derived_seed("catalog", case.dataset, case.city, case.seed), cache,
                        city=None if case.dataset == "london" else case.city, input_mode=case.input_mode)
    w, powers = generate_profile(data.d, case.truth, derived_seed("truth", case.dataset, case.city, case.seed))
    return data, w, powers


def run_arm(case, columns, data, truth, w, powers, arm, policy):
    from ample_baseline import AmpLeConfig, run_ample
    from iq_rental import IQConfig, run_iq

    name, method, selector, scaling = arm
    method_seed = derived_seed("learner", case.dataset, case.city, case.seed, case.instance)
    oracle = FeedbackOracle(truth, math.inf, derived_seed("oracle", case.dataset, case.city, case.seed), None)
    if method == "IQ":
        result = run_iq(
            data.X, data.names, None, oracle, checkpoint=policy, seed=method_seed,
            questions=QUESTIONS + 1, power_bounds=POWER_BOUNDS, epsilon=EPSILON,
            acquisition="bounded_adaptive",
            config=IQConfig(selector=selector, compute_certificate=False, evidence_scaling=scaling),
        )
    else:
        result = run_ample(
            data.X, None, oracle, seed=method_seed, questions=QUESTIONS, config=AmpLeConfig(),
            acquisition="bounded_adaptive", selector=selector, ensemble_size=8, rank_top_k=TOP_K,
        )
    if len(oracle.log) != QUESTIONS or len(result["history"]) != QUESTIONS:
        raise ValueError("Scored ranking requires the full matched comparison budget")
    diagnostics = result["diagnostics"]
    all_pairs = [(row["i"], row["j"]) for row in oracle.log]
    if len({tuple(sorted(pair)) for pair in all_pairs}) != QUESTIONS:
        raise ValueError("Duplicate comparisons in ranked trajectory")
    adaptive_counts = [row.get("proposal_count") for row in result["history"]]
    if any(value is None or not 1 <= value <= 32 for value in adaptive_counts):
        raise ValueError("Adaptive choices must come from the shared 32-pair proposal rule")
    if len(result["scenario_scores"]) != 8:
        raise ValueError("Each method must supply the same eight decision scenarios")

    linear_truth = data.gold_X @ w
    queried_reversals = sum((truth[i] - truth[j]) * (linear_truth[i] - linear_truth[j]) < -1e-12
                            for i, j in all_pairs)
    start = time.perf_counter()
    average = model_average_scores(result["scenario_scores"])
    aggregate_seconds = time.perf_counter() - start
    rows, choices = [], {}
    for decoder, vector in zip(DECODERS, (result["scores"], average), strict=True):
        metrics, selected = ranking_measures(vector, truth)
        decoder_seconds = aggregate_seconds + diagnostics["scenario_scoring_seconds"] if decoder != "point" else 0.
        selected_indices = [int(index) for index in selected]
        rows.append({
            **columns, "arm":name, "method":method, "selector":selector, "evidence_scaling":scaling,
            "decoder":decoder, "status":"completed", "comparisons":QUESTIONS,
            "range_questions":int(method == "IQ"), "charged_turns":QUESTIONS + int(method == "IQ"),
            "online_seconds":float(diagnostics["online_seconds"]) + decoder_seconds + metrics["rank_seconds"],
            "selector_seconds":diagnostics.get("stage_times", diagnostics.get("timing", {})).get("acquisition_seconds"),
            "oracle_seconds_excluded":diagnostics.get(
                "answer_seconds_excluded_current_session", diagnostics.get("timing", {}).get("answer_seconds", 0.)),
            "queried_curvature_reversals":queried_reversals,
            "power_mae":float(np.mean(np.abs(result["powers"] - powers))) if method == "IQ" else float(np.mean(np.abs(1. - powers))),
            **metrics,
        })
        choices[decoder] = selected_indices
    return {"rows":rows, "top10_indices":choices, "transcript":oracle.log,
            "estimated_weights":result["weights"], "estimated_powers":result.get("powers", np.ones(len(w))),
            "diagnostics":diagnostics, "proposals": [{
                key: reply.get(key) for key in ("proposal_count", "proposal_probe_count", "proposal_sha256")
            } for reply in result["history"]]}


def failure_rows(columns, arm, exc):
    name, method, selector, scaling = arm
    return [{**columns,"arm":name,"method":method,"selector":selector,"evidence_scaling":scaling,
             "decoder":decoder,"status":"failed","error":f"{type(exc).__name__}: {exc}"} for decoder in DECODERS]


def evaluate_linear_ceiling(case, data, truth, destination, columns):
    from rental_rank_diagnostics import linear_attainability

    if destination.is_file():
        return json.loads(destination.read_text(encoding="utf-8"))
    if case.truth == "linear":
        return None
    record = {**columns, **linear_attainability(data.X, truth, top_k=TOP_K, epsilon=EPSILON)}
    if case.track == "stress":
        # Independently verified by the strict mirrored-pair construction.
        record.update(analytic_linear_top1_impossible=True, analytic_linear_top10_excludes_true_winner=True)
        if record.get("exact_top1_weak") is True:
            raise ValueError("LP contradicts the stress generator's exact linear ranking bound")
    atomic_json(destination, record)
    return record


def run_benchmark(args, cases):
    from iq_rental import ensure_policy
    cached_policy = None
    all_rows, ceiling_rows = [], []
    for case in cases:
        path = args.output / "cases" / case.identifier
        path.mkdir(parents=True, exist_ok=True)
        print(f"Running {case.identifier}", flush=True)
        try:
            data, w, powers = prepare_case(case, args.cache_dir)
            truth = np.power(data.gold_X, powers) @ w
            columns = case_columns(case, len(w))
            identity = {"case":asdict(case),"metadata":data.metadata,"record_ids":data.ids,"feature_names":data.names,
                        "observed_hash":score_digest(data.X),"gold_hash":score_digest(data.gold_X),
                        "truth_hash":score_digest(truth)}
            identity_path = path/"data.json"
            if identity_path.is_file():
                stored = json.loads(identity_path.read_text(encoding="utf-8"))
                for key in ("observed_hash","gold_hash","truth_hash"):
                    if stored[key] != identity[key]:
                        raise ValueError("Case changed during resume")
            else:
                atomic_json(identity_path, identity)
            truth_path = path/"oracle.npz"
            if not truth_path.is_file():
                temp = path/".oracle.tmp.npz"
                np.savez_compressed(temp, scores=truth, weights=w, powers=powers)
                temp.replace(truth_path)
        except Exception as exc:
            for arm in ARMS:
                all_rows.extend(failure_rows(case_columns(case, None), arm, exc))
            print(f"  {type(exc).__name__}: {exc}", flush=True)
            write_csv(args.output/"ranking_metrics.csv", all_rows, METRIC_FIELDS)
            continue

        for arm in ARMS:
            output = path/f"{arm[0].lower()}.json"
            try:
                if output.is_file():
                    result = json.loads(output.read_text(encoding="utf-8"))
                else:
                    if cached_policy is None:
                        cached_policy = ensure_policy(args.cache_dir/"policy", epsilon=EPSILON)
                    result = run_arm(case, columns, data, truth, w, powers, arm, cached_policy)
                    atomic_json(output, result)
                all_rows.extend(result["rows"])
            except Exception as exc:
                all_rows.extend(failure_rows(columns, arm, exc))
                print(f"  {arm[0]}: {type(exc).__name__}: {exc}", flush=True)
        write_csv(args.output/"ranking_metrics.csv", all_rows, METRIC_FIELDS)
        # Diagnostic uses hidden utility exclusively after all methods have
        # selected every question and written their predictions.
        try:
            ceiling = evaluate_linear_ceiling(case, data, truth, path/"linear_attainability.json", columns)
            if ceiling is not None:
                ceiling_rows.append(ceiling)
        except Exception as exc:
            ceiling_rows.append({**columns,"status":"error","error":f"{type(exc).__name__}: {exc}"})
            print(f"  linear evaluator: {type(exc).__name__}: {exc}", flush=True)
        if ceiling_rows:
            fields = tuple(dict.fromkeys(field for row in ceiling_rows for field in row))
            write_csv(args.output/"linear_attainability.csv", ceiling_rows, fields)
    return all_rows


def scores_only(rows):
    return [row for row in rows if row["status"] == "completed"]


def means(rows):
    return {field: statistics.mean(row[field] for row in rows) for field in RANK_FIELDS}


def grouped(rows, keys):
    output = {}
    for row in rows:
        output.setdefault(tuple(row[key] for key in keys), []).append(row)
    return output


def ranking_reports(output, rows):
    group = ("track", "input_mode", "truth", "arm", "decoder")
    summary = []
    for key, records in grouped(rows, group).items():
        complete = scores_only(records)
        summary.append({**dict(zip(group,key)), "scheduled":len(records),"completed":len(complete),
                        **(means(complete) if complete else {})})
    write_csv(output/"ranking_summary.csv", summary, (*group,"scheduled","completed",*RANK_FIELDS))

    group = ("track", "input_mode", "truth")
    primary = [row for row in rows if row["arm"] in PRIMARY_ARMS and row["decoder"] == DECODERS[1]]
    pair_rows = []
    for key, items in grouped(primary, group).items():
        pairs = {}
        for item in items:
            bucket = pairs.setdefault(item["case_id"], {})
            if item["arm"] in bucket:
                raise ValueError("Primary comparison has duplicate method/case rows")
            bucket[item["arm"]] = item
        full = [pair for pair in pairs.values()
                if len(pair)==2 and all(x["status"]=="completed" for x in pair.values())]
        differences = [pair[PRIMARY_ARMS[0]]["relative_regret"] - pair[PRIMARY_ARMS[1]]["relative_regret"] for pair in full]
        record = {
            **dict(zip(group,key)), "scheduled_pairs":len(pairs), "complete_pairs":len(full),
            "iq_lower_regret":sum(delta < -1e-12 for delta in differences),
            "ample_lower_regret":sum(delta > 1e-12 for delta in differences),
            "regret_ties":sum(abs(delta) <= 1e-12 for delta in differences),
        }
        for prefix, name in zip(("iq","ample"), PRIMARY_ARMS, strict=True):
            if full:
                for metric, value in means([pair[name] for pair in full]).items():
                    record[f"{prefix}_{metric}"] = value
        pair_rows.append(record)
    fields = (*group,"scheduled_pairs","complete_pairs","iq_lower_regret","ample_lower_regret","regret_ties",
              *(f"{role}_{field}" for role in ("iq","ample") for field in RANK_FIELDS))
    write_csv(output/"primary_comparison.csv", pair_rows, fields)
    return pair_rows


def plot_ranking(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = [r for r in rows if r["complete_pairs"]]
    if not plotted:
        return
    labels = [("Stress" if row["track"] == "stress" else row["input_mode"].replace("_"," ").title()) +
              " · " + row["truth"] for row in plotted]
    y = np.arange(len(plotted))
    figure, axes = plt.subplots(1, 3, figsize=(12, max(3.8, .64 * len(y) + 2.)), layout="constrained")
    charts = (("top1_exact_hit","Exact top-one hit rate"),("top10_contains_oracle_winner","Top-10 contains true winner"),
              ("relative_regret","Mean relative regret"))
    for index, (axis, (field,title)) in enumerate(zip(axes,charts,strict=True)):
        for prefix, label, offset, color in (("iq","IQ rank + cumulative",-.19,"#315796"),
                                               ("ample","AMPLe rank",.19,"#a34832")):
            axis.barh(y+offset,[100*row[f"{prefix}_{field}"] for row in plotted],height=.34,color=color,label=label)
        axis.set_title(title)
        axis.set_xlabel("%")
        axis.set_yticks(y, labels if index==0 else [])
        axis.invert_yaxis()
        axis.grid(axis="x",alpha=.2)
    axes[0].legend(fontsize="small",loc="lower right")
    figure.suptitle("Matched 14 pair answers · model-averaged ranking")
    figure.savefig(output/"ranking_comparison.png",dpi=155)
    plt.close(figure)


def reload_metrics(path):
    with path.open(encoding="utf-8", newline="") as source:
        r = csv.DictReader(source)
        if not set(METRIC_FIELDS).issubset(set(r.fieldnames or [])):
            raise ValueError("The metrics file is not a ranking benchmark output")
        result = []
        for row in r:
            if row["status"] == "completed":
                for field in RANK_FIELDS:
                    value = row[field]
                    row[field] = {"True":1., "False":0.}[value] if value in ("True","False") else float(value)
            result.append(row)
        return result


def self_test():
    from ample_baseline import ample_self_test
    from rental_rank_diagnostics import linear_attainability
    from rental_rank_policy import rank_policy_self_test
    from rental_runner import self_test as reference_test

    reference_test()
    assert ample_self_test()
    assert rank_policy_self_test()
    for seed in (1, 42, 91, 2027):
        case = RankCase("stress","concave_corners","Synthetic",128,"structured","nonlinear",seed)
        data, weights, powers = structural_catalog(case)
        truth = np.power(data.gold_X,powers) @ weights
        exact = linear_attainability(data.X, truth, top_k=TOP_K)
        assert exact["exact_top1_weak"] is False
        a, _ = ranking_measures(truth, truth)
        b, _ = ranking_measures(data.X @ weights, truth)
        assert a["top1_exact_hit"] and a["top10_contains_oracle_winner"] and np.isclose(a["ndcg10"],1.)
        assert not b["top1_near_hit"] and not b["top10_contains_oracle_winner"]
    scores = model_average_scores([[0., 0.],[1., .5]])
    assert np.allclose(scores,[1.,.75])
    print("Ranking metrics, structural stress, LP bounds, and ranking acquisition fixtures passed.")


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("pilot","grid"), default="pilot")
    p.add_argument("--track", choices=("rental","stress","both"), default="both")
    p.add_argument("--input-mode", choices=("structured","listing_text","both"),default="structured")
    p.add_argument("--dataset", choices=("london","uci","both"),default="both")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("iq_ample_ranking_results"))
    p.add_argument("--cache-dir", type=Path, default=Path("iq_ample_rental_cache"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)
    if args.threads < 1 or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds):
        p.error("Use positive threads and nonnegative, distinct seeds")
    args.output = args.output.resolve()
    args.cache_dir = args.cache_dir.resolve()
    if not args.report_only and (args.cache_dir==args.output or args.cache_dir.is_relative_to(args.output)):
        p.error("Use a cache directory outside the result directory")
    return args


def main(argv=None):
    args=options(argv)
    with threadpool_limits(limits=args.threads):
        if args.self_test:
            self_test()
            return 0
        if args.report_only:
            rows=reload_metrics(args.output/"ranking_metrics.csv")
        else:
            cases=ranking_cases(args)
            manifest(args, cases)
            rows=run_benchmark(args, cases)
        primary=ranking_reports(args.output,rows)
        plot_ranking(args.output,primary)
        if not args.report_only:
            export_results(args.output)
        incomplete=sum(row["status"]!="completed" for row in rows)
        print(f"{len(rows)} ranking rows, {incomplete} incomplete. Results: {args.output}",flush=True)
        return int(bool(incomplete) and not args.report_only)


if __name__=="__main__":
    raise SystemExit(main())
