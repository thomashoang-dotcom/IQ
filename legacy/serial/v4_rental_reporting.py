"""Score submitted rental outputs and report paired, coverage-aware results."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from rental_runner import EPSILON, evaluate_membership, near_optimal


GROUPS = ("dataset", "city", "n", "input_mode", "truth", "opening", "comparison_view", "output")
VIEWS = {"equal_turns": 15, "equal_pairs": 14}
DECISIONS = ("point_epsilon_set", "top10")
HEADER = ("case_id", "dataset", "city", "n", "input_mode", "truth", "opening", "seed", "comparison_view", "output")


def submit_point(scores, ids):
    """Freeze the two complete-catalog decisions before evaluation sees them."""
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(ids),) or len(set(ids)) != len(ids):
        raise ValueError("A full score vector must align with unique eligible IDs")
    start = perf_counter()
    point = np.flatnonzero(near_optimal(values, EPSILON)).tolist()
    membership_seconds = perf_counter() - start
    start = perf_counter()
    rank = np.lexsort((np.asarray(ids, dtype=str), -values))[:10].tolist()
    ranking_seconds = perf_counter() - start
    return {"point_epsilon_set": (point, membership_seconds), "top10": (rank, ranking_seconds)}


def output_metrics(truth, selected):
    score = evaluate_membership(truth, selected, EPSILON)
    score["recall"] = 1 - score["missed_targets"] / score["true_targets"]
    return score


def score_snapshot(snapshot, ids, truth):
    decisions = {}
    for output, (selected, seconds) in submit_point(snapshot["scores"], ids).items():
        row = {"selected": selected, **output_metrics(truth, selected),
               "output_seconds": seconds, "online_seconds": snapshot["online_seconds"] + seconds}
        if output == "top10":
            optimum = float(np.max(truth))
            best = float(truth[selected[0]])
            row.update(top1_exact=best >= optimum - 1e-12,
                       top1_near_optimal=bool(near_optimal(truth)[selected[0]]),
                       top1_relative_regret=(optimum - best) / optimum if optimum else 0.)
        decisions[output] = row
    return decisions


def result_rows(case):
    metadata = case["case"]
    for view, count in VIEWS.items():
        for method, result in case["methods"].items():
            snapshot = result.get("snapshots", {}).get(str(15 if method == "IQ" else count), {})
            for output in DECISIONS:
                decision = snapshot.get("decisions", {}).get(output, {})
                yield {**metadata, "comparison_view": view, "output": output,
                       "method": method, "backend": result["backend"], "status": result["status"],
                       "run_id": result["run_id"], "error": result.get("error"),
                       "timing_origin": result.get("timing_origin"),
                       "charged_turns": snapshot.get("charged_turns"), "comparisons": snapshot.get("comparisons"),
                       **{key: value for key, value in decision.items() if key != "selected"}}


def pairs_and_summary(rows):
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[row["case_id"], row["comparison_view"], row["output"]][row["method"]] = row
    pairs, by_group = [], defaultdict(list)
    for pair in by_pair.values():
        iq, ample = pair["IQ"], pair["AMPLe"]
        both = iq["status"] == ample["status"] == "completed"
        covered = bool(both and iq.get("alpha") is not None and ample.get("alpha") is not None)
        row = {key: iq[key] for key in HEADER}
        row.update(both_completed=both, both_alpha_defined=covered)
        for label, method in [("iq", iq), ("ample", ample)]:
            for field in ("backend", "status", "charged_turns", "comparisons", "precision", "alpha", "alpha_status",
                          "recall", "missed_targets", "returned_fraction", "true_targets", "online_seconds"):
                row[f"{label}_{field}"] = method.get(field)
        for field in ("precision", "online_seconds", "alpha"):
            available = covered if field == "alpha" else both
            row[f"{field}_delta_iq_minus_ample"] = iq[field] - ample[field] if available else None
        pairs.append(row)
        by_group[tuple(row[key] for key in GROUPS)].append(row)
    summaries = []
    for key, group in by_group.items():
        completed = [row for row in group if row["both_completed"]]
        covered = [row for row in completed if row["both_alpha_defined"]]
        row = {**dict(zip(GROUPS, key, strict=True)), "pairs": len(group), "both_completed": len(completed),
               "both_alpha_defined": len(covered), "iq_backend": group[0]["iq_backend"]}
        for label in ("iq", "ample"):
            row[f"{label}_completed"] = sum(r[f"{label}_status"] == "completed" for r in group)
            row[f"{label}_alpha_defined"] = sum(r[f"{label}_alpha"] is not None for r in group)
            for metric in ("precision", "alpha", "online_seconds"):
                support = covered if metric == "alpha" else completed
                row[f"{label}_mean_{metric}"] = mean(r[f"{label}_{metric}"] for r in support) if support else None
        summaries.append(row)
    return pairs, summaries


def write_csv(path, rows, identifiers=()):
    fields = list(dict.fromkeys([*identifiers, *(key for row in rows for key in row)]))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_headline(path, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in summaries if r["output"] == "point_epsilon_set" and r["comparison_view"] == "equal_turns"]
    if not rows:
        return
    order = sorted(rows, key=lambda r: tuple(r[k] for k in GROUPS))
    positions = np.arange(len(order))
    labels = [f"{r['city']} · {r['n']} · {r['input_mode'].replace('listing_text', 'description')} · "
              f"{r['truth']} · {r['opening']}" for r in order]
    fig, axes = plt.subplots(1, 3, figsize=(15, max(3.5, len(order) * .33 + 1.4)), sharey=True)
    for axis, (field, title) in zip(axes, [("precision", "Precision"), ("alpha", "Alpha on common coverage"),
                                         ("online_seconds", "Warm online seconds")], strict=True):
        for method, marker, color, offset in [("iq", "o", "#1656a2", -.11), ("ample", "s", "#a34a05", .11)]:
            values = np.asarray([r[f"{method}_mean_{field}"] for r in order], dtype=float)
            axis.scatter(values, positions + offset, marker=marker, color=color,
                         label="IQ v4" if method == "iq" else "AMPLe vol-mo")
        if field == "alpha":
            for position, row in enumerate(order):
                axis.text(.98, position, f"{row['both_alpha_defined']}/{row['both_completed']}",
                          transform=axis.get_yaxis_transform(), va="center", ha="right", fontsize=8, color="#505050")
            axis.margins(x=.35)
        axis.set_title(title)
        axis.grid(axis="x", alpha=.2)
        axis.set_ylim(len(order) - .5, -.5)
    axes[0].set_yticks(positions, labels, fontsize=8)
    axes[2].legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    fig.suptitle(f"Near-optimal sets · 15 charged turns · IQ backend {order[0]['iq_backend']}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def create_report(output, manifest, cases):
    root = Path(output)
    rows = [row for case in cases for row in result_rows(case)]
    pairs, summaries = pairs_and_summary(rows)
    native = [{**case["case"], **{key: value for key, value in row.items() if key != "selected"}}
              for case in cases for row in case.get("native", [])]
    runs = [{**case["case"], "method": method, **{k: r.get(k) for k in (
        "run_id", "backend", "status", "error", "timing_origin", "native_seconds", "generation_calls")}}
        for case in cases for method, r in case["methods"].items()]
    write_csv(root / "metrics.csv", rows, (*HEADER, "method", "status"))
    write_csv(root / "paired.csv", pairs, (*HEADER, "both_completed", "both_alpha_defined"))
    write_csv(root / "summary.csv", summaries, (*GROUPS, "pairs", "both_completed", "both_alpha_defined"))
    write_csv(root / "native.csv", native, ("case_id", "method", "output", "status"))
    write_csv(root / "runs.csv", runs, ("case_id", "method", "status"))
    plot_headline(root / "headline_metrics.png", summaries)
    to_text = lambda value: "—" if value is None else f"{value:.4f}"
    config = manifest["identity"]["settings"]
    full_suite = "scope" in config
    heading = "# IQ v4 and AMPLe on real and synthetic catalogs" if full_suite else "# IQ v4 and AMPLe on real rental catalogs"
    lines = [heading, "",
             f"IQ backend `{config['backend']}` · AMPLe sampling `{config['sampling']}` · ε = {EPSILON}", "",
             "Evaluation users have simulated utilities. Each IQ trajectory supplies one range answer "
             "and fourteen pair choices. AMPLe's fourteen- and fifteen-choice checkpoints share one trajectory.", "",
             "## Matched near-optimal sets at 15 charged turns", "",
             "Precision and seconds average completed pairs. Alpha averages only pairs with full coverage in both sets. "
             "A missing alpha after a target miss is an evaluation outcome. Warm online time covers the matched output. "
             "Native IQ certification and summary timings are in the per-case diagnostics. The generated summary "
             "on imputed description features is a model trace outside the oracle-coverage certificate scope.", "",
             "| City and size | Input | Truth | Opening | Completed pairs | Both alpha defined | Precision IQ / AMPLe | Alpha IQ / AMPLe | Online seconds IQ / AMPLe |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summaries:
        if row["comparison_view"] == "equal_turns" and row["output"] == "point_epsilon_set":
            results = " | ".join(" / ".join(to_text(row[f"{m}_mean_{field}"]) for m in ("iq", "ample"))
                                 for field in ("precision", "alpha", "online_seconds"))
            lines.append(f"| {row['city']} {row['n']} | {row['input_mode']} | {row['truth']} | {row['opening']} | "
                         f"{row['both_completed']}/{row['pairs']} | {row['both_alpha_defined']}/{row['both_completed']} | {results} |")
    statuses = defaultdict(int)
    for row in runs:
        statuses[row["method"], row["status"]] += 1
    lines.extend(["", "## Execution", ""])
    lines.extend(f"- {method} {status} · {count}" for (method, status), count in sorted(statuses.items()))
    if full_suite:
        lines += ["", f"Runtime scope `{config['runtime_scope']}` with {config['slots']} case slots and "
                  f"{config['cpu_threads']} configured model/CPU threads. Concurrent measurements include shared compute and "
                  "server scheduling. Use the serial setting for isolated latency. `coverage.csv` reports complete pairs by catalog and size."]
    lines += ["", "See `paired.csv` for both budgets and Top-10, `native.csv` for native sets and controls, and "
              "the per-case JSON files for traces, model counters, parameters, scores, and inputs.", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def self_test():
    truth = np.array([1., .96, .8, .2])
    assert output_metrics(truth, [0])["alpha_status"] == "missed_targets"
    assert output_metrics(truth, [0, 1])["alpha"] == 0.
    assert np.isclose(output_metrics(truth, [0, 1, 2])["alpha"], .16)
    assert submit_point([.2, .8, .8], ["c", "b", "a"])["top10"][0] == [2, 1, 0]
