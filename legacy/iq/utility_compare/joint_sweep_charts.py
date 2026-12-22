"""Budget-sweep plots without counting reused new-system runs as new samples.

Every baseline budget is a separate paired comparison on the same seeded
catalog. The new system is run once per catalog with at most fifteen total
questions; its copied CSV rows are one shared reference, never independent
replicates. Baseline budgets specify adaptive comparisons in addition to d+2
initialization responses. Actual consumed questions remain a measured metric.
"""
from __future__ import annotations

from pathlib import Path
import textwrap
import numpy as np
import pandas as pd

from .joint_charts import (NEW_METHOD, IOD_METHOD, COLORS, METHOD_LABELS, sample_statistics,
                           summarize_joint_results, _prepare, _available, _completed, _truthy,
                           _method_label,write_new_coverage_diagnostics)

BUDGET = "iod_adaptive_budget"
CAP = "iod_requested_total_questions"
_SWEEP_FIELDS = {BUDGET, CAP, "shared_new_run", "source_new_run_id"}


def _prepare_sweep(frame):
    required = {BUDGET, CAP, "shared_new_run", "source_new_run_id", "n", "d", "seed", "method"}
    missing = required - set(frame)
    if missing:
        raise ValueError("Sweep result columns missing: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("No budget-sweep result rows to summarize")
    frame = frame.copy()
    budget = pd.to_numeric(frame[BUDGET], errors="coerce")
    if not np.isfinite(budget).all() or (budget < 0).any() or (budget != np.floor(budget)).any():
        raise ValueError("iod_adaptive_budget must contain nonnegative integers")
    frame[BUDGET] = budget.astype(int)
    if frame.duplicated(["n", "d", "seed", "method", BUDGET]).any():
        raise ValueError("Duplicate trial rows within a baseline budget")
    prepared = []
    for value, group in frame.groupby(BUDGET, sort=True):
        clean = _prepare(group)
        requested = pd.to_numeric(clean[CAP], errors="coerce")
        if not np.isfinite(requested).all() or not np.array_equal(requested.to_numpy(), (clean.d + 2 + value).to_numpy()):
            raise ValueError("IOD requested total must equal d+2 initialization plus adaptive budget")
        baseline = clean.method.eq(IOD_METHOD)
        actual = pd.to_numeric(clean.questions_total, errors="coerce")
        if (actual[baseline].dropna() > requested[baseline].loc[actual[baseline].notna()]).any():
            raise ValueError("IOD actual questions exceed its requested total")
        if (~_truthy(clean.loc[~baseline, "shared_new_run"])).any() or _truthy(clean.loc[baseline, "shared_new_run"]).any():
            raise ValueError("Only reused new-system rows must have shared_new_run=True")
        prepared.append(clean)
    frame = pd.concat(prepared, ignore_index=True)
    new = frame.loc[frame.method.eq(NEW_METHOD)]
    # All measured values, statuses and provenance must refer to one actual
    # run. Only the comparison's budget/cap and explicit sharing fields vary.
    compare_columns = [column for column in frame if column not in _SWEEP_FIELDS]
    for _, group in new.groupby(["n", "d", "seed"], sort=False):
        if group.source_new_run_id.isna().any() or group.source_new_run_id.astype(str).nunique() != 1:
            raise ValueError("Reused new-system rows require one source_new_run_id per seeded catalog")
        if any(group[column].nunique(dropna=False) != 1 for column in compare_columns):
            raise ValueError("Shared new-system measurements changed across baseline budgets")
    return frame.sort_values([BUDGET, "n", "d", "seed", "method"], kind="stable").reset_index(drop=True)


def summarize_joint_sweep(frame, expected_seeds=None):
    """Return per-budget method and paired summaries over independent seeds.

    Each summary row has an explicit budget. Never pool these rows across
    budgets: a new-system run supports several dependent comparisons.
    """
    frame = _prepare_sweep(frame)
    summaries, paired_summaries = [], []
    for budget, group in frame.groupby(BUDGET, sort=True):
        method, paired = summarize_joint_results(group, expected_seeds=expected_seeds)
        method[BUDGET] = budget
        method[CAP] = method.d + 2 + budget
        method["new_system_run_reused_across_budgets"] = method.method.eq(NEW_METHOD)
        paired[BUDGET] = budget
        if "d" in paired:
            paired[CAP] = paired.d + 2 + budget
        paired["new_system_run_reused_across_budgets"] = True
        summaries.append(method)
        paired_summaries.append(paired)
    return pd.concat(summaries, ignore_index=True), pd.concat(paired_summaries, ignore_index=True)


def write_joint_sweep_summaries(csv_path, output_dir, expected_seeds=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = _prepare_sweep(pd.read_csv(csv_path))
    method, paired = summarize_joint_sweep(frame, expected_seeds=expected_seeds)
    unique = frame.loc[frame.method.eq(NEW_METHOD)].drop_duplicates(["n", "d", "seed"])
    # Remove the arbitrary budget attached to the first CSV copy. These rows
    # are the actual new-system measurements, each represented exactly once.
    unique = unique.drop(columns=[BUDGET, CAP])
    paths = []
    for name, data in (("sweep_method_summary.csv", method),
                       ("sweep_paired_summary.csv", paired),
                       ("sweep_unique_new_runs.csv", unique),
                       ("sweep_comparison_diagnostics.csv", sweep_comparison_diagnostics(frame))):
        path = output / name
        temporary = path.with_suffix(".csv.tmp")
        data.to_csv(temporary, index=False)
        temporary.replace(path)
        paths.append(path)
    write_new_coverage_diagnostics(unique,output)
    return paths


def sweep_comparison_diagnostics(frame):
    """Paired realized goal checks; missing/coverage-invalid alpha never passes."""
    frame = _prepare_sweep(frame)
    keys = ["n", "d", "seed", BUDGET, CAP]
    columns = ["status", "completed", "questions_total", "adaptive_questions",
               "formal_alpha", "coverage_valid", "system_run_seconds","membership_scope","membership_certified",
               "recall","precision","false_negative","set_size","returned_fraction","returns_all",
               "empirical_formal_alpha","empirical_bounded_spill","empirical_coverage_valid",
               "empirical_recall","empirical_false_negative","empirical_set_size","empirical_returned_fraction",
               "envelope_formal_alpha","envelope_set_size","certificate_excluded_count",
               "certificate_unresolved_count","certificate_time_exhausted","certificate_fallback_reason"]
    pieces = []
    for method, prefix in ((NEW_METHOD, "new"), (IOD_METHOD, "iod")):
        data = frame.loc[frame.method.eq(method)].copy()
        for name in columns:
            if name not in data:
                data[name] = np.nan
        data[prefix + "_available"] = _available(data)
        pieces.append(data[keys + columns + [prefix + "_available"]].rename(
            columns={name: prefix + "_" + name for name in columns}))
    result = pieces[0].merge(pieces[1], on=keys, how="outer", validate="one_to_one")
    for prefix in ("new", "iod"):
        result[prefix + "_coverage_valid"] = _truthy(result[prefix + "_coverage_valid"].fillna(False))
    alpha_new = pd.to_numeric(result.new_formal_alpha, errors="coerce")
    alpha_iod = pd.to_numeric(result.iod_formal_alpha, errors="coerce")
    eligible = (result.new_coverage_valid & result.iod_coverage_valid &
                np.isfinite(alpha_new) & np.isfinite(alpha_iod) &
                result.new_available.fillna(False) & result.iod_available.fillna(False))
    result["alpha_comparison_available"] = eligible
    result["alpha_goal_met"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result.loc[eligible, "alpha_goal_met"] = (alpha_new[eligible] <= alpha_iod[eligible])
    runtime_new = pd.to_numeric(result.new_system_run_seconds, errors="coerce")
    runtime_iod = pd.to_numeric(result.iod_system_run_seconds, errors="coerce")
    measured = (np.isfinite(runtime_new) & np.isfinite(runtime_iod) & (runtime_new > 0) &
                (runtime_iod > 0) & result.new_available.fillna(False) & result.iod_available.fillna(False))
    result["speedup_iod_over_new"] = np.nan
    result.loc[measured, "speedup_iod_over_new"] = runtime_iod[measured] / runtime_new[measured]
    measured_size=pd.to_numeric(result.new_set_size,errors="coerce")
    full=pd.Series(pd.NA,index=result.index,dtype="boolean")
    known=np.isfinite(measured_size)
    full.loc[known]=measured_size[known].eq(result.loc[known,"n"])
    result["new_returns_all"]=full
    result["new_selectivity_warning"]="Assess returned fraction and alpha alongside coverage"
    result.loc[full.fillna(False),"new_selectivity_warning"]="FULL CATALOG RETAINED: coverage does not establish selectivity"
    result.loc[~known,"new_selectivity_warning"]="No returned-set measurement available"
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def plot_joint_sweep(csv_path, output_dir):
    """Three overview figures, each containing every (tuple,dimension) case.

    Each case uses two vertically stacked axes to keep quality, runtime,
    question count and completion percentages on separately labeled scales.
    """
    import matplotlib.pyplot as plt

    frame = _prepare_sweep(pd.read_csv(csv_path))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    single_run = bool(frame.groupby(["n", "d", "method", BUDGET]).seed.nunique().eq(1).all())
    statistics_note = (
        "Single measured run per size and budget; no averages or confidence intervals. Alpha excludes coverage-invalid runs. Anytime results are included."
        if single_run else
        "Means and 95% t intervals use independent seeds; no interval for fewer than two seeds. Alpha excludes coverage-invalid runs. Anytime results are included.")
    dimensions = sorted(frame.d.unique())
    tuple_counts = sorted(frame.n.unique())
    budgets = sorted(frame[BUDGET].unique())
    available = frame.loc[_available(frame)]
    unique_new = available.loc[available.method.eq(NEW_METHOD)].drop_duplicates(["n", "d", "seed"])
    new_label=_method_label(NEW_METHOD,frame)
    new_short=("New certified" if new_label==METHOD_LABELS[NEW_METHOD] else
               "New empirical (uncertified)" if "finite ensemble" in new_label else "New (see scope)")
    paths = []

    def draw(ax, group, reference, metric, ylabel, *, scale=1., color=None, style="-", reference_color=None, label=None):
        color = color or COLORS[IOD_METHOD]
        reference_color = reference_color or COLORS[NEW_METHOD]
        label = label or ""
        points = [(budget, sample_statistics(group.loc[group[BUDGET].eq(budget), metric] * scale)) for budget in budgets]
        means = np.array([stats["mean"] for _, stats in points])
        if np.isfinite(means).any():
            ax.plot(budgets, means, "o" + style, color=color, lw=1.6,
                    label="IOD" + (" " + label if label else ""), ms=4)
        for budget, stats in points:
            if stats["count"] > 1:
                ax.errorbar([budget], [stats["mean"]],
                    yerr=[[max(0., stats["mean"] - stats["ci95_low"])], [max(0., stats["ci95_high"] - stats["mean"])]],
                    fmt="none", color=color, capsize=2)
        stats = sample_statistics(reference[metric] * scale)
        if stats["count"]:
            ax.axhline(stats["mean"], color=reference_color, ls="--" if style == "-" else ":", lw=1.6,
                label=new_short + (" " + label if label else "") + " (shared ≤15)")
            if stats["count"] > 1:
                ax.axhspan(stats["ci95_low"], stats["ci95_high"], color=reference_color, alpha=.08)
        ax.set_ylabel(ylabel)

    def completion(ax, group, reference):
        for field, color, label, style in (("completed", "#3F6FA0", "complete", "-"),
                                           ("alpha_valid", "#8064A2", "valid alpha", ":")):
            values = []
            for budget in budgets:
                subset = group.loc[group[BUDGET].eq(budget)]
                planned = pd.to_numeric(subset.get("expected_runs", pd.Series(dtype=float)), errors="coerce").dropna()
                denominator = int(planned.max()) if len(planned) else len(subset)
                count = int(_completed(subset).sum()) if field == "completed" else int((_available(subset) & subset.formal_alpha.notna()).sum())
                values.append(100. * count / denominator if denominator else np.nan)
            ax.plot(budgets, values, "o" + style, color=color, lw=1.5, label="IOD " + label, ms=4)
            if len(reference):
                planned = pd.to_numeric(reference.get("expected_runs", pd.Series(dtype=float)), errors="coerce").dropna()
                denominator = int(planned.max()) if len(planned) else len(reference)
                count = int(_completed(reference).sum()) if field == "completed" else int((_available(reference) & reference.formal_alpha.notna()).sum())
                ax.axhline(100. * count / max(1, denominator), color="#16867C" if field == "completed" else "#9B6A26",
                    ls="--" if field == "completed" else ":", lw=1.4, label=new_short+" "+label+" (shared)")
        ax.set_ylabel("Planned seeds (%)")
        ax.set_ylim(0, 105)

    for kind, title in (("alpha_runtime", "Realized alpha and active runtime"),
                        ("membership", "Membership precision, recall and returned fraction"),
                        ("questions_completion", "Actual questions and completion status")):
        width=max(7.,5.1*len(dimensions));height=4.9*len(tuple_counts)+1.7
        fig = plt.figure(figsize=(width,height))
        grid = fig.add_gridspec(len(tuple_counts), len(dimensions), hspace=.5, wspace=.35)
        for row, n in enumerate(tuple_counts):
            for column, d in enumerate(dimensions):
                inner = grid[row, column].subgridspec(2, 1, hspace=.13)
                upper = fig.add_subplot(inner[0])
                lower = fig.add_subplot(inner[1], sharex=upper)
                group = available.loc[available.n.eq(n) & available.d.eq(d) & available.method.eq(IOD_METHOD)]
                reference = unique_new.loc[unique_new.n.eq(n) & unique_new.d.eq(d)]
                upper.set_title(f"{n:,} tuples · {d:,} attributes", fontsize=10.5)
                if kind == "alpha_runtime":
                    draw(upper, group, reference, "formal_alpha", "Alpha (valid coverage)")
                    draw(lower, group, reference, "system_run_seconds", "Active seconds")
                elif kind == "membership":
                    draw(upper, group, reference, "precision", "Precision / returned (%)", scale=100., label="precision")
                    draw(upper, group, reference, "returned_fraction", "Precision / returned (%)", scale=100.,
                         color="#8064A2", reference_color="#9B6A26", style=":", label="returned")
                    draw(lower, group, reference, "recall", "Recall (%)", scale=100.)
                    full=reference.set_size.notna()&reference.set_size.eq(reference.n)
                    if full.any():
                        upper.set_title(f"{n:,} tuples · {d:,} attributes\nFull catalog retained: {int(full.sum())}/{int(reference.set_size.notna().sum())} new runs",fontsize=9.5)
                    upper.set_ylim(0, 105)
                    lower.set_ylim(0, 105)
                else:
                    draw(upper, group, reference, "questions_total", "Actual total questions")
                    upper.plot(budgets, [d + 2 + budget for budget in budgets], color="#666666", ls=":",
                        label=f"IOD cap: {d + 2} init + adaptive", lw=1.3)
                    all_group = frame.loc[frame.n.eq(n) & frame.d.eq(d) & frame.method.eq(IOD_METHOD)]
                    all_reference = frame.loc[frame.n.eq(n) & frame.d.eq(d) & frame.method.eq(NEW_METHOD)].drop_duplicates(["n", "d", "seed"])
                    completion(lower, all_group, all_reference)
                for ax in (upper, lower):
                    ax.set_xticks(budgets)
                    ax.grid(alpha=.2)
                    ax.margins(x=.08, y=.18)
                    if ax.lines:
                        ax.legend(fontsize=6.8, frameon=False, loc="best")
                    else:
                        ax.text(.5, .5, "No valid measurements", ha="center", transform=ax.transAxes)
                upper.tick_params(labelbottom=False)
                lower.set_xlabel("IOD requested adaptive comparisons", fontsize=9)
        heading=textwrap.fill(title+" versus IOD adaptive budget",width=max(50,int(width*9)))
        fig.suptitle(heading,fontsize=14,y=.99)
        footer=(new_label+". IOD requested total = attributes + 2 initialization + adaptive budget. "
                "Actual consumption can be lower. New runs are reused once per seeded catalog.\n"+statistics_note)
        wrapped="\n".join(textwrap.fill(part,width=max(90,int(width*18))) for part in footer.splitlines())
        fig.text(.025,.025,wrapped,fontsize=8.2,va="bottom")
        footer_height=.22*len(wrapped.splitlines())+.38
        title_height=.27*len(heading.splitlines())+.3
        fig.subplots_adjust(top=1.-title_height/height,bottom=footer_height/height)
        path = output / f"sweep_{kind}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(path)
    write_joint_sweep_summaries(csv_path, output.parent)
    return paths
