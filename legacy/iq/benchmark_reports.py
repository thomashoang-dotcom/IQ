"""Tables, figures, and export for the IOD / Interactive Search comparison."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from numbers import Integral, Real
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


IDENTITY = ("case_id", "method", "status", "stop_reason")
BUDGETS = ("charged_turns", "comparisons")
COMMON = IDENTITY + BUDGETS + ("online_seconds",)
TOP = COMMON + ("recommendation_id", "regret", "hit")
SET = COMMON + (
    "output_type",
    "precision",
    "recall",
    "returned_fraction",
    "missed_targets",
    "alpha",
    "alpha_status",
)
CONTEXT = (
    "truth_family",
    "protocol",
    "n_tuples",
    "n_attributes",
    "requested_turns",
    "requested_comparisons",
    "regret_threshold",
    "training_seconds",
    "preprocessing_seconds",
    "model_load_seconds",
    "peak_memory_bytes",
    "measurement_status",
)
VIEW_NAMES = {
    "recommendations": "Shared single-item recommendation",
    "recommendation_summary": "Cases meeting the recommendation threshold",
    "membership": "Membership outputs and controls",
    "recommendation_trajectory": "Single-item results at available turn budgets",
    "fitting_replay": "Frozen-transcript fitting diagnostic",
    "native_reference": "Author algorithms on their native reference tasks",
}
FIGURE_NAMES = {
    "regret_by_turns": "True regret versus interaction budget",
    "membership_selectivity": "Evaluated recall versus returned fraction",
}
FULL_COVERAGE_TOL = 1e-9


@dataclass
class BenchmarkReports:
    """Prepared notebook views and paths to the downloadable results."""

    tables: dict
    figures: dict
    output_dir: Path | None
    archive_path: Path | None


def _scalar_missing(value):
    return value is None or value is pd.NA or (
        isinstance(value, Real) and math.isnan(float(value))
    )


def _assert_finite(value, name, label, *, lower=0.0, upper=None):
    if _scalar_missing(value):
        return
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label}: {name} must be a number or missing")
    number = float(value)
    if not math.isfinite(number) or number < lower or (upper is not None and number > upper):
        raise ValueError(f"{label}: invalid {name} {value!r}")


def _assert_count(value, name, label):
    if _scalar_missing(value):
        return
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{label}: {name} must be a nonnegative integer or missing")


def _validate(row, schema, panel):
    label = f"{panel} {row.get('case_id', '?')}/{row.get('method', '?')}"
    missing = set(schema).difference(row)
    if missing:
        raise ValueError(f"{label}: missing fields {', '.join(sorted(missing))}")
    for name in IDENTITY:
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f"{label}: {name} must be a nonempty string")
    for name in BUDGETS + ("requested_turns", "requested_comparisons", "budget"):
        _assert_count(row.get(name), name, label)
    for name in (
        "online_seconds",
        "training_seconds",
        "preprocessing_seconds",
        "model_load_seconds",
        "peak_memory_bytes",
    ):
        _assert_finite(row.get(name), name, label)
    turns = row["charged_turns"]
    comparisons = row["comparisons"]
    if not _scalar_missing(turns) and not _scalar_missing(comparisons) and comparisons > turns:
        raise ValueError(f"{label}: comparison count exceeds total charged turns")
    if "budget" in schema:
        if _scalar_missing(row["budget"]):
            raise ValueError(f"{label}: budget must be supplied for a trajectory")
        if not _scalar_missing(turns) and turns > row["budget"]:
            raise ValueError(f"{label}: consumed turns exceed the available budget")
    if "recommendation_id" in schema:
        _validate_recommendation(row, label)
    if "output_type" in schema:
        _validate_membership(row, label)


def _validate_recommendation(row, label):
    _assert_finite(row.get("regret_threshold"), "regret_threshold", label, upper=1.0)
    _assert_finite(row["regret"], "regret", label, upper=1.0 + FULL_COVERAGE_TOL)
    hit = row["hit"]
    if not _scalar_missing(hit) and not isinstance(hit, (bool, np.bool_)):
        raise ValueError(f"{label}: hit must be Boolean or missing")
    has_hit = not _scalar_missing(hit) and bool(hit)
    if _scalar_missing(row["recommendation_id"]) and (
        not _scalar_missing(row["regret"]) or has_hit
    ):
        raise ValueError(f"{label}: a missing recommendation cannot have regret or count as a hit")
    threshold = row.get("regret_threshold")
    if (
        not _scalar_missing(hit)
        and not _scalar_missing(row["regret"])
        and not _scalar_missing(threshold)
        and abs(float(row["regret"]) - float(threshold)) > FULL_COVERAGE_TOL
        and bool(hit) != (row["regret"] <= threshold)
    ):
        raise ValueError(f"{label}: hit disagrees with regret and its cutoff")


def _validate_membership(row, label):
    for name in ("output_type", "alpha_status"):
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f"{label}: {name} must be a nonempty string")
    for name in ("precision", "recall", "returned_fraction"):
        _assert_finite(row[name], name, label, upper=1.0)
    _assert_count(row["missed_targets"], "missed_targets", label)
    _assert_finite(row["alpha"], "alpha", label)

    recall = row["recall"]
    misses = row["missed_targets"]
    full_recall = not _scalar_missing(recall) and abs(float(recall) - 1.0) <= FULL_COVERAGE_TOL
    full_coverage = full_recall and not _scalar_missing(misses) and misses == 0
    if not _scalar_missing(recall) and not _scalar_missing(misses) and full_recall != (misses == 0):
        raise ValueError(f"{label}: recall and missed-target count disagree")
    defined_alpha = not _scalar_missing(row["alpha"])
    alpha_status = row["alpha_status"].strip().lower()
    if alpha_status in {"defined", "evaluated", "valid"} and not defined_alpha:
        raise ValueError(f"{label}: alpha status says a value is available, but alpha is missing")
    if defined_alpha:
        if not full_coverage:
            raise ValueError(f"{label}: alpha requires full evaluated target coverage")
        if alpha_status.startswith(("undefined", "unavailable", "not_applicable")):
            raise ValueError(f"{label}: alpha status marks a reported alpha as unavailable")
        false_positives = row.get("false_positives")
        if not _scalar_missing(false_positives) and false_positives == 0 and row["alpha"] != 0.0:
            raise ValueError(f"{label}: alpha must be zero without false positives")
    reported_certificate = row.get("certified", None)
    if reported_certificate is True and str(row["output_type"]).lower().startswith("empirical"):
        raise ValueError(f"{label}: an empirical output cannot claim an online certificate")


def _frame(rows, schema, panel):
    records = []
    for source in rows:
        row = dict(source)
        if schema:
            _validate(row, schema, panel)
        records.append(row)
    leading = CONTEXT + schema
    if not records:
        return pd.DataFrame(columns=list(dict.fromkeys(leading)))
    frame = pd.DataFrame.from_records(records)
    columns = [column for column in dict.fromkeys(leading) if column in frame]
    columns.extend(column for column in frame if column not in columns)
    return frame[columns]


def _recommendation_summary(frame):
    if frame.empty:
        return pd.DataFrame()
    group_fields = [
        key for key in ("truth_family", "protocol", "requested_turns", "method") if key in frame
    ]
    records = []
    for group, subset in frame.groupby(group_fields, sort=False, dropna=False):
        group = group if isinstance(group, tuple) else (group,)
        record = dict(zip(group_fields, group))
        recommendation_count = sum(not _scalar_missing(value) for value in subset.recommendation_id)
        hit_count = sum(not _scalar_missing(value) and bool(value) for value in subset.hit)
        attempted = int((subset.status != "not_run").sum())
        record.update(
            cases=len(subset),
            attempted=attempted,
            recommendations=recommendation_count,
            hits=hit_count,
            hit_rate=hit_count / attempted if attempted else None,
            cases_with_measured_online_seconds=int(subset.online_seconds.notna().sum()),
        )
        records.append(record)
    return pd.DataFrame.from_records(records)


def _case_axes(frame, *, x_label, y_label):
    keys = ["case_id"]
    keys.extend(name for name in ("truth_family", "protocol") if name in frame)
    cases = list(frame.groupby(keys, sort=False, dropna=False))
    ncols = min(2, len(cases))
    nrows = math.ceil(len(cases) / ncols)
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(6.4 * ncols, 3.9 * nrows), squeeze=False, layout="constrained"
    )
    active = []
    for index, axis in enumerate(axes.flat):
        if index >= len(cases):
            axis.set_visible(False)
            continue
        key, selection = cases[index]
        title = key if isinstance(key, str) else " · ".join(str(part) for part in key if not pd.isna(part))
        axis.set(title=title, xlabel=x_label, ylabel=y_label)
        axis.grid(True, alpha=0.22)
        active.append((axis, selection))
    return figure, active


def _regret_figure(top, trajectory):
    endpoints = top.dropna(subset=["regret", "charged_turns"]).copy()
    paths = trajectory.dropna(subset=["regret", "budget"]).copy()
    if paths.empty:
        budget = "charged_turns"
        source = endpoints.assign(is_path=False)
    else:
        budget = "budget"
        endpoints[budget] = endpoints["charged_turns"]
        if "requested_turns" in endpoints:
            endpoints[budget] = endpoints["requested_turns"].fillna(endpoints[budget])
        source = pd.concat([paths.assign(is_path=True), endpoints.assign(is_path=False)])
    if source.empty:
        return None
    x_label = "Available charged turns" if budget == "budget" else "Charged turns consumed"
    figure, panels = _case_axes(source, x_label=x_label, y_label="True relative regret")
    for axis, subset in panels:
        for method, rows in subset.groupby("method", sort=False):
            path = rows[rows["is_path"]].sort_values(budget)
            endpoints = rows[(~rows["is_path"]) & (~rows[budget].isin(path[budget]))]
            if path.empty:
                axis.plot(endpoints[budget], endpoints["regret"], "o", markersize=5, label=method)
            else:
                line, = axis.plot(path[budget], path["regret"], "o-", markersize=4, label=method)
                axis.plot(endpoints[budget], endpoints["regret"], "o", markersize=5, color=line.get_color())
        cutoff = subset["regret_threshold"].dropna().unique() if "regret_threshold" in subset else []
        if len(cutoff) == 1:
            axis.axhline(cutoff[0], color="0.45", linestyle="--", linewidth=1, label="Hit cutoff")
        axis.set_ylim(bottom=0.0)
        axis.legend(fontsize="small")
    return figure


def _membership_figure(membership):
    source = membership.dropna(subset=["recall", "returned_fraction"])
    if source.empty:
        return None
    figure, panels = _case_axes(
        source, x_label="Fraction of full catalog returned", y_label="Evaluated recall"
    )
    for axis, subset in panels:
        labels = subset["method"].astype(str) + " · " + subset["output_type"].astype(str)
        for label, rows in subset.groupby(labels, sort=False):
            axis.scatter(rows["returned_fraction"], rows["recall"], label=label, alpha=0.75)
        axis.set(xlim=(-0.03, 1.04), ylim=(-0.03, 1.04))
        axis.legend(fontsize="x-small")
    return figure


def _json_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA or isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_bundle(output_dir, tables, figures, audit):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, table in tables.items():
        if table.empty:
            continue
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False, na_rep="")
        files.append(path)
    for name, figure in figures.items():
        path = output_dir / f"{name}.png"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        files.append(path)
    manifest = {
        "format_version": 1,
        "tables": {name: len(table) for name, table in tables.items()},
        "figures": list(figures),
        "metric_scope": {
            "regret": "Relative utility loss of the single recommended item.",
            "alpha": "Evaluated additive spill, defined only with full target coverage.",
            "hit_rate": "Near-optimal recommendations divided by all cases in the group.",
            "returned_fraction": "Number of returned items divided by original catalog size.",
            "online_seconds": "Run-level computation stated in the supplied measurement audit.",
        },
        "audit": audit if audit is not None else {},
    }
    manifest_path = output_dir / "audit.json"
    manifest_path.write_text(
        json.dumps(_json_value(manifest), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    files.append(manifest_path)
    archive_path = output_dir / "iod_isrl_benchmark_results.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.name)
    return archive_path


def build_reports(
    top_rows,
    set_rows,
    *,
    trajectory_rows=(),
    diagnostic_rows=(),
    native_rows=(),
    audit=None,
    out_dir=None,
):
    """Validate, prepare, and optionally save matched comparison panels.

    Row inputs are iterables of mappings with fields defined in TOP and SET.
    A trajectory row additionally supplies an integer available charged-turn budget.
    Methods without an output should preserve the row with unavailable metrics.
    The native reference stays outside the matched-budget summary and plots.
    """
    top = _frame(top_rows, TOP, "recommendation")
    membership = _frame(set_rows, SET, "membership")
    trajectory = _frame(trajectory_rows, TOP + ("budget",), "trajectory")
    diagnostic = _frame(diagnostic_rows, (), "fitting replay")
    native = _frame(native_rows, TOP, "native reference")
    tables = {
        "recommendations": top,
        "recommendation_summary": _recommendation_summary(top),
        "membership": membership,
        "recommendation_trajectory": trajectory,
        "fitting_replay": diagnostic,
        "native_reference": native,
    }
    figures = {
        name: figure
        for name, figure in (
            ("regret_by_turns", _regret_figure(top, trajectory)),
            ("membership_selectivity", _membership_figure(membership)),
        )
        if figure is not None
    }
    directory = Path(out_dir) if out_dir is not None else None
    archive = _write_bundle(directory, tables, figures, audit) if directory is not None else None
    return BenchmarkReports(tables, figures, directory, archive)


def display_reports(report, max_rows=32):
    """Show result panels and preview long tables in a notebook."""
    from IPython.display import Markdown, display

    for name, table in report.tables.items():
        if not table.empty:
            display(Markdown(f"### {VIEW_NAMES[name]}"))
            shown = table.iloc[:max_rows]
            display(shown)
            if len(shown) < len(table):
                print(f"Showing {len(shown)} of {len(table)} rows. The export contains every row.")
    for name, figure in report.figures.items():
        display(Markdown(f"### {FIGURE_NAMES[name]}"))
        display(figure)
        plt.close(figure)
    if report.archive_path is not None:
        print(f"Download archive: {report.archive_path.resolve()}")


def download_results(report):
    """Start an explicit Colab download, or print the path outside Colab."""
    if report.archive_path is None:
        raise ValueError("build_reports requires out_dir to create the download archive")
    try:
        from google.colab import files
    except ImportError:
        print(report.archive_path.resolve())
    else:
        files.download(str(report.archive_path.resolve()))
