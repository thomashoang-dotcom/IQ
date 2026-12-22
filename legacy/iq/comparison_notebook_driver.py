"""Entrypoint for the two comparison reports used by the notebook."""

import argparse
import json
from pathlib import Path

from benchmark_reports import build_reports


def report(run):
    return build_reports(
        run["top_rows"], run["set_rows"], trajectory_rows=run["trajectory_rows"],
        diagnostic_rows=run["diagnostic_rows"], native_rows=run["native_rows"],
        audit=run["audit"], out_dir=run["root"] / "report",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("linear", "nonlinear"))
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    profile = settings["profile"]
    repo = settings.get("existing_author_repo")
    output = Path(settings["extension_root"]) / args.track
    if args.track == "linear":
        from linear_companion import run_linear_companion

        run = run_linear_companion(
            output, profile=profile, existing_author_repo=repo,
            tuple_counts=tuple(settings["tuple_counts"]), seed=settings["seed"],
            backend=settings["backend"], model_name=settings["model_path"],
            model_provenance=settings["model_provenance"],
            ensemble_workers=settings["ensemble_workers"],
        )
    else:
        from nonlinear_extension import run_nonlinear_extension

        run = run_nonlinear_extension(
            settings["legacy_results"], output, profile=profile, existing_author_repo=repo,
            epsilon=settings["epsilon"],
            expected_shapes=[(n, d) for n in settings["tuple_counts"] for d in settings["attribute_counts"]],
            seed=settings["seed"],
        )
    rep = report(run)
    marker = Path(settings["extension_root"]) / f"{args.track}_latest_report.json"
    payload = {
        "track": args.track, "profile": profile, "report_dir": str(rep.output_dir),
        "archive": str(rep.archive_path), "point_rows": len(run["top_rows"]),
        "membership_rows": len(run["set_rows"]),
        "validation_counts": run.get("validation_counts"),
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(marker)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
