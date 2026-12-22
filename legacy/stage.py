"""Prepare a new local copy of the selected historical source tree."""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stage(track, dest):
    if dest.exists() or dest.is_relative_to(HERE):
        raise ValueError("Choose a new working directory outside legacy/")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(HERE / track, dest, ignore=ignore)
    if track == "iq":
        return
    common = HERE / "iq"
    shutil.copytree(common / "utility_compare", dest / "utility_compare", ignore=ignore)
    if track == "nyc":
        vendor = dest / "vendor" / "iod"
        shutil.copytree(common / "upstream", vendor / "upstream")
        shutil.copyfile(common / "LICENSE", vendor / "LICENSE")
        (vendor / "utility_compare").mkdir()
        for filename in ("__init__.py", "continuous_iod.py", "iod_adapter.py", "iod_lp.py"):
            shutil.copyfile(dest / "utility_compare" / filename, vendor / "utility_compare" / filename)
        for filename in ("isrl_adapter.py", "isrl_feature_adapter.py"):
            shutil.copyfile(common / filename, dest / "icde_source" / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("iq", "serial", "nyc"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.track, args.destination.expanduser().resolve())
    print("Prepared", args.track, "at", args.destination.resolve())
