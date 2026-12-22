"""Learn from one simulated NYC buyer, then independently check an exclusion proof."""
import argparse
import json
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Run with Python assertions enabled.")

experiments = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(experiments / "transfer"))
import collect as study
sys.path.insert(0, str(experiments / "cert23"))
import verify23 as verifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=1, choices=range(36),
                        help="Case 0–35. Even indices are linear, odd indices are nonlinear.")
    parser.add_argument("--selector", choices=study.design["arms"], default="reinforce")
    args = parser.parse_args()

    # Only the simulator and the final evaluator use the hidden scores.
    X, _, _, scores, _, visible, truth, seed = study.case(args.case)
    catalog = study.Housing(X, study.fixture["names"])
    model, run, _ = study.base.run_adaptive(args.selector, visible, catalog, study.user(scores))
    answers = run["transcript"]
    assert len(answers) == 14
    print(f"NYC 2023 | seed {seed} | {truth} simulated buyer | {args.selector}")
    print(" 1. " + visible["range_answer"])
    for step, (left, right, answer) in enumerate(answers, 2):
        result = {1: "first", -1: "second", 0: "tie"}[answer]
        print(f"{step:2}. Compare rows {left} and {right} | {result}")

    # This verifier sees features and answers. It specializes to the study's
    # [0.5, 1.5] power interval and 5% tolerance, with 128 rows and four columns.
    matrix = X.tolist()
    c, checker, ranges, _ = verifier.prepare(matrix)
    arm = "ceiling_low"
    record = verifier.solve(c, checker, answers, "example", arm)
    decoded = json.loads(study.dump(record))
    kept, witnessed, _, _ = verifier.audit(
        matrix, verifier.bounds(matrix), checker, ranges["pre"], answers, arm, decoded
    )
    assert witnessed <= kept
    # Score the three outputs only after the verified set has been constructed.
    np = study.np
    targets = set(np.flatnonzero(study.base.near(scores)).tolist())
    point = set(np.flatnonzero(study.base.near(model["scores"])).tolist())
    union = set(np.flatnonzero(model["empirical_selected"]).tolist())
    assert targets <= kept
    print(f"\nSimulated targets | {len(targets)} of {len(X)} homes")
    for title, ids in [("Point estimate", point), ("Empirical union", union), ("Verified outer set", kept)]:
        print(f"{title:20} | {len(ids):3} retained | {len(targets - ids)} missed targets")
    print(f"Verified set | {len(witnessed)} witnessed | {len(kept - witnessed)} unresolved")
    print("Every retained row has a witness." if kept == witnessed else "Exactness is still open.")
    source = study.load(experiments / "transfer/cases" / f"i{args.case:02d}.json")
    same = source["results"][args.selector]["transcript"] == answers
    print("Transcript matches the archive." if same else "Transcript differs from the archived run.")


if __name__ == "__main__":
    main()
