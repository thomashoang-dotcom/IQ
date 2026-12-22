# Consistency and threshold checks

Run `python -B run.py --verify` here to replay the saved integer certificates, recompute the score audit and test the public interface. Use `python -B run.py --run --out /tmp/iq-guard` with a fresh path to propose new multipliers. Optimizer proposals may vary. Only a checked contradiction can discard a hypothetical branch.

The public filter in `../../v16/core/certified.py` now uses `consistency.py`. The regression suite includes the four-home counterexample and the distinction between an ordinary failed interview and an impossible correction. It exercises graph contradictions, uncertain feasibility and failed optimization. In an ordinary interview the trusted range survives an inconclusive or contradictory answer check. In the one-error calculation an inconclusive branch still contributes an outer set.

The replay uses the fixed last-reply intervention and earlier refinement records under `../../v16/refined`. In the diagnostic suggested by the v16 referee, zero rival mass allows a contradiction using answer inequalities alone. Inspect `measured/contradictions.json` for the ordered histories and integer vectors, `unions.csv` for final IDs and `summary.csv` for matched case statistics. Distinct branches can share IDs. A complete union needs a witness for every surviving home in at least one branch. Timed reexecution is a separate study in `../branches`.

The threshold audit in `threshold.csv` compares the numerical evaluation rule with integer arithmetic on the represented scores. It does not bound upstream score computation or change the conservative acceptance tests used for certificates.
