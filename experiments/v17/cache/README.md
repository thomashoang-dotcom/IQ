# Changed report requests in London

See [the design](PLAN.md). Run `python -B run.py --verify` to validate the saved records or `python -B run.py --run --out /tmp/iq-cache` for a new trial set. Keep outputs outside the release.

The three treatments report every listing, apply the range mask, or extend the mask with 12 attempts. Each treatment carries its own result to the narrower request. Only certified exclusions remain valid under narrowing. Recompute features and the report index. Compare distances on common identifiers and check coverage.

Under `measured/`, each compressed trial contains per-request data. See `trials.csv` for individual operations, `sequences.csv` for matched pairs of visits and `summary.csv` for sums across three catalogs in milliseconds. The median of a paired sum can differ from the sum of the two medians. The two-visit totals include mask construction. The last column also adds the common fitting costs. The changed visit alone measures reuse with a prepared mask.
