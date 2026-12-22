# A stronger baseline for one wrong weak choice

Use the following commands in this directory. The first rechecks the recorded redundancy proofs, replays the two reduced searches and compares the final IDs with both original plans. The second uses a new output path for fresh timings.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq-reduced
~~~

## The rule

For each answer keep all others, reverse its weak inequality and try to prove the resulting interview impossible. A contradiction implies that dropping this answer adds no compatible profiles beyond the observed family. Any other omission contains that entire family. Keep one representative if all are redundant. An inconclusive test keeps the branch. This rule is sufficient and applies to one potential error. Ties can prevent it from proving redundancy. The supplied v18 referee diagnostic motivated the paired experiment.

Both plans charge the fourteen probes before checking the remaining branches. Both share witnesses. Only omit_share transfers checked ceilings across branches. The proof ledger stores coefficients for the discarded cases, the surviving indices, checked events, LP timestamps, profiles and final IDs. An independent pass verifies the multipliers and replay. Identical ordered proof payloads share replay work per history. Time and memory remain measured observations.

## Reading the results

- [Summary](measured/trials_summary.csv) gives medians for the same search and prepared input. [Runs](measured/trials_runs.csv) records two orders, wall seconds, high-water memory and ID hashes. The extra probes are included in search time and all LPs. The reported row counts exclude probes, consistency tests, witnesses and refinement. [Cases](measured/trials_cases.csv) preserves buyer metrics per repetition. All paired answers cover the buyer and have identical IDs, so evaluated slack ties on every matched output.
- Four trials per arm for NYC and two per arm for London use fresh single-thread processes, rotating order and pinning a matched pair to one CPU. Distinct histories run concurrently. Inputs are cached. Setup, acquisition, scoring, export and independent replay are outside this timer. One linear and one nonlinear profile share the same NYC 73141 choices. London uses 5,000 rows and four features with seeded disjoint tradeoff pairs from [bench17.py](../../v17/groups/bench17.py).
- All 32 trials returned exact IDs. The five clean histories shed 28 of 70 omission branches. Separate and shared proofs on NYC returned 434 IDs in 12.355 and 3.756 seconds. Summed history medians in London were 39.869 and 16.435 seconds. Reversing the last NYC answer leaves only one correction and 280 row LPs for both plans.

This folder preserves the measured code and records from the follow-up to v18. The small launcher gives the measurement scripts the same directory layout inside and outside the notebook. The general four-feature command in [transfer](../transfer/README.md) begins with all rows and has its own timing scope.
