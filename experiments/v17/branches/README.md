# One mistaken reply on NYC 2023

This study reprocesses a fixed sequence of 14 binary comparisons after reversing the last response. Each buyer gave one interval and 14 answers. The reversal changes the evidence and consumes no new questions. Only the evaluator reads scores. The two cohorts use 36 previously studied buyers and 24 additional buyers from the v16 stress test, all simulated, on the same 128 homes. Their observed answers give 31 and 22 distinct histories respectively. The [separate adaptive experiment](../adaptive/) studies the effect of changing later questions.

## Why compare omissions and reversals?

Assume weak binary preferences and at least one comparison. Omitting one reply leaves the remaining constraints unchanged. Every profile that survives either obeys the omitted inequality or its reverse, and at equality it satisfies both. Therefore the union over all single omissions equals the union over the unchanged history and all single reversals. This equivalence need not hold with two strict alternatives at equality. The experiment compares the work to obtain the same union, given an incorrect final answer. It does not assume the checker knows which answer was wrong.

## Executions

- **reverse** checks the observations and their 14 possible corrections. **omit** checks the 14 one-reply omissions.
- **reverse_share** and **omit_share** also transfer each verified ceiling to any other branch containing all signed comparisons used with a positive multiplier. The other arms still use each ceiling on all dominated rows of its own branch.
- All arms first test each branch for a contradiction. A 17-power linear program proposes nonnegative weights on the loser-minus-winner vectors summing to one. Rounded integer weights are accepted only after a strict continuous positivity test using outward bounds on each of the four coordinates. Multiplying by any admissible buyer weights gives a contradiction. Failure to produce such a proof leaves a branch open. Independent replay uses 112-bit interval subdivision.
- The row order is increasing mean benefit. Each still-live candidate in each branch gets a joint LP against skyline competitors and that branch's comparisons. Snapped powers provide verified candidate profiles. A witness in any branch settles a row for the union in all four arms. Remaining rows receive continuous profile searches, then up to 3,000 boxes per row and branch. Reuse never transfers a witness to a branch in which its validity is unknown. A union is exact only when the witnessed and retained ID sets agree.
- Each of the 53 distinct observed histories runs three trials, rotating the four arms by history and trial. Workers process different histories. The measured interval includes contradiction search, row search, checking the proposals, refinement, transfer and construction of the final IDs. It excludes the shared catalog and range preparation, acquisition, I/O, metric computation and offline replay. Wall times from the shared host are descriptive. Each [timing comparison](measured/paired_time.csv) pairs per-history medians. Repeated profiles and repeated timings are dependent.
- For each 0.5, 1 or 2 second prefix use only fully checked events recorded before the deadline, including the initial consistency pass as one event. No exclusion or witness from an unfinished operation counts. These prefixes estimate the set available from the event log. They do not measure the overhead of interrupting a real request. A history still in the consistency pass returns the prior range mask. Search otherwise stops when the union is settled or its bounded tests have been exhausted.

## Reproduction

Run from this directory on Linux with the repository dependencies and assertions enabled.

~~~sh
python -B run.py --verify
python -B run.py --run --out /tmp/iq17-branches --workers 3
python -B run.py --verify --out /tmp/iq17-branches
~~~

The fresh command resumes completed histories in a matching environment with the same worker count, source digests and CPU affinity. Interrupted histories start again. Each compressed ledger stores the consistency multipliers, branch and pivot IDs, exclusion and witness proofs, event times and final sets. Hypothetical branches are reconstructed from the observed comparisons. The inputs, bounds, competing rows and search routines are those used in the v16 refinement study. There is no dependency on external raw data.

## Reading the records

| File under measured | Unit and variables |
| --- | --- |
| summary.csv, paired_time.csv | Per-cohort timings and work over distinct observed histories. Both the sum and median use each history's median over the three trials. |
| times.csv | One execution for one history, trial and arm. Tests count joint row LPs only. Transferred counts additional branch and row exclusions through support sharing. |
| deadlines.csv, cases.csv | Average over the original sessions at each of three trials. Records count these repeated measurements, never distinct buyers. Case records include witnessed IDs, returned IDs, actual target count, coverage, precision and slack. |
| paired_alpha.csv | Each comparison is split by cohort, catalog, truth family, deadline and trial. Scores use joint full coverage, with a 1e-12 tie threshold. |
| conflicts.csv | Unique hypothetical branches in each formulation. Archived seconds are original measurements and cannot estimate a fresh speedup. |
| old_ledger.csv | Before and after removing certified contradictions from the old reversal ledgers. Use the v16-refined stage for independent replay of those historical row proofs. These records are read only after the fresh solves and never used to select search paths. |

The new timings compare only the four procedures above. A different solver, order, tolerance or stopping rule can affect cost. The finished results must agree with each other and the independently filtered historical union. Verification checks the numerical proofs and rederives all summary tables. It cannot certify the time taken by a historical process.
