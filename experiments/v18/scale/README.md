# The cost of one allowed error on larger catalogs

[Design](PLAN.md) · [History-level medians](measured/summary.csv) · [Catalog totals](measured/totals.csv) · [Proof transfer](measured/support.csv) · [Trial records](measured/times.csv)

## Reproduce

Use the repository's Linux CPU environment. In this directory, the first command replays the recorded proof ledgers and checks the derived tables without solving any LPs. The second command executes the study in a separate output directory, then checks it. The third checks that new directory again.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq18-scale
python -B run.py --verify --out /tmp/iq18-scale
~~~

The launch script uses up to three allowed logical CPUs, one numerical thread per process and independent histories on different workers. Each trial runs the plans sequentially on one CPU with a new Python process per plan. NYC uses four repetitions and London two. The order of the two protected plans reverses between successive repetitions. The pilot established feasibility and contributes no timings to these records. Repeating the second command on the same runtime with the same directory can reuse completed job files. Select a new path for independent measurement or after any change to code, dependencies or processor assignment.

## Cases

The main test is the shared 73141 history from the NYC 2024 catalog of 17,167 homes with four attributes. One simulated linear and one simulated nonlinear buyer answered identically. There is one search input and two evaluations. We also reverse the final answer on this same history without changing the preceding questions. The separate London projection uses 5,000 rentals, four attributes and four distinct held-out histories for six simulated buyers, with no reversal. Development histories are excluded. These histories come from [the matched group study](../../v17/groups/). The new search uses the [one-error implementation](../../v17/branches/search17.py), with catalog-size checks restored to the actual number of rows.

The input to the search is a fixed catalog with higher values preferred, the range [0.5, 1.5], a neutral opening and fourteen signed weak comparisons. Correcting a reply does not charge a new question. Evaluation uses the hidden weights and exponents only after search. Raw trials carry source digests and host metadata. The input times in the older group study have different scopes and search orders.

## Plans

- **single** tests exactly the observed answers using the same search engine on one branch. Because the plans take a fixed transcript, there is no interviewing time in this comparison. If contradiction is proved for the observed answers, the service returns the cached range mask with all its rows unresolved. The raw proof engine records the contradictory branch as empty. The evaluated ordinary answer is always the range fallback in that case.
- **omit** checks all fourteen one-answer omissions and forms their union. A verified buyer in any branch settles a row for the union. An exclusion applies to all dominated rows in its own branch only.
- **omit_share** changes only how exclusion proofs transfer. For an exclusion proved with positive answer coefficients on a set of indices S, the ceiling also applies wherever those signed answers remain. For example, with two indices in S a proof applies to twelve of the fourteen omissions including its own. The [support table](measured/support.csv) reports how many previously live row and branch pairs were removed outside the originating branch. This count differs from the number of LPs avoided.

Each plan performs the same contradiction check per branch. Candidates are visited in increasing order of mean benefit. Each surviving row and branch gets a joint LP over all skyline rivals and the remaining answers, with 17 sampled powers per attribute. Verified ceilings can prune other rows. Proposals for witnesses use half-unit powers and, in refinement, continuous proposals rounded to multiples of 1/65536. The same limit of 3,000 boxes per unresolved row and branch applies to both protected plans. The verifier admits only checked proofs. It cannot remove a row on failure to find a buyer. Both plans start with the same verified range mask, without the initial bank of profiles used for the separate tree study.

## Interpreting the files

- [times.csv](measured/times.csv) has one record per trial and checkpoint. For each time limit count only checked events completed by that time. A run that finishes earlier returns its final set. Prefixes describe recorded progress. They exclude interruption and resumption overhead. `row_lp` counts joint candidate LPs. `all_lp` also counts contradiction, witness and subbox LPs, including failed proposals. Nonlinear optimizer iterations do not count as LPs. The wall clock includes these iterations, admission of proofs, masks, transfer, and event instrumentation. It excludes common catalog construction, range preparation, acquisition, writing, scoring and independent ledger replay.
- RSS is the Linux process high-water mark in KiB, including Python, numerical libraries, resident prepared data and the growing trace. Prefixes use samples at LP completions and search events up to the limit. The final value is recorded when search returns its IDs and before serializing results. It does not estimate additional memory relative to a resident service.
- [summary.csv](measured/summary.csv) takes medians separately for each field by history. Fractional counts can result. [totals.csv](measured/totals.csv) sums history medians, with raw trial counts for completion, resolution and fallback, and the maximum peak RSS across trials. `finished` means the search ended. `resolved_trials` requires matching witnessed and retained IDs without fallback.
- [cases.csv](measured/cases.csv) gives coverage, missed targets, retained target IDs, list size and quality by simulated buyer at each prefix. It also includes the range-only and return-all masks as static reference sets on these buyers. Both controls require no comparison evidence. The range-only control uses one charged turn. Returning all homes uses zero. Each search plan uses fifteen. [paired_alpha.csv](measured/paired_alpha.csv) compares additive slack only for jointly covered pairs with eligible and joint counts, separately by catalog, truth, intervention, repetition and deadline. A blank value indicates a missed target. Tie tolerance is 1e-12. Do not treat repetitions or paired truths as additional independent histories.
- [snapshots.gz](measured/snapshots.gz) maps each trial filename to its checkpoints and the hashes of the outer and witnessed ID lists. Resolve hashes via the embedded sets dictionary. Trial files are gzipped JSON, with event timestamps, candidate and branch indices, proofs, LP calls, RSS samples and final IDs. IDs are zero-based catalog indices. On repeated proofs, verification caches only an identical sequence of proof payloads, arms, branch inputs and transfer counts. Timestamps and corresponding prefix sets are checked per repetition. Clean singleton results are compared with the group study's resolved IDs. The replay independently checks sign inequalities, branch validity, transferred removals, witness status and agreement on final IDs. It cannot independently certify hardware elapsed times.

## Recorded results

The release contains 48 measured executions with four checkpoints each, including completion. Both omission plans gave the same exact IDs at completion in every comparison. The ordinary search on the reversed NYC transcript detected a contradiction. It therefore used the range fallback.

| Clean NYC 73141, median of four trials | 1 s unresolved | 5 s unresolved | 30 s unresolved | Row LPs to finish | All LPs to finish | Final rows | Seconds to finish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 1,606 | 0 | 0 | 280 | 532 | 202 | 3.392 |
| Omit | 4,092.5 | 2,173 | 0 | 2,646 | 2,771 | 434 | 19.595 |
| Omit with transfer | 1,995 | 0 | 0 | 449 | 574 | 434 | 4.314 |

In the transfer plan, 66 ceilings used one answer, 238 used two, 109 used three and 15 used four. The search cleared 59,395 row and branch pairs by transfer. After reversing the last answer, contradiction proofs removed the other thirteen branches. Both protected plans then used 280 row LPs, 545 in total, and returned 202 homes. Median times were 3.473 seconds without transfer and 3.888 seconds with transfer. Both true buyers retained all ten of their targets throughout.

Across the four London histories, the sums of two-run medians were 72.549 and 17.378 seconds without and with transfer. The row LP sums were 11,971 and 2,775. The protected answer contained 1,608 row occurrences across the four distinct histories. The ordinary singleton retained 811 and took 8.484 seconds. Every plan retained the 63 target occurrences across the six evaluated buyers. All six buyers share one projected listing catalog.

Run `python -B test_scale.py` to check the recorded counts, prefix nesting, ID digests and coverage using the standard library. These tests check the supplied records. Use the full replay command above to validate the mathematical evidence.
