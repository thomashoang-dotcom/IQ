# Reproducing IQ v20

[Changes since v19](CHANGES.md) · [Data sources and rights](../NOTICE.md)

The [notebook](../notebooks/IQ_v20_Reproduction.ipynb) contains the experiment code, prepared inputs, measured records and proofs. Use **report** to read the tables, **verify** to replay the evidence or **new** to run the six v20 studies. The notebook and the [experiment directory](../experiments/) use the same scientific files. A new measurement can produce different timings and deadline results.

## Run from the repository root

Use Linux with Python 3.12, at least two logical CPUs and assertions enabled. The recorded timings use multiple CPU cores. Run independent measurements on a quiet host where possible. A GPU, external model account and raw provider archives are unnecessary for the main checks. The first two checks use the Python standard library. The [v20 tests](../tests/test_v20.py) cover all six new studies.

```bash
python -B tools/check_artifact.py
python -B -m unittest discover -s tests -v
python -m pip install -r requirements.txt
python -B experiments/run.py verify --output ../iq20-review
```

The [runner](../experiments/run.py) writes a runtime identity, stage logs and stage receipts. A successful verification prints `All requested stages passed.` and lists 42 stages in `../iq20-review/complete.json`. The [validation notes](../validation/README.md) distinguish the recorded measurements and offline checks.

| Notebook mode | Command from the repository root | Work performed |
| --- | --- | --- |
| report | `python -B tools/run_notebook.py notebooks/IQ_v20_Reproduction.ipynb --mode report --work ../iq20-tables --label tables` | Display stored results and export the notebook report |
| smoke | `python -B experiments/run.py smoke --output ../iq20-smoke` | Shorter preflight and evidence checks, 12 stages |
| verify | `python -B experiments/run.py verify --output ../iq20-review` | Replay all 42 stages, including prior studies |
| new | `python -B experiments/run.py new --output ../iq20-measure` | Run the six studies described below, including fresh proof searches and measured report generation |
| v19 | `python -B experiments/run.py v19 --output ../iq19-measure` | Recreate the six v19 studies |
| v18 | `python -B experiments/run.py v18 --output ../iq18-measure` | Rerun the original scale, close, interface, interval and reports studies |
| prior | `python -B experiments/run.py prior --output ../iq17-measure` | Rerun the v17 guard, cache, branches, adaptive and groups studies |
| v16 | `python -B experiments/run.py v16 --output ../iq16-measure` | Rerun the six v16 CPU studies |
| fresh | `python -B experiments/run.py fresh --output ../iq15-measure` | Regenerate v15 transfer interviews and CPU comparisons |
| legacy | `python -B experiments/run.py legacy --output ../iq14-measure` | Rerun earlier CPU searches and selector experiments |

Keep run directories separate from source and reference records. The runner can reuse a completed stage when its identity, files and log match. Individual studies vary in how they handle interruption. Use a new location for independent repetitions or a changed environment. The [historical methods](../legacy/README.md) explain external dependencies for Qwen, GPU training, source reconstruction and earlier comparisons. The main CPU workflow uses frozen policies and prepared catalogs.

## Interpret the outputs

A buyer supplies a power range and at most 14 pairwise responses. Clarifications and abstentions use a turn. Volunteered information is recorded separately. The experiments use simulated buyers. The search receives questions and answers, while the evaluator uses the simulated scores.

- A **point** output uses one fitted profile. The **empirical** union also includes alternative fits. Either output can miss qualifying rows.
- An **outer set** retains every row that a checked exclusion has yet to rule out. A **witness** is a compatible profile for which a row qualifies. Different rows may have different witnesses.
- A row is **unresolved** if it remains in the outer set without a witness. Equality of witnessed and retained IDs proves exactness for the stated model. In a union, the witness may come from another branch.
- **Full coverage** means that one simulated buyer's entire target set appears in the output. A wrong reply can make the buyer incompatible with a transcript whose answer was computed exactly.
- **Evaluated additive α** is the largest positive shortfall among returned extra rows. A fully covered output with no extra rows scores zero. A missing target leaves α undefined. Compare only jointly covered cases within the same dataset, truth family, output and budget. Check the eligible and joint counts. Differences within `1e-12` count as ties.


## Run one query before the full studies

The [four-attribute solver](../experiments/v20/solver/README.md) lets you compare two plans for a single interview on your own numeric input. Run the following from the repository root with a new path for the proof file.

```bash
solver=experiments/v20/solver/solve.py
input=experiments/v20/solver/example.json
trial=$(mktemp -d)
python -B "$solver" "$input" --write-proof "$trial/proof.gz"
python -B "$solver" "$input" --replay "$trial/proof.gz"
python -B "$solver" "$input" --separate
```

The [six-row input](../experiments/v20/solver/example.json) uses one interval and three comparisons. Both plans return exactly IDs 0 through 4 and no unresolved IDs. A replay reads the saved ledger. Only the first and last commands run search.

For this solver supply a nonempty matrix of four normalized numerical benefits, powers in [0.5, 1.5], tolerance 0.05 and an explicit trust flag. Each ordered pair contains zero-based winner and loser IDs for a weak comparison. Supply at most fourteen pairs without repeating an unordered pair. Untrusted inputs or fewer than two comparisons yield conservative output. Inspect the status. Only `exact` certifies the entire set of possible rows under the one-error model.

For a bounded call, use [iq20.py](../experiments/v20/stable/iq20.py) and the [five-row example](../experiments/v20/stable/README.md). This interface supports other dimensions and orders rows and columns internally. Its protected wrapper solves each omission separately. The full solver's timing advantage applies only to the full search.

## Trace the six v20 studies

| Study | Question and result |
| --- | --- |
| [Arithmetic and ties](../experiments/v20/solver/README.md) | Do valid inputs fail near zero? We checked 3,243 endpoint enclosures across three powers. On two weak cycles, one rational witness certified all six rows. The previous solver left all six unresolved after 2,748 LPs per plan. |
| [Stable filtering](../experiments/v20/stable/README.md) | Does moving rows or columns change the answer? All 14,400 crossed layouts mapped to the same solver input and logical IDs. These checks reuse a proof. All 324 earlier ordinary NYC lists were unchanged. |
| [Corrections](../experiments/v20/branches/README.md) | Where does sharing save work? Across five histories the plans tied at 409 candidate LPs with one viable position each. Allowing all surviving positions required 2,166 separate or 831 shared LPs. |
| [Mistake size](../experiments/v20/close/README.md) | Is it safe to assume a mistake is close? That condition shrank 73 of 89 first-reversal lists. It missed 33 of 276 targets on separated reversals. The default protects against an arbitrary weak mistake. |
| [Reports from the same interview](../experiments/v20/bridge/README.md) | How long does it take to fit, select and encode reports? Sharing reduced the sum of per-history medians from 9.764 to 5.441 s in Dallas and 8.411 to 3.707 s in Denver. Both protected plans delivered identical bytes per history. The faster screen emitted 1,789 and 1,104 additional reports respectively. |
| [Return visits](../experiments/v20/cache/README.md) | Can an additional catalog mask help? On six-feature returns it reduced time in all three cities. Building it would pay back after an estimated 30 London, 39 Dallas or 20 Denver batches under fixed costs. Each batch contains three requests. |

To check just one study, set `study` to `solver`, `stable`, `branches`, `close`, `bridge` or `cache`. Choose a fresh destination per run. The final loop adds 17 targeted tests. These require the numerical packages.

~~~bash
study=solver
python -B experiments/v20/$study/run.py --verify
python -B experiments/v20/$study/run.py --run --out ../my-$study
python -B experiments/v20/$study/run.py --verify --out ../my-$study
for dir in solver stable bridge
do
    python -B -m unittest discover -s experiments/v20/$dir
done
~~~

For the report experiment, group [raw calls](../experiments/v20/bridge/measured/trials.csv) by city, history and plan. Take the median of `full_ms` over five repetitions, then sum these medians by city and plan. Separate stage medians need not add up to the full median. Timed calls include fitting, selection and serialization. The [paired quality table](../experiments/v20/bridge/measured/paired_alpha.csv) groups eligible and jointly covered buyers by city and truth family. Costs per extra report are hypothetical thresholds. No person read or timed the reports.

See the [second local run](../validation/new/job/) for a fresh set of timings. Compare counts, logical IDs and proof checks across runs. Measurements, estimated payback and runtime-sensitive tests can vary. The chapters below document historical experiments with their original code and section numbers.

### Reconstruct Table 7

Join the [history records](../experiments/v20/bridge/measured/histories.csv) to the [individual buyers](../experiments/v20/bridge/measured/buyers.csv) by city and history. The table uses one row per distinct answer history. Count each buyer separately for quality comparisons.

| Interview | History ID | Buyer seed | Truth |
| --- | --- | --- | --- |
| Dallas 1 | b83cd7b2ae | 49301 | Linear and nonlinear |
| Dallas 2 | 7d5387901a | 49302 | Linear |
| Dallas 3 | 22ee98037c | 49302 | Nonlinear |
| Denver 1 | 4a22f83efb | 49301 | Linear and nonlinear |
| Denver 2 | 1bd008ede5 | 49302 | Linear and nonlinear |

Read the ordinary count from rows in the single plan, then the protected count and viable branches from omit_share. Subtract row_lp for omit_share from row_lp for omit to get the last column. The [second run](../validation/new/job/v20-bridge/histories.csv) gives the same counts. Compare [original thresholds](../experiments/v20/bridge/measured/thresholds.csv) with [rerun thresholds](../validation/new/job/v20-bridge/thresholds.csv) for the downstream cost discussion.

## Trace the six v19 studies

Each line below replays one set of evidence. Replace `--verify` with `--run --out /path/to/fresh-directory` to generate new results. Choose a different unused path per study. Recheck fresh output with `--verify --out /path/to/fresh-directory` on that same entry point. Keep assertions enabled. The proof checkers independently test the stated mathematical inequalities. Elapsed times are observations on the recorded machine.

```bash
python -B experiments/v19/pruned/run.py --verify
python -B experiments/v19/transfer/study.py --verify
python -B experiments/v19/robust/run.py --verify
python -B experiments/v19/sharp/run.py --verify
python -B experiments/v19/interface/run.py --verify
python -B experiments/v19/delivery/run.py --verify
```

### Proof transfer after screening for redundant corrections

[Method](../experiments/v19/pruned/README.md) · [Medians](../experiments/v19/pruned/measured/trials_summary.csv) · [Individual executions](../experiments/v19/pruned/measured/trials_runs.csv) · [Buyer outcomes](../experiments/v19/pruned/measured/trials_cases.csv) · [Ledgers](../experiments/v19/pruned/measured/trials/)

Use `condition=clean` for the five truthful histories. Each plan starts with the same prepared range mask. It tests whether the opposite of each answer conflicts with the thirteen retained choices. Sum `after_probes` for these five histories once to obtain 42 surviving branches from 70 candidates. Check `separate_total` and `transfer_total` to include the fourteen additional probes. Both protected plans share witnesses.

For NYC use the two time columns directly. For London sum four per-history medians in each time column, then divide those totals for the speed ratio. The [London pair generator](../experiments/v17/groups/bench17.py) permutes 5,000 row IDs and draws disjoint pairs while retaining only pairs with opposing feature differences. Four columns represent nightly affordability, bedrooms, capacity and rating. Each seed uses the same pairs under linear and nonlinear truth. The six buyers yield four signed histories. The final NYC reversal is a separate condition in which only one branch survives.

### Additional rental catalogs

[Design](../experiments/v19/transfer/PLAN.md) · [City totals](../experiments/v19/transfer/measured/summary.csv) · [Timing](../experiments/v19/transfer/measured/times.csv) · [Buyer outcomes](../experiments/v19/transfer/measured/buyers.csv) · [Paired α](../experiments/v19/transfer/measured/paired_alpha.csv)

Dallas and Denver each use 1,000 rows with four features and two paired weight draws. In each city compare `omit` and `omit_share` by `row_lp` and `search_s`. The two runs per plan and history alternate execution order. All rows are initially eligible. The solver constructs the catalog and skyline before timing the search. Use `combined_s` for the sum including that preparation. The `exact` field in the city table counts trials. The row counts sum per-history medians, so repeated trials do not add to the reported number of listings.

### Alternate buyers giving identical answers

[Study](../experiments/v19/robust/README.md) · [Summary](../experiments/v19/robust/measured/summary.csv) · [Alternate profiles](../experiments/v19/robust/measured/alternates.json) · [Regenerated interviews](../experiments/v19/robust/measured/replays.json) · [Per-case metrics](../experiments/v19/robust/measured/adaptive_cases.csv)

Use `study=adaptive` and `selector=all` for the 49 examples from 89 triggered sessions on NYC 2023. The target columns count only selected alternatives. The 420 original target occurrences belong to the v18 first-close experiment below. The v19 check revalidates the alternate profiles and recorded question sequences. Fresh execution also repeats the search for alternatives and regenerates every selected adaptive interview. An unsuccessful search remains inconclusive.

The NYC 2024 [fixed pairs](../experiments/v19/robust/measured/fixed_pairs.csv) reverse only the second answer, preserving all later questions. Inspect the three [buyer outcomes](../experiments/v19/robust/measured/fixed_cases.csv) and separate [LP counts](../experiments/v19/robust/measured/fixed_work.csv). This single run per plan omits redundancy probes. It does not support a timing claim.

### Zero recall with one wrong reply

[Full interview](../experiments/v19/sharp/README.md) · [Exact controls](../experiments/v19/sharp/measured/summary.csv) · [One-pair controls](../experiments/v19/robust/measured/rational.csv)

Compare `ordinary_recall` to `protected_recall` on all sixteen full interviews. The code checks rational coordinates, fourteen disjoint pairs and enclosing bounds on a second buyer's scores. Precision for the second buyer is in `alternate_protected_precision`. The construction prescribes the questions and does not assert that a selector will generate them.

### Public filter and feature ordering

[Guide](../experiments/v19/interface/README.md) · [All column orders](../experiments/v19/interface/measured/columns.csv) · [Counts](../experiments/v19/interface/measured/permutations.csv) · [Sessions](../experiments/v19/interface/measured/cases.csv) · [Subgroups](../experiments/v19/interface/measured/summary.csv) · [Protected calls](../experiments/v19/interface/measured/protected.csv) · [Paired α](../experiments/v19/interface/measured/paired_alpha.csv)

The 120 permutations refer to a single five-column example with fixed row order. For NYC select `selector=all` and `truth=both` separately by method and condition. Sum `changed_ids` for the three v19 rows to count sessions with a changed list. Both methods include range construction in the timer. The protected regression covers the seven ordinary v19 failures only. The [bounded tests](../experiments/v19/interface/test_interface19.py) exercise the replay contract.

### Actual report generation over two visits

[Design and example](../experiments/v19/delivery/README.md) · [Summary](../experiments/v19/delivery/measured/summary.csv) · [Sequences](../experiments/v19/delivery/measured/sequences.csv) · [Visits](../experiments/v19/delivery/measured/trials.csv) · [Paired α](../experiments/v19/delivery/measured/paired_alpha.csv)

Within each city compare `all`, `screen` and `verify+screen` on three inputs with all six plan orders. The six-feature experiment times index construction, eight-neighbor queries and UTF-8 JSON encoding together with any filtering or mask checks. The full catalog supplies neighbors on both visits. The admission mask changes only the recipients. The second request narrows the range and refits the utility with the same fourteen choices.

The city table sums per-input medians in milliseconds. Use `narrow` for the return alone, `combined` for both visits and `both_with_fit` to include the common refits. The medians are calculated separately. Use `both_reports` and `both_bytes` to quantify the work saved. The checker compares actual output bytes on shared IDs. The cost excludes acquisition, storage, transmission and independent validation. Keep these results separate from the earlier distance-only workload.

## Trace the five v18 studies

For a single check run a command below from the repository root. These commands replay stored evidence. To remeasure a study, replace `--verify` with `--run --out /absolute/path/to/new-run`. To check the new records use `--verify --out /absolute/path/to/new-run` with the same entry point. The interval driver includes the follow-up checks. Consult each study guide for the recorded execution conditions. Replay checks mathematical claims and derived tables. It cannot independently validate elapsed wall time.

```bash
python -B experiments/v18/scale/run.py --verify
python -B experiments/v18/close/run.py --verify
python -B experiments/v18/interface/run.py --verify
python -B experiments/v18/interval/study.py --verify
python -B experiments/v18/reports/run.py --verify
```

### One-error search on the larger catalogs

[Study guide](../experiments/v18/scale/README.md) · [Trial checkpoints](../experiments/v18/scale/measured/times.csv) · [Support counts](../experiments/v18/scale/measured/support.csv) · [ID snapshots](../experiments/v18/scale/measured/snapshots.gz) · [Paired α](../experiments/v18/scale/measured/paired_alpha.csv)

In [totals](../experiments/v18/scale/measured/totals.csv), compare `single`, `omit` and `omit_share` within a catalog, condition and limit. The two omission plans both share witnesses. Only the latter transfers exclusions across branches. The NYC history has two evaluations and four repetitions. London has four histories, six evaluations and two repetitions. Totals sum medians over distinct histories. Check [coverage by buyer](../experiments/v18/scale/measured/cases.csv) separately.

The timer starts with the range mask cached. Prefixes at 1, 5 and 30 seconds use completed checked events. The final records separate finished searches, resolved trials and range fallbacks. `all_lp` includes contradiction, witness and refinement programs. `max_kib` includes the interpreter, libraries, prepared data and trace. The group benchmark below uses a different initial witness search.

### Adaptive reversal or abstention on the first close pair

[Study guide](../experiments/v18/close/README.md) · [Questions](../experiments/v18/close/measured/questions.csv) · [Session records](../experiments/v18/close/measured/cases.csv) · [Proofs](../experiments/v18/close/measured/proofs/) · [Paired α](../experiments/v18/close/measured/paired_alpha.csv)

In [summary](../experiments/v18/close/measured/summary.csv) use `protocol=first`, `segment=trigger` and `status=all` for the 89 activated sessions and their clean controls. Read `segment=unreached` separately. For the v17 third-reply analysis use `protocol=third`. Compare `status=regular` and `fallback` within each selector and condition. These strata use the observed decision for both outputs. The aggregate overlaps the strata.

`median_s` measures verification in the first pass. `mean_rows` includes [additional proof work](../experiments/v18/close/measured/followup.csv). Fitted and empirical outputs have [separate records](../experiments/v18/close/measured/empirical.csv). The [LP comparison](../experiments/v18/close/measured/fixed_lps.csv) concerns the earlier fixed final-reply experiment. The [exact fraction sweep](../experiments/v18/close/measured/edge.csv) checks the small-gap construction before any binary64 rounding.

### Public filter and one-error helper

[API and examples](../experiments/v18/interface/README.md) · [Session records](../experiments/v18/interface/measured/cases.csv) · [Trial times](../experiments/v18/interface/measured/trials.csv) · [Proofs](../experiments/v18/interface/measured/proofs/) · [Paired α](../experiments/v18/interface/measured/paired_alpha.csv)

Read [summary](../experiments/v18/interface/measured/summary.csv) by selector, truth, condition and method. The two bounded ordinary filters include range construction and check up to twelve selected rows. The full observed reference uses the archived v17 search with its range mask cached and includes follow-up work. Compare list sizes and coverage across these methods. Compare times only within the two bounded methods. The [bounded protection regressions](../experiments/v18/interface/measured/one_error_regressions.json.gz) cover seven selected failures. This helper accepts weak choices and preserves the turn charge for abstentions.

### Misspecified and widened ranges

[Study guide](../experiments/v18/interval/README.md) · [Target IDs](../experiments/v18/interval/measured/cases.csv) · [Effort](../experiments/v18/interval/measured/effort.csv) · [Further proofs](../experiments/v18/interval/measured/extension.gz) · [Widening](../experiments/v18/interval/measured/widen.csv)

The [sweep](../experiments/v18/interval/measured/summary.csv) fixes the square-root buyer and fourteen truthful replies. Read `ordinary_lb` and `protected_lb` as lower bounds on targets proved impossible under each declared range. The per-profile file preserves two initially unknown consistency decisions. The follow-up proved contradictions in both. Treat those as inconsistent interviews. In the widening check compare `endpoint_bound` and `with_subdivision` against `narrow_verified` on the 256 sampled rows. Reuse requires a valid proof on the wider domain.

### Reports for a returning buyer

[Study guide](../experiments/v18/reports/README.md) · [Trial records](../experiments/v18/reports/measured/trials.csv) · [Paired visits](../experiments/v18/reports/measured/sequences.csv) · [Paired α](../experiments/v18/reports/measured/paired_alpha.csv)

Read [totals](../experiments/v18/reports/measured/summary.csv) within London, Dallas or Denver. The six-feature inputs and linear buyers differ from the four-feature projection in the branch study. Each plan processes two requests with the same answers and a narrower second range. Costs include transforming and indexing all listings for each request. The screen proposes sixteen real rivals and proves removals with outward rounding. The earlier mask limits report recipients. All homes remain potential neighbors.

For each city sum three per-input medians across six rotations in milliseconds. `narrow` measures just the second request. `combined` includes both visits, and `both_with_fit` also charges fitting. The [payback calculation](../experiments/v18/reports/measured/payback.csv) extrapolates beyond one observed return. An unchanged request could reuse its reports.

## Earlier studies retained from v17

### Consistency and cutoffs

The [v17 public filter](../experiments/v16/core/certified.py) calls the [consistency checker](../experiments/v17/guard/consistency.py). The [regression program](../experiments/v17/guard/run.py) checks strict cycles against all 729 edge assignments on three vertices, acyclic contradictions under the utility model, abstention, a failed proposal and untrusted input. With trusted features and interval, a conflicting ordinary interview returns the range survivors. A proved impossible correction contributes an empty branch. An undecided status leaves candidates in place. Untrusted inputs retain all rows.

The [cutoff audit](../experiments/v17/guard/measured/threshold.csv) compares exact integer cross-products for represented scores with floating evaluation and the evaluator's tolerance. Sum `rows` and `changed`. This tests 413,785 row occurrences in 150 records. The [contradiction certificates](../experiments/v17/guard/measured/contradictions.json) identify signed histories and integer multipliers. Compare the [reclassified unions](../experiments/v17/guard/measured/unions.csv) with the [original branch ledgers](../experiments/v16/refined/measured/proofs/) by history digest.

### Group pruning

[Study design](../experiments/v17/groups/PLAN.md) · [Additional buyers](../experiments/v17/groups/EXTENSION.md) · [Proof replay](../experiments/v17/groups/run.py)

All four methods try the same compatible profiles before pruning. The [frozen traversal](../experiments/v17/groups/measured/frozen_probes.csv) counts avoidable attempts on older records. The new timed searches charge for profile generation and checking. The [tuning table](../experiments/v17/groups/measured/tuning.csv) selects a leaf size from 8, 32 and 128 for each tree on a separate history. New NYC histories reuse the NYC choice.

Read `cached_s` in [totals](../experiments/v17/groups/measured/totals.csv). Sum the four-trial median for each distinct history. For a setup estimate use `prepared_s` instead. The [summary](../experiments/v17/groups/measured/summary.csv) separates real rows and synthetic corners. The [quality records](../experiments/v17/groups/measured/quality.csv) count individual buyers. The original and new NYC cohorts contain 6 and 12 sessions on 5 and 11 distinct histories. The London cohort contains 6 sessions on 4 histories, using a four-feature projection of one 5,000-row matrix. Inspect [leave-one-history-out results](../experiments/v17/groups/measured/sensitivity.csv) to see whether the timing winner changes.

### Reuse after narrowing the range

[Design](../experiments/v17/cache/PLAN.md) · [Trial records](../experiments/v17/cache/measured/trials.csv) · [Paired sequences](../experiments/v17/cache/measured/sequences.csv) · [Summary](../experiments/v17/cache/measured/summary.csv)

Three London inputs use six features and a linear buyer. Each sequence changes the range from [0.5, 1.5] to [1, 1.5] while keeping the same 14 answers. Only prior exclusions transfer. The service refits preferences, transforms all 5,000 listings, rebuilds the distance index and reports eight neighbors for each retained listing. The narrower request includes cache lookup and validation. Each summary column sums per-input medians over six rotated trials, in milliseconds. For `combined`, add both request costs within a trial before taking medians. The `both_with_fit` column also pays for both fits. See [v16 buyer-specific reporting](../experiments/v16/downstream/) for fresh masks, scans, new buyers and cache hits under a different schedule.

### Fixed questions with one possible error

[Execution and proof rules](../experiments/v17/branches/README.md) · [Timings](../experiments/v17/branches/measured/times.csv) · [Deadline results](../experiments/v17/branches/measured/deadlines.csv) · [Paired α](../experiments/v17/branches/measured/paired_alpha.csv)

The 36 original and 24 additional sessions yield 31 and 22 distinct observed histories after the final reply is reversed. The four methods compare single reversals or omissions with and without sharing exclusions. The recorded experiment used three workers on distinct histories. The central runner uses two for portability. To match worker count, use the three-worker command in the study guide. All four use a common contradiction check, skyline competitors, row order, witness search and refinement cap. Transfer requires that the receiving branch contain every signed answer used with a positive multiplier in the exclusion.

For the seconds columns, take the [median of per-history medians](../experiments/v17/branches/measured/summary.csv) across three rotated trials. For unresolved counts select `limit=1.0` and `mean_open` in the deadline table. Prefixes include only completed checked events. Quality averages over sessions and repetitions, including duplicate histories. The [conflict table](../experiments/v17/branches/measured/conflicts.csv) counts distinct hypothetical branches. The previous branch seconds are historical measurements and have no role in the new timers.

### Adaptive questions after an intervention

[Study guide](../experiments/v17/adaptive/README.md) · [Question log](../experiments/v17/adaptive/measured/questions.csv) · [First pass](../experiments/v17/adaptive/measured/summary.csv) · [Extra checks](../experiments/v17/adaptive/measured/secondary_checks.csv) · [Final results](../experiments/v17/adaptive/measured/secondary_summary.csv)

Select the reversal rows with condition **flip**, truth **both** and outputs **observed** and **protected**. Use the primary summaries for coverage, misses, timed exactness and median verification time. Use the secondary summaries for final protected list size.

Each selector processes the same 36 NYC 2023 buyers under clean feedback, a reversal on question three and an abstention on question three. Later pairs are generated from the changed interview. In [gaps](../experiments/v17/adaptive/measured/gaps.csv), select `condition=clean` and `truth=both` for the clean close-pair counts. For the earlier bounded comparison, use the [v16 selector summaries](../experiments/v16/selector/measured/summary.csv) at phase `adaptive`, cap 80 and output `verified`, with [paired α by truth](../experiments/v16/selector/measured/paired_alpha.csv).

For error or abstention, compare `observed` against `protected`. The first-pass timer and [follow-up records](../experiments/v17/adaptive/measured/secondary_cases.csv) separate additional proof costs. Review [primary α](../experiments/v17/adaptive/measured/paired_alpha.csv) and [follow-up α](../experiments/v17/adaptive/measured/secondary_alpha.csv) within each truth family.

## Find the arguments and earlier evidence

| Topic | Material |
| --- | --- |
| Model | The v21 manuscript defines the query in Section 2. The [four-attribute solver](../experiments/v20/solver/) documents the supported inputs and outputs. |
| Certificates | [Controlled grids](../experiments/v14/boxes/results/grid.csv) and [proof replay](../experiments/v20/solver/README.md) |
| Groups and errors | [Split constructions](../experiments/v17/groups/measured/construction.csv) and the [v16 tree comparison](../experiments/v16/tree/) |
| Protocol | [Interview engine](../experiments/v14/acquisition/engine/) and [bounded filter](../experiments/v20/stable/) |
| NYC development | [NYC development proof](../experiments/v14/nyc/proof/), [paired results](../experiments/v14/nyc/metrics/paired.csv) and [refinement check](../experiments/v14/nyc/finish_check.py). The development interview is separate from the six matched cases. |
| Rental order | [Rental matrices](../experiments/v14/batch/data/), [order trials](../experiments/orders/measured/cases.csv), [audit](../experiments/orders/audit.py), [plot code](../experiments/figures/make_orders.py) and [distinct-history analysis](../experiments/v16/core/measured/orders.csv) |
| Bounded quality | Filter [paired outcomes](../experiments/v14/batch/results/alpha_by_city_and_truth.csv) to `budget_type=LP`, `budget=128`, `left=mixed`, `reference=without_answers`. Read [case-level unresolved counts](../experiments/v14/batch/results/cases.csv). |
| Adaptive selection | [Rental selector comparison](../experiments/v14/acquisition/measured/summary.csv), [NYC transfer design](../experiments/transfer/design.json), [v15 fixed interview verification](../experiments/cert23/measured/summary.csv) and [v16 paired sensitivity](../experiments/v16/selector/measured/sensitivity.csv) |
| Error budgets | [Previous bounded study](../experiments/v16/robust/measured/cost.csv), [full refinement](../experiments/v16/refined/measured/summary.csv) and [reclassified old ledgers](../experiments/v17/branches/measured/old_ledger.csv) |
| Synthetic tests | [Controlled partition](../experiments/v14/archive/proofs/six/verify_partition.py), [catalog certificates](../experiments/v14/skip/results/certificates.csv) and [large witnesses](../experiments/v14/skip/results/large_profiles.json) |
| Other workloads | [L4 IOD grid](../experiments/v14/archive/provenance_gpu/L4_IOD_nonlinear.csv), [EA and AA recommendations](../experiments/v14/archive/provenance_gpu/T4_recommendations.csv) and [serial AMPLe pairs](../experiments/v14/archive/provenance_serial/serial_pairs.csv) |

IOD has separate initialization and adaptive counts. Its four budget requests reuse a single IQ run per buyer and include time-limited outcomes. EA and AA use unit powers for single-item recommendations. Their nonlinear trials stress the assumed model. The AMPLe adapter compares fitted sets on a separate serial CPU protocol, with the same trajectory at 14 and 15 comparisons. Keep these workloads, charged turns and timing scopes separate.
