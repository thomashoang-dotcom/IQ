# Does a cached range justify another 12 LP proposals?

This experiment begins after one range response and fourteen recorded comparisons. It reuses the structured, neutral London fixtures in the sibling directory `../v14/batch`. The only online decision is whether to run the existing mixed search with a 12-proposal cap before producing a report for each retained listing. A skipped search returns the cached exact range restriction. A completed search keeps all survivors except those covered by checked exclusion certificates. The two answers may have different sizes. Neither branch claims to recover the exact set for the whole transcript.

## Recorded results

Times below sum the three input medians in seconds. Selection cost is the median across nine invocations per plan. All eighteen calibration searches together cost 5.731 seconds, charged separately. Tree construction took 19.2 to 19.8 ms per matrix.

| Downstream work | Skip | Verify | Policy | Policy runs verification | Selection cost |
|---|---:|---:|---:|---:|---:|
| Resident index | 0.770 | 1.203 | 0.875 | 0/9 | 4.945 ms |
| Full scan | 6.218 | 4.643 | 4.711 | 3/9 | 32.525 ms |
| Distance percentiles | 32.532 | 26.776 | 28.957 | 7/9 | 146.265 ms |

The faster fixed choice beat the policy in aggregate on every plan. On the index, even correct skip decisions incur the sampling cost. Variation in report time also contributes to the gap. On the other plans, costs depend heavily on how many rows verification removes. For seeds 73137, 73139 and 73141 it removed 1,900 of 12,411, 6,191 of 12,378 and 50 of 12,464 rows respectively. Forecasts were 1.72%, 11.52% and 12.08%. A higher per-row cost alone cannot compensate for a poor selectivity forecast. The scan's total for unconditional skip ranged from 3.61 to 8.32 seconds across repetitions, so small gaps are especially uncertain.

Both fixed controls covered every target for all three eligible London linear pairs and all three eligible London nonlinear pairs. On these jointly covered pairs, mean evaluated alpha fell from 0.8113 to 0.7730 for linear users and from 0.8089 to 0.7711 for nonlinear users with verification. Within each family two cases improved and one tied at tolerance 1e-12. Every policy output matched one of the two fixed masks. A cheaper action can thus retain a less selective answer. Detailed policy results remain separate by repetition.

## Running and checking

Use Linux with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. Keep the supplied directory layout. From this directory run the quick audit with

```sh
python -B check.py results
```

This verifies source and data identities, branch decisions, the ordered blocks, stored mask hashes against archived controls, output hash consistency, timing arithmetic and every derived table. It reads the existing results. To recheck proofs and reevaluate coverage independently from the saved audit controls, run

```sh
python -B check.py results --deep
```

To repeat the timed experiment, use a new output directory and write its summary tables with

```sh
python -B run.py fresh
python -B check.py fresh --deep --write
```

The default is the lowest allowed CPU. The recorded run used `--cpu 6`. The process pins itself to one CPU and sets numerical libraries and HiGHS to one thread. Leave Python assertions enabled. Restarting with the same directory resumes completed blocks under a matching source and environment fingerprint. Use a new directory for fresh timings. The supplied timings are wall times from a shared machine. Load and timing noise can change the branch selected. Execution takes several minutes.

## What the timed run includes

The design in `PLAN.md` was fixed before the new timings. The underlying test fixtures and the earlier benchmark were already known. This is an exploratory cost study on three distinct matrix and history pairs. Each pair represents two simulated users with identical recorded answers, evaluated separately for coverage. Calibration and evaluation can share London listings. The six evaluation users provide three distinct execution inputs.

For each evaluation seed, use four 10,000-row sessions from the other two seeds. Take the mean of their three-run median verification times and the mean of their excluded fractions. Repeated histories retain session weight during calibration. Some calibration sessions enter more than one fit. The timed policy measures the report cost on a deterministic uniform sample of 128 cached survivors. It runs verification only when that time multiplied by the predicted excluded count and divided by 128 exceeds the predicted verification time. The estimate is deliberately simple. It ignores differences in query cost among rows and uses no size adjustment. Calibration sees neither evaluation measurements nor hidden utilities. The archived file checksums cover the full input package. Only the offline evaluation uses utility values.

Warm-up, range reconstruction, index construction and calibration precede the trial clocks. Forecasts are precomputed. Selection, sample construction, the discarded probe, LP proposals, online certificate checks, mask materialization and the complete report all count in the applicable arm. Proof replay, evaluation and cross-checks run outside the trial clocks. The index and blocked scan compute the eight nearest other distances. The separate distribution report computes nearest-rank 10th, 50th and 90th percentiles of the distances to all other listings. All plans use the full matrix for reference points, including rows omitted from the report. The order of the three arms rotates for every input and plan. Each arm occupies each position once over the three repetitions.

The experiment checks every shared report value against the unfiltered computation at relative and absolute tolerance 1e-12. It cross-checks full indexed results against full scans and compares three distribution reports per input per repetition with direct sorting. It replays each search certificate and checks mask identity before recording a block. The separate deep audit reconstructs the range and replayed masks for each input, checks all answer signs and requires full empirical coverage in both branches before reporting evaluated alpha.

## Evidence files

All CSV times are milliseconds. Positive savings mean that the named arm took less time than its control.

| File in `results` | Contents |
|---|---|
| `environment.json` | Machine, dependencies, affinity and source hashes |
| `calibration.json`, `calibration.csv` | Eighteen timed searches, with first-repetition proofs in JSON |
| `tree_build_ms.json` | Separate construction time per resident tree |
| `run_*_*.json` | One complete block per seed and repetition with proofs |
| `trials.csv` | All 81 invocations, forecasts, separately timed stages, branch, sizes and hashes |
| `per_input.csv` | Three-run medians, counts and actual list sizes by seed |
| `summary.csv` | Sum of three per-input median wall times, individual repetition sums and median decision cost |
| `comparisons.csv` | Savings by the primary statistic and within each matched seed and repetition |
| `cases.csv` | Per-user empirical evaluation of each returned mask, including size, fraction, precision and coverage at epsilon 0.05 |
| `paired_alpha.csv` | Evaluated alpha by truth family, plan, repetition and control, with eligible and jointly covered counts and tie tolerance 1e-12 |
| `diagnostic.csv` | Post hoc sensitivity check using fixed prices for both possible actions |

The diagnostic prices each observed action at its unconditional median for that input and adds the measured selection overhead. It averages the three estimates per input. Estimated regret is this mean minus the better unconditional median. These estimates isolate branch selection from timing variation. They are derived after execution and play no role in making decisions. Use `summary.csv` for measured results. No significance or generalization claim follows from three inputs or their repeated timings.
