# Continuous verifier on archived six-attribute histories

This experiment isolates verification after a fixed interview. Every method uses a normalized benefit matrix and the archived IQ responses or an explicit ablation of those responses. Each interview used one range answer and 14 distinct pairwise comparisons. The power range is [0.5, 1.5] and epsilon is 0.05. The timed verifier uses no hidden utility, fitted model, policy or raw listing information.

## Run locally

Use a Linux x86-64 environment with Python, NumPy and SciPy. The reference versions were Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Start in the directory containing this README. Keep Python assertions enabled. There is no network requirement after dependencies are installed.

The following commands use the packaged fixtures and reference proofs. They require no new LP solutions.

```sh
python3 -B test_rejection.py
python3 -B report.py results
python3 -B review_downstream.py results
```

The rejection tests cover missing records, invalid mixture and answer masses, invalid limits, oversized witness weights and a signed residual with positive endpoints but a negative interior value. The report command checks matrix and source hashes, all range decisions, recorded comparisons, accepted proof ceilings, pivot order, witness inclusions, mask commitments and 1,650 derived prefixes. The last command checks the downstream table arithmetic, repeated distance digests and correspondence to the verified masks. It uses logged measurements. Only a fresh execution can measure elapsed time or recompute distances.

For a small two-session run, use a separate output directory.

```sh
python3 -B batch.py smoke --smoke
python3 -B witnesses.py smoke --smoke
python3 -B report.py smoke --write
python3 -B report.py smoke
```

For a full rerun, replace the directory name with a fresh one as needed. The CPU identifiers below are the ones used for the reference run. Omit the CPU option on hosts with different available processors. The default is the lowest available processor. Each program uses one worker. The reference execution ran on a shared host with other work in progress.

```sh
python3 -B batch.py fresh --cpu 4
python3 -B witnesses.py fresh --cpu 5
python3 -B report.py fresh --write
python3 -B report.py fresh
python3 -B downstream.py fresh --cpu 3
python3 -B repeat.py fresh --cpu 3
python3 -B review_downstream.py fresh --write
python3 -B review_downstream.py fresh
```

A full run may take several minutes. The batch driver can resume from complete range and case files in the same directory if the run identity still matches. The per-case log is written atomically. A change of LP solver, executable or machine may change proposals, proof counts and timings. The validity checker operates on the recorded coefficients and does not assume solver optimality.

## Inputs and study population

The rental stratum contains every neutral, trusted, structured serial IQ-Full history in the supplied Three Experiments run. London covers 500, 1,000, 5,000, 10,000 and 15,000 rows. Dallas and Denver each cover 500 and 1,000 rows. Each city and size has three seeds (73137, 73139, 73141) and both linear and nonlinear simulated preferences. The 54 sessions reuse 27 matrices with 103,500 matrix rows and 18 city-by-seed-by-family profiles. There are 207,000 session-row occurrences and 434 target occurrences. Different sizes can share listings. These are retrospective development cases with correlated observations. The 18-session rental_500 table is a subset. The controlled nonlinear case at seed 73137 with 500 rows is a separate diagnostic.

The fixture stores normalized binary64 arrays in `data/matrices.npz` and observed histories in `data/histories.json`. The evaluator scores and archived outputs are separate files used for reporting. No listing IDs, review text or listing text are included. SHA-256 identifies arrays in row-major little-endian order. Boolean masks use little-endian packed bits with zero padding.

The optional provenance command accepts the original Three Experiments ZIP. It validates the archive digest, source and run identities, member checksums, selection criteria, trusted features, charged turns, answers and simulated scores. It rebuilds the portable inputs in a new directory.

```sh
python3 -B extract.py "/path/to/iq_ample_v1_full_all_results (1)(1).zip" regenerated
```

| Input | SHA-256 |
|---|---|
| IQ_AMPLe_Three_Experiments_Colab (1)(2).ipynb | 86266c794af0a56d1bab7c0fe5a12a951c825a2f3a1840bc40e59a23ba612532 |
| iq_ample_v1_full_all_results (1)(1).zip | 9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3 |
| IQ_v10_Reproducibility.zip | 032461623e41c95076012ad3ee24f765dea86dfbb2e0dc9c45c41258330116d2 |

The integer exponent verifier in `verifier.py` is unchanged from the common module of the supplied v10 reproducibility archive. The new range procedure records reusable proofs. The new search compares rival strategies while skipping inactive pivots. The reference run matched all 27 rental range masks and all 54 IQ comparison histories in the v10 fixture. Its adaptive pivot sequence can differ from the earlier fixed 12-pivot schedule.

## What is certified

1. **Range.** The endpoint reduction uses square roots. A unit-feature screen and a single-rival screen classify easy rows. An LP on a remaining pivot proposes simplex weights and a rival mixture. These vectors can certify many rows in one pass. The checker uses integer lower and upper root bounds in units of 2^-32 and nonnegative masses normalized by their actual positive sum. It stops with an error if a pivot is unresolved or any labels conflict. The resulting exact range mask R is reusable across histories with the same catalog, power interval and epsilon.
2. **Search.** All arms process active rows in increasing mean benefit, breaking ties by row index. They skip rows removed by previous proofs. The common rival list contains the eight best means plus the best four per feature, with duplicates removed. Single chooses one of these rivals by maximizing the minimum square-root gap at the pivot and optimizes comparison multipliers. Mixed optimizes both the mixture and comparison multipliers. Without_answers uses the mixed search with no comparison cuts. The single rule is a heuristic, with no claim to optimize over every single rival. Nine equally spaced powers guide proposals only.
3. **Acceptance.** Signed comparison terms use loser minus winner and nonnegative multipliers. The integer checker requires nonnegative weights, mixture mass exactly 2^56 and a strictly positive coordinate residual above 10^-12 throughout the continuous interval. It uses outward square-root bounds with scale 2^72, a conservative curvature bound and up to nine bisections. A binary search raises each coordinate ceiling among observed feature levels subject to fresh verification. A successful proof removes all active rows below or equal to the checked ceiling vector. The checker retains inconclusive rows. The report independently re-evaluates every saved ceiling using the same integer predicates.
4. **Constructive lower bound.** The separate witness search tries common powers 0.5, 1 and 1.5. At each power it maximizes the minimum comparison gap, then tries each coordinate direction at half the best positive margin. It rounds positive weights down at scale 2^24 and checks them after normalization. Each comparison and the strict target inequality must pass outward integer bounds at scale 2^32. The union V of witnessed memberships lies within the true history-feasible set and within every certified outer mask C. The column unresolved is |C| minus |V| for this limited witness search. Additional witnesses or a tighter reference can narrow this gap.

## Reading the output

- `results/range.csv` reports one construction per unique matrix. On the rentals, 2,807 LPs across 27 matrices took 38.658 seconds in total including initialization and checks. The median was 949.5 ms per matrix. The exact range masks retain 168,036 occurrences over the 54 sessions.
- `results/summary.csv` reports LP caps of 4, 12, 36, 64 and 128 per session. A run can finish early if every remaining pivot was visited or removed. At cap 128, mixed removes 76,933 occurrences with 4,039 accepted pivots among 6,704 attempts. Of the accepted proofs, 2,739 use multiple rivals. Another 72,894 rows are removed beyond the accepted pivots. The limited search witnesses 15,801 occurrences, leaving 75,302 unresolved among 91,103 retained.
- `results/cases.csv` and `results/paired_counts.csv` show the underlying session records and paired exclusion counts. At cap 12, mixed removes more rows than single in 41 sessions and fewer in 11, with two ties. Single removes 998 more occurrences overall. The mean of per-session fractions weights all sessions equally. Pooled row counts give large catalogs greater influence.
- `results/time_prefixes.csv` credits only iterations completed before each wall-time checkpoint, with a maximum of 128 attempts. If no attempt completed, the last credited time is zero. These prefixes measure progress. They cannot guarantee a hard stopping deadline for a noninterruptible LP.
- `results/witnesses.csv` separates proposal time from checking time for the optional offline lower bound. The lower bound never guides the timed exclusion path.
- `results/baselines.csv` and `results/controls.csv` report the historical numerical masks and their evaluation separately from the verified range mask. Archived stage timings were recorded under a different execution protocol and hardware. They do not enter the new timing comparisons. Only full target coverage permits evaluated additive alpha. A blank value corresponds to missed targets. The paired table `results/alpha_by_city_and_truth.csv` stratifies by city and truth family and reports eligible and jointly covered counts with 10^-12 tie tolerance.

The timing platform was Linux x86-64 on an Intel Xeon Platinum 8573C. The peak resident set of the batch process was 74,568 KiB including the loaded fixtures. The worker warmed each arm before timing one trace per session and arm with a cyclic order. The timer begins with resident matrix, exact range mask and archived answers. Setup covers validation, order and rival preparation. Search covers pivot-specific LP construction, solution and quantization. The remainder includes integer checking, transfer, updates and loop overhead. Each timestamp follows a completed attempt. Loading, fitting, question acquisition, serialization, validation replay and report generation are outside these intervals. The pooled cost per additional excluded occurrence divides aggregate elapsed time by aggregate exclusions beyond R. It is a threshold for uniform marginal downstream cost.

## Measured downstream workload

For all six London 15,000-row sessions, produce the eight smallest Euclidean distances to *other* rows for each retained row. The full catalog is always the neighbor reference. A block scan evaluates 64 queries at a time and partitions squared distances. The second implementation uses an exact single-thread cKDTree query. Both discard one zero self-distance, which preserves the correct distance multiset under ties. Each execution checks agreement on shared rows with the full-range workload and checks agreement between implementations at absolute and relative tolerance 10^-12.

The comparison starts with cached R and, for the indexed path, a resident tree. Index build time appears separately in `downstream.csv` once per matrix, repeated in corresponding rows. Each mixed arm pays for a fresh search, checks, reconstruction of the final mask and downstream computation. The baseline copies R and performs the same downstream operation. These workloads produce different numbers of row reports. Their comparison applies only when the consumer accepts any safe candidate superset.

`downstream_repeated.csv` gives the sum of per-session median times over three executions of each configuration. The scan took 6.599, 6.491, 6.481 and 7.706 seconds for range, 12, 64 and 128 attempts. The direction at 12 and 64 reversed between repetitions. Indexed times were 0.936, 1.357, 3.608 and 5.868 seconds. With the index, filtering increased median time in all six sessions at each cap. The shared host had substantial timing variation. These measurements support no general latency improvement.
