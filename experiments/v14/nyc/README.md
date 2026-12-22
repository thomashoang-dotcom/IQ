# New York City verification

This study uses the normalized binary64 features of 17,167 sales. The only observed information in the replay is a range response for powers in [0.5, 1.5] and fourteen forced choices. One profile uses one power per attribute. Comparison inequalities are weak for exclusions and strict for witnesses. These conventions establish the same possible sets for either interpretation. The factor is 21/20. Each replay holds the original interview fixed.

## Recheck the reference results

Run the following in this folder with Python 3.12 and assertions enabled. The first three checks use only the standard library. The evaluation also uses NumPy and SciPy.

    python -B proof/verify.py
    python -B check.py
    python -B finish_check.py
    python -B evaluate.py --output recomputed

The original proof in proof/ shows the independent seven-profile cover of 690 homes, the simple 649-home example and the pointwise counterexamples to every single rival for 22 homes. Its local documentation preserves the origin in the previous manuscript. The new search reads only the catalog and choices. It imports mathematical interval operations from the original checker. Its observed times cover a new discovery run with independent proof readback excluded. The evaluation-only file contains the hidden profiles and earlier masks, and iod.json records bounded IOD outputs. No profile, target, competing output or saved membership label is passed to search. Every saved first-repetition proof is verified from the input values and the per-prefix counts are checked. Repeats must have identical final row masks. The admission test uses 96 fractional bits on continuous exclusions, the separate checker uses 112, and the range and coarse witness checks use 32.

## Repeat all discovery work

    python -B search.py --output fresh --reps 3
    python -B check.py --results fresh
    python -B finish.py --data fresh --output fresh_finish --reps 3
    python -B finish_check.py --data fresh --output fresh_finish
    python -B evaluate.py --results fresh --finish fresh_finish --output fresh_metrics

For a brief run use a new path with search.py --smoke --reps 1 and check.py --smoke. Only the shared 84031 transcript is processed. See finish/README.md for the secondary search, rounding and tree checks. The 73141 transcript is shared by two users. The six paired NYC cases therefore have five distinct transcripts. The independent illustration at 84031 uses five other users with one common transcript. Never pool these two protocols.

## Reading the results

- results/preprocess.csv times the catalog construction and exact range decision separately. The first, second and third sums are 2.61, 13.02 and 2.76 seconds on a shared CPU. The verified set is independent of load.
- results/times.csv gives cumulative elapsed seconds, candidate tests, closure by whole-catalog witnesses and verified exclusions. The row method applies each checked exclusion only to its own candidate and retains witness sharing. It runs only on the development example. The box method reuses the same multipliers on a checked region. Time includes admission checks, with file I/O and subsequent standalone checks outside the timer.
- metrics/timing.csv reports medians by checkpoint. finish/cover.csv and finish/times.csv measure separate additional search work. The shared cover is built once per repeat. Mixture diagnostics are separate from the pure search.
- metrics/cases.csv and metrics/paired.csv compare all six cases. The verified stage ends after the two passes. The exact stage includes the final tree and witness work. Members are checked with a 1e-12 evaluation tolerance. The lower, tie and higher columns compare each method to bounded IOD on unrounded jointly covered pairs with absolute tolerance 1e-12. Every pair here is fully covered. Alpha is undefined on any pair that misses a target. The evaluator stops if this prerequisite fails.

For optional raw provenance verification, run extract.py in a disposable copy with two arguments, first the full NYC result ZIP and then the three-experiment IQ-AMPLe ZIP. This checks both digests and rewrites histories.json, evaluation.json and iod.json. Run proof/verify.py --archive with the second ZIP to link the common transcript. No original ZIP is required to use the bundled replay.

## Paired exact-result timing

Run python -B paired_check.py to check the recorded paired comparison, after check.py and finish_check.py. To regenerate it, use the following commands.

    python -B paired.py --output new_pair --workers 6
    python -B paired_check.py --output new_pair

This follow-up measurement holds the entire two-pass search, witness strategy, skyline cover and finishing routines fixed. With ceiling reuse disabled, each checked exclusion removes only its own candidate. Both paths still share a witness across the rows it certifies. Both are required to close every gap, then the new checker compares the final IDs with the independent finish log. Each worker is assigned one CPU and the two configurations alternate order on that CPU across three repetitions. On a host with fewer available CPUs the runner limits itself to the affinity mask. During the recorded trials six processes launched together. Individual cases finished at different times, so the amount of contention varied. The scope includes the two passes with immediate checks and the final witness and branch search with immediate checks. It excludes reusable catalog preparation, profile diagnostics for power mixing, the later proof replay, logging, the user interview and all language-model costs. Trial-level times and proof digests are in paired/trials.csv. Its summaries compare medians within each case. Repeated proofs must agree. Timings should never be compared to the separate T4 IOD runs.
