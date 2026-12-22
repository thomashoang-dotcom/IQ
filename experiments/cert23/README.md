# NYC 2023 continuous membership verification

Use this folder with the sibling transfer and v14/nyc folders. The frozen procedure is in plan.md. Begin with the recorded answers from the search of 128 properties. The exact range-only control uses the same four attributes and the same interval [0.5, 1.5] on every power. In each subsequent search, only the feature matrix and the signed comparisons reach the solver. Every proof is conditional on the utility model, interval and answers. A possible row may have a different witness from every other row.

## Reproduce the analysis

From this directory, inspect the stored run without solving any optimization problems.

    python -B report.py

Run the synthetic control and a new verification study in an empty destination. A repeat of the second command on the same system resumes the complete recorded histories, subject to environment and input hashes. Regenerating acquisition is optional. If a fresh acquisition folder is used, pass its location to both programs as the source argument.

    python -B verify23.py preflight
    python -B verify23.py run --source ../transfer --output fresh
    python -B report.py --source ../transfer --output fresh --write
    python -B report.py --source ../transfer --output fresh

The search requires Linux, NumPy and SciPy. To pin it to a single available CPU pass the optional CPU argument, for example `--cpu 7` on the reference host. Use the same setting on resume. The recorded search used one process pinned to CPU 7 on an Intel Xeon Platinum 8573C host with one numerical thread. A separate two-worker job had already collected the interviews. These timings do not include that job. Do not use Python optimization flags since verification depends on assertions.

## What the audit checks

The auditor verifies the source and input identities in environment.json, then replays the range mask in range.gz. Each recordNNN.gz has four configurations for entry NNN in interviews.json, with zero-based indexing. Their execution order rotates by interview. The first stage uses either a box bounded by a catalog pivot (dominance) or individually extended coordinate ceilings (ceiling). Low visits rows in ascending mean benefit order and high reverses that order. Both stages of the initial search test the current candidate with a single rival or a skyline mixture. Dyadic refinement then processes each unresolved row independently.

The audit uses integer interval calculations in the sibling NYC checkers to verify every witness and cut, including every leaf of an exclusion tree. It reconstructs both retained and witnessed IDs at closure. Exact means that an allowed witness exists for every retained ID. In case of unresolved rows the retained set is still an outer answer. A witness accepted for one configuration must survive all four. Whenever the four configurations close, their IDs must agree. The evaluator checks signed replies and full target coverage after replay. The target test is 1.05 times utility at least the catalog maximum, with 1e-12 absolute tolerance. A tied history would conservatively retain the full verified range mask without claiming feedback closure.

## Tables in the output folder

- **metrics.csv** holds one row per interview and search configuration. The four computations concern one interview. The tests column counts logged initial candidate LP attempts, including unsuccessful attempts. These are bounded and checked against ledger lengths. Proof checks alone cannot recover failed proposals, search timing or the visit order of attempts with no stored proof. The first_open column counts separate refinement candidates. Each branch exclusion counts as one row-level exclusion regardless of its number of leaves.
- **summary.csv** groups results by acquisition policy, search configuration and truth family. Means are case means. Exact counts, unresolved rows, targets, misses and total tests are sums. The all_policies group counts the use of each interview and repeats the corresponding true target across three selectors. Aggregate it within a fixed configuration. Repeated weights in the two truth families remain linked.
- **controls.csv** and **control_summary.csv** count the range mask and all 128 rows once per seed and truth. The range preprocessing time in range.gz is a shared catalog cost, including preparation of the bounds, range solution and cover. No separate return-all timing was measured.
- **histories.csv** groups signed, ordered transcripts after orienting each pair winner first. **operations.csv** includes both all sessions and a sensitivity analysis keeping the first occurrence of each distinct transcript. Totals, ratios and fewer/equal/more counts compare each configuration to dominance with the same ordering. The exact-only floor counts distinct maximal impossible feature vectors in the range set after feedback. Each such vector requires a separate ordinary catalog-pivot deletion because any impossible catalog row dominating it must also be range-possible and hence coincide with that vector. The floor concerns exclusion objects, with a whole refinement tree counted as one object. It does not bound the number of LPs, scalar comparisons or seconds.
- **pairs.csv** and **paired_alpha.csv** use ceiling_low throughout, including for any incomplete searches. Controls use their fixed sets. Alpha is defined for both arms only when both cover all true targets. It is the maximum positive additive deficit max utility minus 1.05 times the returned utility over extra items, or zero with no extras. Lower, tie and higher compare the left value to the right with absolute tolerance 1e-12. Both means use the same jointly covered pairs. Size and F1 differences use all eligible pairs.
- **sensitivity.csv** is an exploratory, post-run paired bootstrap for size and F1. The same 20,000 samples of 18 complete weight blocks as in the acquisition analysis preserve both truth families and all arms (PCG64 seed 523121). Combined contrasts average within each weight block first. Lower, tie and higher are signs of the 18 block differences. The 2.5th and 97.5th percentiles are unadjusted and conditional on one catalog.

Search seconds add the two resident candidate passes and the refinement loop. The timers exclude loading, setup of the refinement solver, the separate relaxed-model diagnostic, serialization, evaluation and this audit. Concurrent host load can affect the single observation per configuration. The operation counts and proof records provide the reproducible comparisons.
