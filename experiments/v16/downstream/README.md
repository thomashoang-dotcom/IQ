# London reports for a fitted buyer

A report for a home lists the eight smallest Euclidean distances to other catalog rows after transforming each visible benefit to its fitted power and multiplying it by the square root of its fitted weight. A service willing to generate reports for a safe superset of possible homes can either report all homes or pay for filtering. All 5,000 rows always serve as potential neighbors. Only the list of homes requiring a report changes.

## Reproduction

Run inside this directory with the package requirements. No network or GPU is needed.

```sh
python -B run.py --verify
python -B run.py --run --out /tmp/iq16-london
python -B run.py --verify --out /tmp/iq16-london
```

Use a fresh external destination or resume the same invocation. The default verification command reads the bundled records, validates source identity, replays the range and ceiling proofs, checks the five reported subsets of requests, checks the decision arithmetic and measured masks, and rederives the CSV tables. It also recomputes example distances for each distinct fit against an independent direct norm calculation. Only a fresh execution times the plans and checks every returned distance against a full-catalog reference. Source, dependency and platform identity must match to resume. The unit of recovery is one completed four-request sequence for one arm and timing trial. Outputs are written atomically.

## Experimental design

The protocol is in PLAN.md. The three normalized London matrices use seeds 73137, 73139 and 73141. Each trial processes each of the eight method combinations on private empty caches. Each matrix and combination has three timing trials with rotated execution order. Every interview has a fixed sequence of fourteen comparison pairs, one range answer and no volunteered preferences. We isolate reporting from adaptive question selection.

| Stage | Input | Cache behavior |
| --- | --- | --- |
| cold | Original linear buyer’s London replies, elicited range [0.5, 1.5] | Empty caches |
| repeat | Identical request, no further user input | Copy the full cached mask and distances |
| new | Fresh nonlinear buyer answers the same 14 pairs with [0.5, 1.5] | Reuse the range mask and any identical answer |
| change | Alternative linear interview with the same binary choices and range [1, 1.5] | Refit the point model, rebuild the range and the index when used |

The third request uses new simplex weights drawn from a uniform Dirichlet distribution, followed by six independent uniform powers, using PCG64 seed 820000 plus the matrix seed. These parameters belong only to the simulator and evaluator. For the three catalogs, 4, 0 and 5 replies changed. The full cache key includes the normalized matrix digest, interval, tolerance factor, ordered replies and exact fitted parameters. Thus one of the new buyers yielded a full cache hit. The new_distinct subset reports only the two changed histories. It overlaps the new stage and is not a fifth type of request. The repeat is a reuse measurement and does not count as a new interview.

The point fit uses the packaged IQ learner, neutral initial conditions, 80 point steps and eight auxiliary fits with a cap of 12 iterations. The state is updated once per reply. We freeze a fit before invoking any report method. The same fitted parameters and inputs are available to every plan. Learned parameters define the report metric only. They cannot justify dropping a row. A cache hit returns the mask and distance array with a fresh copy. The cache model assumes reuse of an identical public feature query within one service.

## What the clock includes

Cold means empty application caches with normalized data, transcript and fitted parameters already in memory. These are reporting measurements. The shared interview, fitting, normalization, file I/O, process startup, independent proof replay and correctness checks are outside the clock. The fits files record separate fitting times. Warm-up uses two smaller range and report runs before measurements. The reference runs used one CPU thread pinned to logical CPU 6 on a shared host. See measured/environment.json.

The all arm builds no range mask. The range arm starts from the power interval alone. The verify arm performs 12 low-first mixture attempts on range survivors, with a continuous checked ceiling for every deletion. A retained row can still be unresolved. These are outer sets. The two lower powers 0.5 and 1 are supported explicitly with upper power 1.5. Both the initial range and the proof checker change with the lower endpoint. Range proof arithmetic uses outward-rounded endpoints, preserves exact roots, and keeps undecided rows. The stored logs had no undecided range rows. The comparison checker bounds the whole interval with outward-rounded 72-bit dyadic endpoints and recursive subdivisions. It is based on the v14 batch code. This module supports the recorded binary replies only.

The adaptive arm calibrates on the next catalog seed cyclically at 1,000 rows under the same interval using that seed’s linear interview. It counts both the calibration range work and 12 calibration attempts. Cached calibration entries are reused within the same sequence for subsequent requests with the same interval. It samples 128 uniformly selected range survivors without replacement and discards the sample after measuring report time. It pays for verification if extrapolated report savings exceed the measured calibration verification cost. This simple estimator does not estimate the cost of range construction because that work is already done by this arm. Calibration data come from the same source and catalogs may overlap.

All plans time the transformed features and any new index build. The exact scan partitions squared distances in blocks of 64 queries. The exact k-d tree uses a single worker, zero approximation and nine returned neighbors. Each method removes one zero self-distance, leaving eight distances. The reported object contains only sorted distances, so identical records do not cause ambiguity. Tied IDs have equal distances. The live checker compares the complete report on every shared ID with absolute and relative tolerances of 1e-12. The timer stops after copying the answer, before the independent audit. Every method retained all simulated targets on this small workload.

## Records and limits

- **measured/summary.csv** gives sums of per-input trial medians in milliseconds. The other median column is the median of the input medians. Each cache hit in the summary counts one input. Counts of verifications refer to actual trials. For an identical repeat, the mask comes from the first call and no new verifier is invoked.
- **measured/per_input.csv** separates the individual costs. Component medians do not add to the median total. Probe time is included in decision time.
- **measured/trials.csv** gives all 288 requests with mask and report digests. Columns ending in _ns are nanoseconds. Fields for skipped work can be blank.
- **measured/paired_alpha.csv** compares fixed verification against range and all, one paired output per seed and scenario. All eligible pairs were jointly covered. Ties use an absolute tolerance of 1e-12. Sessions repeated for timing or cache hits are not extra buyers. There are no pooled linear and nonlinear results.
- **measured/fits_*.json** store the observable histories and fitted parameters. Each compressed trial contains measured timing records and proof objects. Matching proof objects are checked once by content digest.

The benchmark compares eight concrete reporting plans on three matrices and simulated users. It does not establish an optimal database plan. The indexed plan reporting all rows had the lowest sum of medians with cold caches and a changed range. With cached range results and two genuinely different new fitted histories, the indexed range plan had the lowest summed latency. Smaller lists did not imply lower elapsed time.
