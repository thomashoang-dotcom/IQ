# From a signed interview to a rental report

The [design](PLAN.md) extends the supplied v19 referee diagnostics with a fifth timed plan for exact ordinary membership, the repaired arithmetic in both protected searches, and full evidence for every timed call. The [four-feature fixture generator](../../v19/transfer/study.py) supplies Dallas and Denver. The [report generator](../../v19/delivery/delivery.py) uses those same four features throughout this study. The earlier two-visit experiment used six attributes and a different interview.

## Run or replay

Use a Linux CPU and the environment specified at the root of the repository. From this directory, run the first command to check the recorded evidence. The second runs four boundary tests. The final two time a fresh run and check its results.

~~~bash
python -B run.py --verify
python -B test_bridge.py
python -B run.py --run --out /tmp/iq20-one-visit
python -B run.py --verify --out /tmp/iq20-one-visit
~~~

Use an empty directory for new measurements. To resume a measurement, repeat the second command on the same machine with the same source, CPU affinity, software versions and output path. Each complete order is written atomically. On resume the program warms each plan again and skips orders already present. The supplied run used one uninterrupted series of measurements with one logical CPU and one thread per numerical library. Process startup and source checks are outside the timer.

## Identify the result you need

* **all** renders every row.
* **screen** uses 16 real rivals and a conservative integer dominance test at the lower power. It ignores the comparison constraints during selection. It can return homes that cannot qualify, even when one answer may be wrong.
* **single** solves the ordinary query under the assumption that all comparisons are truthful.
* **omit** protects against one arbitrary wrong comparison. It tests for redundant corrections and shares witnesses, with separate exclusion proofs across branches.
* **omit_share** also transfers checked exclusion proofs across branches. Only the last two plans must solve the same protected query.

Each plan starts from all rows. Each fit uses the observed replies in their original order with seed 19, continuous powers and a neutral opening. It is independent of the truth family. Each render builds a new index over all 1,000 rows. Each retained listing receives one UTF-8 JSON line with fitted scores, distances, the IDs of eight nearest alternatives and four signed differences per neighbor. One verification compares the selected lines byte for byte to the corresponding lines of the full render. Another reconstructs the expected lines and recomputes their hashes from the saved fit during replay.

## Follow the evidence

* [Identity](measured/identity.json) records source hashes and hardware. The 25 compressed ledgers in [measured](measured/) each hold one complete order with the observed answers, fitted values, proof records, IDs, payload hashes and timing counters.
* [Trials](measured/trials.csv) contains 125 calls. Warm-ups are excluded. [Histories](measured/histories.csv) gives five medians per plan. [Summary](measured/summary.csv) sums the three Dallas medians and the two Denver medians separately. Every phase is summarized independently, so the sum of two phase medians can differ from a median of the sum.
* **selection_ms** includes fresh catalog construction for the three exact searches. **render_ms** includes transformation, full index construction, neighbor search and JSON encoding. **select_render_ms** includes both and the reporting function's bookkeeping. **full_ms** adds a fresh point fit. Acquisition, transfer over a network, disk storage and independent proof replay remain outside these times. All calls to a given history had identical fitted parameters. Differences in observed fitting times are timing variation.
* Every row in [buyers](measured/buyers.csv) is a single plan for one simulated buyer. Three pairs of buyers share a signed interview within each pair. Each identical history is timed only once per plan and repetition. The [paired comparison](measured/paired_alpha.csv) shows evaluated slack by city and utility family on jointly covered pairs, with absolute tolerance 1e-12. The comparison of ordinary and protected answers quantifies the cost of a stronger guarantee, while the two protected runs test a change in implementation.
* [Thresholds](measured/thresholds.csv) estimates the cost after JSON delivery at which an exact protected list becomes preferable to screening. For each city, subtract the screen time from shared verification time using **select_render_ms**, then divide by the number of extra reports the screen sends. This assumes the same linear downstream cost per report. No human inspection time is measured.

The protected runs call the [v20 numerical kernel](../solver/kernel.py) directly. Independent replay uses the [public solver](../solver/solve.py). The ordinary comparison uses the v19 catalog constructor on these fixed fixtures and v20 enclosures during search and replay. We check that every fixture value lies on the old grid and that its old interval encloses the repaired interval. For arbitrary inputs use the public solver. During replay, identical mathematical ledgers within a history reuse one verification after stripping timing fields. The checks certify membership decisions and validate recorded timing identities. They cannot reproduce historical wall times.
