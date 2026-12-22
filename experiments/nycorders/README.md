# What does extending the exclusion bound buy over ordinary dominance?

This experiment replays NYC 2024 from the sibling `../v14/nyc` archive. The 17,167 four-benefit rows, histories and algorithm are fixed. One range answer gives powers in [0.5, 1.5] and 14 recorded comparisons constrain each search. The near-optimality multiplier is 1.05. No new answers were collected. Two profiles give the same history for seed 73141. We time that history once per arm and repetition, then score both profiles separately. The five histories reuse one catalog.

## Reproduce

Run from this directory under Linux with Python, NumPy and SciPy as in `measured/environment.json`. Keep assertions enabled. The first command checks the archived experiment without running the optimizer. The next two pairs create separate smoke and full runs in new directories. The last command reruns the earlier development experiment.

```sh
python -B check_orders.py measured

python -B run.py --output quick --smoke
python -B check_orders.py quick --write

python -B run.py --output fresh --workers 2
python -B check_orders.py fresh --write

python -B development/review_check.py ../v14/nyc fresh_development
```

The archived full run used `--cpus 4 5`. By default each worker pins itself to one of the first permitted CPUs, with solver and numeric libraries set to one thread. Use `--workers 1` for a serial rerun. Timing varies with hardware and contention.

## Controlled comparison

Both arms use the same 5,426-row cached range mask, descending mean benefit (reverse of the stable ascending order), common maximin rival followed by the 85 skyline rivals, shared witnesses, admission checks, and vectorized mask updates. Dominance stops the certified bound at the pivot. Ceiling extends individual coordinates using the same proof coefficients before applying the mask. Every trial begins with a fresh mask and a cleared completion interval cache.

A test is one attempted pivot LP in either pass, including unsuccessful attempts. Extra witness searches and subdivision during completion cost time but do not count as pivot tests. The recorded wall time sums the two-pass search with immediate verification and mask updates, set conversion and the completion loop, following `../v14/nyc/paired.py`. Excluded work includes input and catalog preparation, range fitting, skyline cover construction, interview acquisition, completion setup, the separate relaxed feasibility diagnostic, file output and offline audit. The two single-thread workers shared the machine. A history stays on one worker. Paired order alternates over three repetitions, with the starting arm alternating across sorted histories.

| History | Tests D / C | Median seconds D / C | D / C time | Pivot-incomparable removals C | Exact size |
|---|---:|---:|---:|---:|---:|
| 73137 linear | 241 / 78 | 6.861 / 3.653 | 1.878× | 1,635 | 38 |
| 73137 nonlinear | 211 / 59 | 4.528 / 1.750 | 2.588× | 1,532 | 41 |
| 73139 linear | 301 / 136 | 4.939 / 3.366 | 1.467× | 1,723 | 51 |
| 73139 nonlinear | 234 / 91 | 5.366 / 2.734 | 1.963× | 927 | 39 |
| 73141 shared | 409 / 206 | 17.968 / 14.980 | 1.199× | 1,359 | 202 |

D denotes dominance and C denotes ceiling. The median of the five ratios of medians is 1.878. Counts use each history once. Across histories the test count fell from 1,396 to 570. An incomparable removal is relative to that proof's pivot. Another pivot might also have removed the same row. The smallest time gain occurs for 73141, where both arms send 31 rows to completion, find 24 witnesses and exclude seven rows using 25 boxes.

## Evidence

- `measured/environment.json` records source and input hashes, clock, schedule and versions. CPU-specific preparation files give the excluded costs. `trials.csv` gives raw measurements and proof digests, and `summary.csv` gives per-arm medians. Individual stage medians need not sum to the median total.
- Ten compressed proof files contain each first repetition. The generator requires identical proof digests across repetitions. The checker replays range proofs, accepted exclusions, witness memberships, masks and completion with the independent v14 proof checkers. It compares exact IDs to archived `finish/proofs.json.gz` and writes `proof_audit.csv`. It also checks consistency of attempt counts by advancing over the fixed order between accepted events. A rank reset indicates pass two. With no reset, assigning all accepted events to pass one reconciles these logs. Timings remain measurements.
- Only the post-run checker reads `evaluation.json`. `quality.csv` and `paired_alpha.csv` compare the identical certified outputs on each eligible profile. NYC 2024 linear and nonlinear have three jointly covered pairs each out of three eligible, all ties within 1e-12. Mean evaluated alpha for both arms is 0.226811 linear and 0.214151 nonlinear. These are evaluation statistics, separate from the exclusion proofs.
- `development/` is the earlier seed 84031 diagnostic copied with its recorded results. Its five configurations use three repetitions each and need no completion. The quick checker audits the saved development arithmetic and input hashes. Rerunning its script regenerates and checks proofs in memory. Keep its timings separate from this new experiment.

## Why pivot order alone cannot explain the counts

From this directory run `python -B ../frontier.py` to check the packaged `../frontier.csv`. After a full replay use `python -B ../frontier.py --orders fresh --write --out fresh/frontier.csv`. For each history, remove the exact possible IDs from the cached range mask and merge equal benefit vectors. Every remaining maximal vector needs its own action under ordinary downward transfer from an excluded catalog pivot or single-row exclusion. A catalog pivot dominating a vector in the exact range mask belongs to that mask by monotonicity. If also excluded, its vector must equal the maximal one it dominates. The geometric bound says nothing about execution time.

Across the five unique histories, the sum of those lower bounds is 1,211. Dominance uses 1,242 actions and meets the bound in four histories. Ceiling uses 416 actions and falls below the bound on each history. These totals count one accepted group exclusion as one action and each individual completion exclusion as one action regardless of tree size. All 14 individual exclusions across both arms come from the same seven rows for the shared 73141 history. The older development diagnostic is listed separately in the CSV.
