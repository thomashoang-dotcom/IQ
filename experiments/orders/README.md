# Testing proof reuse on rentals

We replay the recorded structured interviews from the three-experiment study. The 54 simulated sessions share 27 feature matrices and 18 city, seed and utility-family profiles. Listings may recur across catalog sizes. Each recorded interview has one power-range answer [0.5, 1.5] and 14 pairwise responses. We test post-interview filtering with tolerance 0.05. The v14 rental fixtures already influenced development. Repeated times are measurements on the same trajectories.

## Recorded outcomes

The attempt cap is 36. The range screen leaves 168,036 of 207,000 row occurrences across 54 histories. Exclusions below count additional removals pooled across those histories. The retained percentage averages the ratio to each full catalog, giving equal weight to every history. All arms kept all 434 target occurrences and 15,801 witnessed occurrences at every checkpoint. These two sets may overlap.

| Rule | Mean benefit order | Exclusions | Mean retained | Median ms | Mean retained at 200 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Dominance | Increasing | 1,694 | 70.55% | 362.40 | 71.83% |
| Dominance | Decreasing | 13,285 | 67.83% | 284.31 | 71.02% |
| Checked limits | Increasing | 49,678 | 49.65% | 403.10 | 57.63% |
| Checked limits | Decreasing | 14,503 | 65.31% | 299.49 | 69.58% |

Increasing checked limits excluded more rows than decreasing dominance in 50 histories at the attempt cap. Two tied and two favored decreasing dominance. At 200 ms those counts were 48, 2 and 4. Against increasing dominance the corresponding counts were 51, 3 and 0 at the cap and 49, 5 and 0 at 200 ms. The gain depends on the order. With decreasing order, expansion removed just 1,218 extra rows overall at the cap. The large difference between pooled exclusions and the number of histories won for dominance alone reflects the influence of larger catalogs.

Of the 49,678 removals with increasing checked limits, 1,500 lie in the pivot's own down-set, 37,564 are incomparable with that pivot and 10,614 dominate it with at least one strict improvement. These geometric counts refer to the pivot that first removed each row. The difference of 47,984 removals between the two increasing-order runs compares paths that can test different pivots.

## Reproduce or verify

Run these commands inside the orders directory, with an intact sibling v14/batch directory. Use the environment specified in v14/requirements.txt. The Linux reference process used Python 3.12.16 with NumPy 2.3.5 and SciPy 1.17.0. Keep assertions enabled. No network, model calls or credentials are needed.

```sh
python -B audit.py measured
python -B prefix.py
```

The optional prefix script compares the increasing checked-limit pivots and proofs against the archived v14 mixed run up to the cap. All 54 match exactly. It also computes the three geometric counts above.

The checker invokes no LP solver. It reconstructs the range decisions, verifies witness profiles and transcript signs, checks the eligible pivot order and rival support, verifies every saved accepted bound over the continuous intervals, and reconstructs the retained rows. It also checks time monotonicity, per-budget commitments, coverage and the reported tables. The clock readings and rejected LP proposals require a new measurement to revisit. The checker does not establish optimality of a numerical proposal.

For new measurements use a separate directory. A smoke run selects one London session. The full run chooses the first two available CPU IDs, or one if there is only one CPU. Use `--cpus 2 3` on the measurement command to select the original IDs when available.

```sh
python -B measure.py demo --smoke
python -B audit.py demo --write
python -B audit.py demo
python -B measure.py fresh
python -B audit.py fresh --write
python -B audit.py fresh
```

The measurement script checkpoints completed sessions atomically and resumes the same invocation when source, protocol and environment metadata match. Interruptions before a completed session cause that session to start over. The full run uses up to two single-threaded workers, each pinned to one CPU. Every session's four arms run serially on the same core, starting with a different arm across repetitions. A controlled synthetic case warms each worker and is excluded from reporting. The arms share the original cached range, rival set, solver and integer checks. The allocator and shared-host load can affect times. Changed LP versions can also change proposals. Measured counters and mask hashes are preserved for comparison.

## Design

The study plan is in protocol.json. All four arms use the same LP to propose a mixture of rivals and choice multipliers for each pivot they test. Different pivots can have different mixtures. The rivals are the union of the top eight by mean normalized benefit and the top four per attribute. The LP uses nine sample powers. The acceptance check uses integer bounds valid over the full interval with 72 fractional bits and at most nine bisections. A failed proposal or failed check keeps the row. See the sibling v14/batch/README.md for details on range proofs and inputs.

* **dom** checks a pivot x and removes every active row at or below x in every attribute after a successful exclusion.
* **box** starts with the same check and uses binary search to raise each coordinate to an observed level accepted by that check. It removes every active row at or below those verified limits. The time includes sorting the levels and checking proposed increases.
* **up** visits surviving rows by increasing mean normalized benefit with ties in row order. **down** reverses the complete order including ties. The next attempted pivot can differ when earlier proofs removed different rows.
* All results are conditional verified outer sets. A valid compatible profile proves a row must remain under the given uniform coverage requirement. A row that survives and lacks a known witness remains unresolved. The same offline set of witnesses is used across all arms for classification only.

## Records

* manifest.json identifies inputs, code and environment. Each case file holds one common set of integer proof decisions per arm and all three measured time paths. The runner requires identical pivot sequences, accepted certificates, masks and commitments across repeats before it writes the case.
* trials.csv and cases.csv include per-trial and per-session records, respectively. Each fixed attempt budget uses median elapsed time. At each time checkpoint we keep the middle observed prefix ranked by completed tests across three repetitions, breaking ties by elapsed time. No test after 36 counts. Elapsed time is the credited work through the last completed test. It is zero if none completed. This analysis measures progress and cannot guarantee termination by the checkpoint.
* summary.csv gives pooled counts, arithmetic means over sessions and quantiles across the selected session measurements. Elapsed times include resident-input validation, sorting, LP setup, proposals, immediate checks and mask updates. They exclude catalog preparation, range classification, user interaction, scoring, independent replay, witness search and file I/O. The sum of credited work is not an end-to-end time.
* contrasts.csv compares matched arms by removals. Matrix-level comparisons sum the two truth families at each matching matrix before counting directions. The comparisons are descriptive. Neither replicated timing nor a second utility family creates a new catalog.
* paired_alpha.csv splits by city and truth. Each row gives eligible and jointly covered pairs, paired means and lower, tied and higher counts for the left arm at absolute tolerance 1e-12. The evaluator counts a true target if its shortfall from 1.05 times its score to the best score is at most 1e-12. The largest positive shortfall among returned nonmembers defines evaluated additive alpha only after complete target coverage. The checker halts on any lost target.
