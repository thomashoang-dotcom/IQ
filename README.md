# IQ: Interactive Inference Loop Engineering Query for Multi-Dimensional Preference Learning

Thomas Hoang · v23 research artifact · Interactive preference queries under one possible error

[Check the v23 results](v23/README.md) · [Open the v20 notebook](notebooks/IQ_v20_Reproduction.ipynb) · [Earlier experiments](docs/REPRODUCIBILITY.md) · [Check the data sources](NOTICE.md)

A buyer may have made one mistake in a short interview. Which homes can the database still rule out? A proof that uses only replies 3 and 8 survives any correction to the other replies. The service can reuse it across those corrections and across other homes covered by the same coordinate bounds.

IQ asks for one range of attribute powers and at most fourteen pairwise comparisons. A clarification or abstention consumes a turn. The fitted model ranks homes and can suggest a shortlist. The verifier separately keeps every home that could qualify for a compatible buyer. A *witness* is a checked buyer who would keep a given home. Different homes can have different witnesses. A failed exclusion leaves the home on the list.

Ordinary search assumes truthful replies. Protected search allows one wrong weak binary comparison on the questions actually asked. Both need correct catalog features, a trusted power range and a buyer in the stated utility family. An incorrect range can invalidate coverage even when all comparisons are truthful. See [the range sensitivity study](experiments/v18/interval/README.md). All buyers are simulated.

## Evidence for the v23 manuscript

The new [verification guide](v23/README.md) covers the last comparison, the selector audit and the five archived studies. The two v20 notebooks still reproduce the original experiments. Their names identify their actual software version. The v23 checks run directly from this repository and use the same solver. The [v21 snapshot](https://github.com/thomashoang-dotcom/IQ/tree/d8f4946dc2f13a0d0fda535941d938cdbc33e925) preserves the previous paper's evidence.

| Manuscript | Where to inspect the evidence |
| --- | --- |
| Algorithm 1 | [Four-attribute solver](experiments/v20/solver/README.md) and [bounded filter](experiments/v20/stable/README.md) |
| Table 1 · Preference inequalities | [Matched control by dataset and utility](v23/archived/data/cuts_15.csv) and [protocols](v23/archived/README.md) |
| Table 2 and Figure 2 · Proof reuse | [NYC and London](experiments/v19/pruned/measured/trials_summary.csv) and [Dallas and Denver](experiments/v19/transfer/measured/times.csv) |
| Table 3 · NYC 2024 | [Paired records](experiments/v14/nyc/metrics/paired.csv), [refinement](experiments/v14/nyc/finish_check.py) and [earlier interviews](v23/archived/data/nyc_interviews.csv) |
| Table 4 · Question policies | [Selector accounting](v23/selector_results.txt) and [sessions](experiments/v17/adaptive/measured/cases.csv) |
| Table 5 · Last comparison | [All 36 sessions](v23/results.csv), [group totals](v23/totals.txt), [case 0](v23/case0/pairs.csv) and [unresolved rows](v23/followup.csv) |
| Table 6 · Adaptive errors | [Adaptive continuations](experiments/v17/adaptive/measured/) |
| Table 7 · Report costs | [Reporting times](experiments/v20/bridge/measured/summary.csv) and [per-history records](experiments/v20/bridge/measured/histories.csv) |
| Sections 7.7 and 7.9 · Scale, baselines and language | [Per-case data](v23/archived/data/), [five protocols](v23/archived/README.md) and [language checks](v23/check_language.py) |

**First check.** Download and extract the repository or clone it. Run the following commands from the root with Python 3.10 or later. Neither needs a model, a GPU or an external download.

~~~bash
python -B tools/check_artifact.py
python -B v23/check.py
~~~

For an offline comparison across the five historical studies, open [comparisons.html](v23/comparisons.html) in a browser after extracting the repository. See the [replay instructions](v23/README.md) for the Linux environment and the command to verify each proof.

**Reading Table 5.** Each session starts after a range reply and thirteen binary answers. The pool contains 32 proposed final pairs. The stored ledgers cover both directions of every proposal. Reusing verified profiles from the prefix gives the same minimum worst-case list size as exhaustive evaluation in each pool. The screened search would check 117 of 1,152 pairs. The linear program counts exclude common prefix work and the cost of computing the bounds. These are counts of solver work. The sessions use the same catalog of 128 NYC 2023 records and simulated preferences.

The public-facing files contain prepared numerical features and simulated choices. Raw provider archives, language model weights, private work files and the manuscript are excluded. See the [source notices](NOTICE.md) and [historical protocols](legacy/README.md) for attribution, optional dependencies and reconstruction. An archived output lets you inspect a reported measurement without reproducing the original hardware.

## What changed in v20?

[Changes and interpretation](docs/CHANGES.md) · [Recorded validation](validation/README.md)

| Study | Question and result |
| --- | --- |
| [Arithmetic and ties](experiments/v20/solver/README.md) | Do valid inputs fail near zero? We checked 3,243 endpoint enclosures across three powers. On two weak cycles, one rational witness certified all six rows. The previous solver left all six unresolved after 2,748 LPs per plan. |
| [Stable filtering](experiments/v20/stable/README.md) | Does moving rows or columns change the answer? All 14,400 crossed layouts mapped to the same solver input and logical IDs. These checks reuse a proof. All 324 earlier ordinary NYC lists were unchanged. |
| [Corrections](experiments/v20/branches/README.md) | Where does sharing save work? Across five histories the plans tied at 409 candidate LPs with one viable position each. Allowing all surviving positions required 2,166 separate or 831 shared LPs. |
| [Mistake size](experiments/v20/close/README.md) | Is it safe to assume a mistake is close? That condition shrank 73 of 89 first-reversal lists. It missed 33 of 276 targets on separated reversals. The default protects against an arbitrary weak mistake. |
| [Reports from the same interview](experiments/v20/bridge/README.md) | How long does it take to fit, select and encode reports? Sharing reduced the sum of per-history medians from 9.764 to 5.441 s in Dallas and 8.411 to 3.707 s in Denver. Both protected plans delivered identical bytes per history. The faster screen emitted 1,789 and 1,104 additional reports respectively. |
| [Return visits](experiments/v20/cache/README.md) | Can an additional catalog mask help? On six-feature returns it reduced time in all three cities. Building it would pay back after an estimated 30 London, 39 Dallas or 20 Denver batches under fixed costs. Each batch contains three requests. |

The four-feature report comparison uses five distinct histories, eight simulated buyers and five repetitions per plan and history. The six-feature return experiment uses different inputs and starts from a stored fit. Their times answer different questions. See [the guide](docs/REPRODUCIBILITY.md) for commands, counters and timing boundaries.

## Start with one buyer

Use a Linux CPU environment with Python 3.12. Run the following from the repository root. After installation, the example and the nine experiment modes run offline. They need no GPU, credentials, language model or raw listing files.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B examples/one_interview.py
~~~

The [example](examples/one_interview.py) runs the actual interview code, checks the resulting proof and then scores the three outputs. Its default buyer has nonlinear preferences over 128 New York homes. Five homes qualify for this buyer. The [archived interview](experiments/transfer/cases/i01.json) and [verified result](experiments/cert23/measured/metrics.csv) give the following outcome for case `s01re`.

| Output | Homes retained | Qualifying homes missed |
| --- | ---: | ---: |
| Fitted point estimate | 3 | 2 |
| Empirical union of fits | 8 | 1 |
| Verified outer set | 16 | 0 |

Why keep 16 homes when only five qualify? The same answers are compatible with other buyers. Every retained home has a witness in this case. That makes the set exact for the answers, even though it contains extra homes for this particular buyer. Try entropy-based question selection with `python -B examples/one_interview.py --selector entropy`.

## Run the proof-sharing solver

Use this command for one possible mistaken weak answer on a catalog of four benefit attributes. Run the supplied example with both plans.

~~~bash
python -B experiments/v20/solver/solve.py experiments/v20/solver/example.json
python -B experiments/v20/solver/solve.py experiments/v20/solver/example.json --separate
~~~

Both plans give the same five IDs in the [example](experiments/v20/solver/example.json). Each retained ID has a verified buyer. The default plan reuses exclusion proofs across possible corrections. The second plan tests them separately. Both plans first check for redundant omissions and share witnesses.

See [the input contract and proof replay](experiments/v20/solver/README.md) to supply your own JSON catalog. The solver accepts normalized four-dimensional benefits, a common range of [0.5, 1.5], tolerance 0.05, a neutral opening and up to fourteen weak choices over distinct unordered pairs. With fewer than two replies it conservatively returns all IDs. Run one request per process. A true trust flag confirms both features and range. Only a result with **exact** status settles every retained ID. An **outer** result can contain unresolved rows. An inconsistent interview can trigger a conservative fallback.

For other dimensions or a strict limit on candidate tests, use the [bounded Python interface](experiments/v20/stable/README.md). Its ordinary mode checks at most twelve candidate rows after the range and consistency checks. Its one-error mode processes omissions separately. The shared solver's timings apply only to that solver. The bounded interface keeps every row by default unless trust is explicit.

## Verify the archived evidence

~~~bash
python -B tools/check_artifact.py
python -B -m unittest discover -s tests -v
python -B experiments/run.py verify --output runs/verify
~~~

The first two commands use only the Python standard library. They check file integrity, compare every file in the embedded notebook release with [the unpacked experiments](experiments/), validate saved run records and cross-check key results. The third command runs the scientific checks, including the earlier proof and refinement tests. **Look for** `All requested stages passed.` and 42 entries in `runs/verify/complete.json`. See [recorded checks and expected outputs](validation/README.md) for timing and scope.

| Goal | Command or entry point |
| --- | --- |
| Inspect tables without running experiments | Set `MODE = "report"` in the notebook |
| Run the twelve-stage preflight and evidence checks | `python -B experiments/run.py smoke --output runs/smoke` |
| Repeat all six v20 studies | `python -B experiments/run.py new --output runs/new` |
| Repeat all six v19 studies | `python -B experiments/run.py v19 --output runs/v19` |
| Repeat the five v18 studies | `python -B experiments/run.py v18 --output runs/v18` |
| Repeat the five v17 studies | `python -B experiments/run.py prior --output runs/prior` |
| Repeat the six v16 studies | `python -B experiments/run.py v16 --output runs/v16` |
| Repeat the v15 CPU studies | `python -B experiments/run.py fresh --output runs/fresh` |
| Repeat the earlier CPU studies | `python -B experiments/run.py legacy --output runs/earlier` |
| Inspect or reconstruct IOD, EA/AA, AMPLe and NYC runs | [Historical methods and external dependencies](legacy/README.md) |
| Match a theorem, table or figure to its evidence | [Evidence guide](docs/REPRODUCIBILITY.md) |

The nine CPU modes operate on the supplied numerical fixtures. The earlier GPU training and Qwen measurements retain their own protocols. The main checks use archived evidence for these measurements. Leave Python assertions enabled and keep outputs under `runs/`. To resume completed stages use the same command, directory and runtime. Choose a new directory for a fresh measurement.

### Colab or Jupyter

Download the [self-contained notebook](notebooks/IQ_v20_Reproduction.ipynb). In [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, select the file and choose **Runtime → Run all**. The default mode is `smoke`. Choose `verify` to check the stored evidence or `new` to run all six v20 studies again. Run all cells from the beginning. Change the label for an independent repeat. The final cells export a ZIP with the supplied reference CSV files, a reference PNG and separate current-run records when applicable. Set `DOWNLOAD = True` in Colab to download it automatically. A browser preview may be unavailable because the notebook embeds the experiments.

For a smaller notebook, open the [compact launcher](notebooks/IQ_v20_Compact.ipynb) and supply this repository ZIP when prompted (the notebook refers to the v20 experiment version). It reads the same checked payload without extracting the entire repository. Both versions have the same experiment modes.

## What does the search order change?

![Two panels show the share of rental rows retained as the search receives more candidate tests or more time. Starting with low or high mean attribute values changes which exclusion rule removes more rows.](experiments/figures/orders.png)

[The search order study](experiments/figures/README_orders.md) uses 54 rental interviews. A smaller retained fraction means fewer rows for the next database operation. The left panel fixes the number of attempts. The right panel fixes elapsed time. Whether fewer retained rows save time depends on the downstream work. Compare the [original London task](experiments/costgate/results/summary.csv) with the [personalized task](experiments/v16/downstream/measured/summary.csv) and the [JSON report workload](experiments/v19/delivery/measured/summary.csv).

The [range checker](experiments/v16/core/) tests exact thresholds, the all-zero case and incomplete proposals. It reproduced the original masks on 27 rental catalogs and a synthetic control. The historical experiments retain the implementations that produced their records.

## Reading the release

- [Proof records](experiments/cert23/measured/) separate a witnessed row from one that is still unresolved. A failed exclusion keeps the row. Earlier numerical outer estimates have a different evidence standard.
- [Paired comparisons](experiments/v14/archive/provenance_serial/serial_alpha_by_group.csv) report evaluated additive α only when both outputs cover all true targets. Read the eligible and joint counts by dataset and truth family. Keep linear and nonlinear cases separate. Differences within 1e-12 are ties.
- [CITATION.cff](CITATION.cff) identifies the research software. Cite the manuscript and any upstream data or methods you use.
- [Source and rights notes](NOTICE.md) identify the external materials and modifications. The experimental tree is an exact snapshot. Its internal notes describe the original pre-release packaging, and older section numbers refer to earlier releases. See the [v20 guide](docs/REPRODUCIBILITY.md) for the original experiments and the [v23 guide](v23/README.md) for the new evidence.
