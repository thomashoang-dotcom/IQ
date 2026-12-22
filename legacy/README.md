# Repeating the earlier comparisons

The main v20 verification runs independently of these optional experiments. Use this directory to inspect the methods that generated the earlier observations in the paper, or to run new trials. The [source inventory](source-identities.json) records the original notebook and result ZIP hashes. The source modules come from their embedded payloads. New launchers adapt the notebook cells to local files and give new runs their own identities.

| Study | Implementation | What the comparison measures |
| --- | --- | --- |
| Synthetic IQ and bounded IOD | [Sweep](iq/sweep.py), [off-grid extension](iq/utility_compare/continuous_iod.py), [IQ](iq/utility_compare/joint_experiment.py) | One IQ interview per case, reused across four IOD adaptive budgets. Initialization and completed adaptive comparisons are counted separately. Keep the original L4 measurements separate from the T4 re-execution. |
| Wang et al., ICDE 2025 | [Linear](iq/linear_companion.py), [nonlinear](iq/nonlinear_extension.py), [EA and AA interface](iq/isrl_adapter.py) | Single-item recommendation against linear truth, then stress tests under nonlinear truth. EA and AA keep unit powers. Their offline DQN training and projection costs are separate from online recommendation. |
| IQ and the AMPLe catalog adapter | [Study](serial/study.py), [IQ](serial/iq_engine.py), [AMPLe](serial/ample_engine.py) | The manuscript uses the three-experiment study. Its phase A measures budget prefixes, B compares curvature models and C measures a live language path. Keep these timings separate from the earlier CPU study that supplied the input identities. |
| NYC sales | [Experiment](nyc/nyc_runner.py), [data transformation](nyc/nyc_data.py), [holdout](nyc/nyc_full_catalog.py) | Full-catalog comparisons share a T4 host with concurrent workers. The 2023 sample provides a distinct evaluation set. |

IQ charges one power-range response plus at most 14 comparisons, including clarifications. Volunteered information is logged separately. Keep fitted sets, empirical unions, single recommendations and certified outer sets distinct. For comparative additive α, use jointly covered cases, retain eligible and jointly covered counts, and separate truth families within each dataset. The AMPLe adapter’s checkpoints at 14 and 15 comparisons share one trajectory. See [Oh et al.](https://aclanthology.org/2025.acl-long.1590/) and the [pinned upstream source](https://github.com/ml-postech/AMPLe/blob/0cad341f6a9e77063ef451c27732bf5c1534c797/main.py) for the distinct language-response protocol.

## Prepare private working copies

Start in this directory in a Linux shell with Python 3.12. Use a fresh virtual environment for each group of commands, especially the serial study with its original package pins. The staging utility copies the shared, byte-identical IQ modules into each study’s original import layout. It refuses to overwrite a directory. Keep external data, local caches, model files and generated outputs outside the public repository.

```bash
WORK=$(mktemp -d)
echo "$WORK"
python -B stage.py iq "$WORK/iq"
python -B stage.py serial "$WORK/serial"
python -B stage.py nyc "$WORK/nyc"
```

Retain the same `WORK` value throughout. Select a persistent working parent instead of a temporary directory for long runs.

### IQ and IOD on CPU

```bash
python -m pip install -r iq/requirements.txt
(cd "$WORK/iq" && python -B sweep.py)
```

For a separate run of the original unit tests, use `(cd "$WORK/iq" && python -B -m unittest discover -s tests)`. The default sweep uses a generated 32-row fixture, grounded template wording and a short training run. Read `IOD_Complete_Updated_v4_CPU_Smoke/session_progress.json` and `all_budget_results.csv` in that run folder. This tests the path without downloading a model. The [MIT-licensed upstream IOD notebook](iq/upstream/LICENSE) supplies the exact pinned declarations checked by [the loader](iq/utility_compare/iod_adapter.py). Its standalone study is separate from this off-grid baseline.

### Four-arm serial CPU check

```bash
python -m pip install -r serial/requirements.txt
python -B "$WORK/serial/replay.py" preflight "$WORK/serial-check"
```

This synthetic case exercises IQ-Full, IQ-Linear, IQ-Shared and the AMPLe adapter. It tests the budget, coverage, undefined α on a miss, archived endpoints, restart and export. The compact `origins.json.xz` records simulated profiles, generator settings and digests. The `archive_refs.json.xz` file contains numerical comparison records. The study uses the supplied NYC selector checkpoint, since the older rental policy bytes were unavailable.

### Rebuild historical catalogs

The snapshot checks reject provider changes. Use a cached copy of the exact release if a provider has moved a file. [NYC Department of Finance](https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page) supplies ten annual borough workbooks. The [input manifest](nyc/nyc_holdout_2023_provenance.json) gives the filenames, URLs and digests. Omit `--download` for a populated local cache.

```bash
python -m pip install -r iq/requirements.txt openpyxl==3.1.5 threadpoolctl
python -B "$WORK/nyc/rebuild_nyc.py" "$WORK/workbooks" --download
python -B "$WORK/nyc/replay.py" "$WORK/nyc-check"
```

The small NYC run uses IQ, IOD and AMPLe on one linear and one nonlinear fixture. For the full serial study, copy the reconstructed NYC inputs, then follow [the rental input instructions](serial/RENTALS.md) in the staged serial directory. Return to the serial environment before running these commands.

```bash
cp "$WORK/nyc"/nyc_sales_2024.csv.gz "$WORK/nyc"/nyc_holdout_2023.csv "$WORK/nyc"/nyc_holdout_2023_provenance.json "$WORK/serial/"
python -m pip install py7zr==1.1.0
python -B "$WORK/serial/rebuild_rentals.py" --cache "$WORK/rentals" --download
python -B "$WORK/serial/rebuild_rentals.py" --check
python -B "$WORK/serial/replay.py" ab "$WORK/serial-full" --full
```

Phase C is optional. It downloads a pinned Qwen3-8B GGUF and a llama.cpp Linux x86-64 server. Review [the download and verification code](serial/qwen_assets.py) before running it.

```bash
python -B "$WORK/serial/replay.py" c "$WORK/serial-full" --full
```

The results ZIP under the selected work directory contains local research inputs. Keep it private.

### Full GPU runs and external EA/AA code

Use a CUDA environment with compatible PyTorch. The [requirements](requirements-gpu.txt) follow the synthetic comparison notebook. GPU host libraries can differ across runs. IQ downloads Qwen3-8B for full runs. Training, model setup, time limits and contention make exact runtime replication unlikely.

```bash
python -m pip install -r requirements-gpu.txt
(cd "$WORK/iq" && python -B sweep.py --full)
```

To add the [ICDE 2025 methods](https://mxieaa.github.io/paper/ICDE25.pdf), use the authors’ own pinned checkout under their terms. The [source manifest](nyc/icde_source/manifest.json) supplies expected digests. The checkout serves both the synthetic and full NYC comparisons. Run the synthetic T4 comparison from a fresh staging directory to isolate it from the L4 experiment.

```bash
git clone https://github.com/WANGWC1996/2025ICDE-Interactive-Search-with-Reinforcement-Learning.git "$WORK/nyc/icde_source/author"
git -C "$WORK/nyc/icde_source/author" checkout --detach f0d85126d8e664a273ffb1b647891688cad7fe99
export IOD_ISRL_AUTHOR_REPO="$WORK/nyc/icde_source/author"
python -B stage.py iq "$WORK/iq-t4"
(cd "$WORK/iq-t4" && python -B sweep.py --full --with-isrl)
python -B "$WORK/nyc/replay.py" "$WORK/nyc-full" --full
```

### Provenance and limits

The [original IQ license](iq/LICENSE) and [upstream IOD license](iq/upstream/LICENSE) apply to their respective source modules. The comparison wrappers refer to external code, data and model releases under their respective terms. No external ICDE implementation, raw provider files, language-model weights, private notebook outputs or comparison PDFs are bundled here. The numerical IQ selector checkpoint is included. Local reconstruction produces a new source identity. Use a fresh output directory for any changed input or dependency. The original per-case results supplied with v15 remain the reference for the manuscript.
