# Verification records for IQ v20

The [self-contained notebook](../notebooks/IQ_v20_Reproduction.ipynb) ran headlessly on Linux with Python 3.12.16. These records describe local CPU runs. Google Colab remains untested for this release.

| Mode | Scope | Recorded result |
| --- | --- | --- |
| Report | Check the archive, display stored results and export them without running a scientific stage | [Export digest](origins.json) |
| Smoke | Synthetic preflight, seven v15 checks, the v17 consistency guard, v18 public interface and the v19 full-interview construction plus the v20 mistake-size study | [12 stages](smoke/job/complete.json) in 25.81 s |
| Verify | Seven earlier checks, seven v15 checks, six v16 studies, five v17 studies, five v18 studies, six v19 studies and six v20 studies | [42 stages](verify/job/complete.json) in 113.10 s |
| New | Repeat all six v20 studies from the embedded archive, including fresh solver and report measurements | [6 stages](new/job/complete.json) in 355.19 s |

The times measure the experiment runner on the [recorded host](verify/job/runtime.json). Checks can run in parallel, so individual stage times overlap. Notebook unpacking, display and export add time outside the runner. A repeat smoke run checked the completed files before reuse.

Each of the four exports contained byte-identical copies of all 264 reference CSV files and the reference PNG. We also checked the exported reference Markdown and JSON files. The [input and export digests](origins.json) identify the artifacts. The experiment ZIP embedded in the notebook and each exported results ZIP have different contents.

## Inspect a check

Open the [report experiment receipt](verify/job/_checks/v20-bridge.json) to find the study directory, command, elapsed time and log digest. Open its named file in [the log directory](verify/job/_logs/) to inspect the result. Match the records to the [study guide](../experiments/v20/bridge/README.md) and the [evidence map](../docs/REPRODUCIBILITY.md). The saved job directories preserve the runner's evidence, including files omitted by the portable exporter.

The six v20 studies ran through their individual [CPU drivers](../experiments/v20/). The notebook checks replay that evidence and validate earlier results. The measurement modes invoke separate, more expensive runs. Proof replay can check the mathematical decisions and recompute summaries. It cannot independently certify measured wall times. The release reuses earlier GPU and language-model records and frozen policies.

## Compare the independent run

The paper uses the reference measurements. The [new run](new/job/v20-bridge/summary.csv) reproduced the four-feature report counts. Shared and separate protected totals were 5.151 and 9.286 seconds in Dallas and 3.107 and 6.317 seconds in Denver. The [six-feature cache run](new/job/v20-cache/summary.csv) estimated 27, 43 and 20 batches for London, Dallas and Denver. This variability illustrates why the paper treats payback as an extrapolation.

## Repeat locally

Run from the repository root with the [specified dependencies](../requirements.txt) and Python assertions enabled. Keep new outputs separate from this evidence directory.

~~~bash
python -B tools/check_artifact.py
python -B -m unittest discover -s tests -v
python -B tools/run_notebook.py notebooks/IQ_v20_Reproduction.ipynb --work runs/notebook --mode verify --label review
~~~

Use the same mode, label, storage location and runtime to resume. Choose a fresh label to repeat the work independently. If a stage fails, inspect its log in the job's `_logs` directory. Keep the supplied `.gitattributes` file to preserve bytes across Windows checkouts.
