# IQ v23 reproducibility checks

Open **comparisons.html** locally to browse the five archived benchmark studies. It links to the case tables in **archived/data/**. See **archived/README.md** for the protocols, eligibility rules and extraction instructions. Each method keeps its own budget, output semantics and timing boundaries. The exposed alpha comparisons require both sets to cover all targets. IQ charges one range reply and up to fourteen pairwise choices. Some experiments also supply volunteered evidence.

## What the checks establish

- **Table 1.** The paired filter control removes the reply inequalities while holding the fitted guide and candidate mask fixed. See archived/data/cuts_15.csv. This differs from comparison with a range-only filter. Among 99 eligible cases both methods covered all targets. Enforcing the replies shortened 91 lists and removed 2,887 row occurrences. The remaining 54 serial cases used imputation.
- **Table 4.** verify_selector_v22.py checks the 36 paired session records per policy and counts each session once even when policies share a history. The script checks archived accounting. The version in its filename identifies the original audit.
- **Table 5.** results.csv and totals.txt report the final-question experiment. The six v22 simulations are labeled pilot. The 30 additional simulations use 15 more seeds. All 36 use the same 128-row, four-attribute NYC 2023 catalog. The two utility families use paired weight draws, with 31 distinct prefixes overall. DESIGN.md describes the fixed comparison. The first 13 binary answers are held fixed. Each candidate pair is tested under both possible answers, allowing one error in the full history.
- **Section 7.9.** check_language.py checks the paired neutral-message experiment and its volunteered control against previously recorded outputs. No language model runs here.

The parent directory is the repository root. The [v21 snapshot](https://github.com/thomashoang-dotcom/IQ/commit/d8f4946dc2f13a0d0fda535941d938cdbc33e925) supplies the unchanged solver, catalog, policies and simulation histories. The new proofs and comparison tables are under v23/. See [source attribution and rights](../NOTICE.md) for the underlying catalogs, software and historical protocols. The root SHA256SUMS covers the complete release. The local SHA256SUMS covers v23/ alone.

## Quick checks

From the **repository root**, use Python 3.10 or newer with assertions enabled. Both commands use the standard library and run offline.

~~~bash
python -B tools/check_artifact.py
python -B v23/check.py
~~~

To run any of the following commands by hand, switch to the v23 directory first.

~~~bash
cd v23
~~~

summary.py reconstructs the screening decisions from the prefix witnesses, then audits the choices against the exhaustive child records. To see a single pool, run the following command.

~~~bash
python3 -B witness_screen.py case0
~~~

Each case directory has a prefix, 32 candidate pairs in pairs.csv and two children per pair. The a and b suffixes denote the two directions. JSON files contain verifier inputs and gzip files contain proof ledgers. Five row occurrences initially had an unresolved membership decision. In the separate follow-up, a witness from a different ledger resolved one of them. Four remain open. None changes the certified pool optimum or the win and tie counts. A win requires strict improvement over the comparator's lower bound. A tie requires its upper bound to match the certified optimum.

The exhaustive and screened searches agree in every pool. The latter would test 117 of 1,152 pairs, using 41,646 of 323,116 candidate linear programs after 6,797 common prefix programs. Both approaches use the same solver. The recorded experiment solved every pair to validate the stopping rule. The counts omit screening time and cannot establish an elapsed-time speedup. Process CPU times in cpu_ns.json cover checked solver calls during generation on a shared AMD EPYC 9V74 host. Replay times are excluded.

## Replay all 2,340 proof ledgers

The reference run used Linux with fork, CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and threadpoolctl 3.6.0. Use a clean environment with those packages and no optional graph libraries, so the connected-component fallback matches the original run. The experiments require no GPU. A numerical solver or linear algebra library change can alter the reconstructed candidate order. Leave assertions enabled to catch differences.

~~~bash
set -e
for i in $(seq 0 35)
do
    python3 -B last_question.py .. "case$i" --case "$i" --workers 1
done
~~~

The default command reconstructs the state, checks the question pool and policy scores, and replays each proof with the stored inputs. It checks both direction sizes, work counts and bounds against pairs.csv. No study files are overwritten.

## Optional regeneration from the archived prefixes

Use a new directory for this slower step. It resolves both directions afresh, then replays the resulting proofs. The final three fields of each results.csv record are CPU times that will vary. totals.txt omits these fields.

~~~bash
set -e
mkdir -p ../runs/v23-fresh
cp last_question.py summary.py witness_screen.py enclose.py audit_unresolved.py ../runs/v23-fresh/
for i in $(seq 0 35)
do
    python3 -B ../runs/v23-fresh/last_question.py .. "../runs/v23-fresh/case$i" --case "$i" --run
    python3 -B ../runs/v23-fresh/last_question.py .. "../runs/v23-fresh/case$i" --case "$i"
done
python3 -B ../runs/v23-fresh/summary.py > ../runs/v23-fresh/results.csv 2> ../runs/v23-fresh/totals.txt
diff -u totals.txt ../runs/v23-fresh/totals.txt
~~~
