# IQ v18 · Scientific companion

Thomas Hoang · Interactive Inference Loop Engineering Query for Multi-Dimensional Preference Learning

This archive contains the normalized catalogs, simulated histories, frozen selector, recorded proof objects, measurement logs, paired case tables and code used for v18. All new studies run locally on CPU. The paper and LaTeX source are separate. The notebook embeds this ZIP byte for byte. It can run without uploading this ZIP.

## Starting from a clean environment

Use Linux with Python 3.12, normal assertions, at least two logical CPUs for the parallel studies, and a separate writable output directory. The reference environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, threadpoolctl 3.6.0 and Matplotlib 3.10.8. The latter is for figure regeneration. With compatible dependencies already present, omit the installation step. Use the unmodified release as the working directory.

    python -m pip install -r requirements.txt
    python -B run.py smoke --output ../iq-smoke
    python -B run.py verify --output ../iq-verify
    python -B run.py new --output ../iq-v18-measurements
    python -B run.py prior --output ../iq-v17-measurements
    python -B run.py v16 --output ../iq-v16-measurements
    python -B run.py fresh --output ../iq-replicate
    python -B run.py legacy --output ../iq-legacy

Each command is independent. The notebook's **report** mode shows saved tables and exports them without solving new queries. **Smoke** runs a small synthetic preflight and checks the range interface and v15 summaries. **Verify** checks the new and inherited evidence, including a replay of the controlled refinement grids. **New** measures the five v18 studies. **Prior** measures v17, and **v16** repeats the six v16 studies, including full branch refinement on fixed profiles. **Fresh** repeats the v15 CPU experiments, including fresh interactions for the frozen 2023 design. **Legacy** reruns the earlier CPU experiments. Keep the same mode, environment and destination to resume when possible. Choose a new destination for independent repetitions. Module-specific READMEs provide commands for single studies. Inspect the logs and complete.json for the actual run. Runtime ordering and measured deadlines can vary on another host.

## Which records support the paper?

| Question | Evidence | What is counted |
|---|---|---|
| Can certificates transfer at scale? | [v18/scale](v18/scale) | Shared and separate correction branches on NYC and London, prefix and final checks |
| How often do close pairs matter? | [v18/close](v18/close) | First close response, abstention and no opportunity, ordinary and protected sets |
| What does the public interface guarantee? | [v18/interface](v18/interface) | Nonlinear witnesses, verified fallback and comparison with the full search |
| What if the interval is wrong? | [v18/interval](v18/interval) | Narrowing and repairing proofs, lower bounds on losses |
| Which reporting costs matter? | [v18/reports](v18/reports) | Six strategies on three cities, six trials, two visits |
| What if the transcript is inconsistent? | [v17/guard](v17/guard) | Filter regressions, integer contradictions, threshold audit, union replay |
| Does a witness-aware tree beat IQ? | [v17/groups](v17/groups) | Four methods, development inputs and 20 evaluation histories in two cities |
| Can changed requests reuse a mask? | [v17/cache](v17/cache) | Three London catalogs and six rotated trials per sequence |
| What does one-error correction cost? | [v17/branches](v17/branches) | 53 distinct inputs, four methods, three repetitions, deadline snapshots |
| What if later questions change? | [v17/adaptive](v17/adaptive) | 36 buyers, three selectors and three conditions, with a separate follow-up |
| How are equal scores and boundary cases handled? | v16/core | Replay and regression on 28 catalogs, ordering on 36 distinct inputs |
| How does a fixed tree compare? | v16/tree | Matched NYC trials, leaf-size study and 2023 pilot |
| Does fitting change acquisition? | v16/selector | 216 sessions, including nonconvergent fits |
| Does personalized reporting pay for filtering? | v16/downstream | London, repeat buyers and changed intervals |
| Can a certificate survive one reversal? | v16/robust | 206 distinct inputs plus multiplier sensitivity on 88 |
| What changes after refinement? | v16/refined | All one-answer corrections for 60 sessions |
| Why do 690 homes remain? | v14/nyc/proof, nycorders/development | One exploratory NYC 2024 history, kept separate |
| Which homes remain possible for the other six buyers? | v14/nyc/metrics/paired.csv and nycorders/measured | Six cases on five different histories, one common catalog |
| How well can ordinary dominance do? | frontier.py, frontier.csv, nycorders/measured/summary.csv | Maximal distinct excluded vectors, proof actions, attempts and time |
| What changes with ordering? | orders/measured, figures | 54 rental interviews on 27 matrices, four arms and three trials. The plot uses the representative prefix at each checkpoint |
| Does the shorter list pay? | costgate/results | Three unique 15,000-row London inputs, two simulated users each. Nine invocations per method and plan |
| Do questions transfer? | transfer/design.json, cases, summary.csv and paired_alpha.csv under transfer | 18 new paired weights on the disjoint 128-row NYC 2023 sample. Point and empirical outputs only |
| Are the answers exact? | cert23/measured/operations.csv, summary.csv, paired_alpha.csv and record files | Four methods per interview with separate witness and exclusion checks. Distinct-history counts use one copy of each of 82 histories |
| How does the first search progress? | deadlines/measured | 36 entropy sessions with 144 timed arms. Deadlines replay the supplied histories, regardless of refitting, to hold questions fixed |
| What if filtering cannot help? | v14/skip, v14/boxes and v14/archive/proofs | Complete and partial order evidence, verified grids and controlled partitions |
| How do earlier baselines compare? | v14/archive, v14/acquisition and v14/batch | Earlier hardware-specific protocols and case-level comparisons, plus the earlier CPU replays |

In each study the question budget is one range response plus at most 14 comparisons. Additional volunteered evidence is recorded only where applicable. An empirical union or a numerical outer estimate is different from a verified set. An exact set of all items possible under the answers may include many homes that the particular simulated buyer would reject. Coverage of the true targets is a simulation check, insufficient by itself to prove exactness.

For additive slack, compare two methods on their shared complete cases in the same protocol, dataset and truth family. Always read eligible and jointly covered counts. Differences within 1e-12 are ties. A missed target makes that case ineligible for a slack value. Times use separate scopes. The small transfer sample, reused matrices and adaptive selections limit generalization. The CPU checks do not entail rerunning older accelerator training or Qwen inference.

## Dependencies and redistribution

SHA256SUMS identifies the delivered files. Inspect source-specific records for the original archive digests. The companion contains derived tables and frozen inputs sufficient for the new tests. It omits raw provider files, full historical cloud notebook and GPU archives, model weights for Qwen, and private credentials. Additional extraction scripts are optional provenance checks requiring the original owner archives. The principal notebook and new experiments do not require these inputs. Distribution rights for any future public artifact must be assessed separately. See v14/README.md and the nested license files. Section numbers in inherited notes refer to the earlier version.
