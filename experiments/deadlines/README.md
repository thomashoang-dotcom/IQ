# How far does verification get by a deadline?

This replay takes all 36 entropy interviews from the 128-parcel NYC 2023 transfer catalog. Each recorded interview used one range response and 14 signed pairwise choices, without opening evidence. There are 18 paired weight seeds, each reused for a linear and a nonlinear simulated user. The two truth families share a catalog and the same interval of [0.5, 1.5] in the verifier. The near-optimality multiplier is 1.05.

The study compares two ways of propagating an exclusion and two orders of testing rows. Dominance prunes rows below the tested catalog vector. A ceiling can extend that vector coordinate by coordinate while maintaining the proof. Both use the same rival and witness procedures. The suffixes low and high indicate increasing mean benefit and its exact reverse. We ran one trial of each method per interview and rotated the order of the four methods by one place per interview. This study measures search progress given fixed answers. It cannot compare the quality or cost of acquisition policies.

## Reproduce

Keep the sibling transfer, cert23 and v14 directories. Use the package CPU environment and enable Python assertions. Run these commands from this directory.

    python -B check.py measured
    python -B run.py fresh
    python -B check.py fresh

The first command checks recorded states without solving the LPs. The second runs a synthetic parity preflight, performs the experiment and regenerates the tables. Replace fresh with an absolute destination if desired. After interruption, repeat the second command to continue from completed interview records. To rebuild the reports alone after interruption, use the following command.

    python -B check.py fresh --write

The reference process used a single serial worker with one numerical thread and affinity to CPUs 4 and 5 on a shared Linux host. The program defaults to this pair where available, or the first two accessible CPUs elsewhere. On Linux, a different list can be specified with the --cpus option. Resume checks the original source, environment and input identities. Each resumed measurement batch records its actual fresh setup. The package reference run had one setup.

## Time and state

The frozen checkpoints in design.json are 25, 50, 100 and 200 ms. The warm clock starts at entry to search.run with the catalog, comparison history, range mask and traversal order resident. Its first pass comprises the maximin-rival scan followed by the joint-rival scan. The timer includes proposal LPs, witness search, immediate integer checks, state updates and instrumentation. Completion includes the conversion to output ID lists. Instrumentation inserts a timestamp after each completed pivot attempt in a private in-memory copy of the archived function, then copies both masks. Failed attempts also take time. The table uses the last completed state at or before each deadline. It does not interrupt a running LP, and it makes no hard real-time service guarantee. Remaining rows without a witness are unresolved.

We timed construction of the catalog cache and exact range pass separately after synthetic solver warm-up. The cold-catalog columns add the same observed catalog setup to each resident search. They are calculated for a request that must pay this setup once. Until the entire range pass completes, this accounting retains all rows with zero witnesses. Excluded costs are process and library start, disk I/O, interview and learning time, ordering the rows, subsequent refinement, independent audit and evaluation. Times describe the measured shared host. One observation per method and interview does not establish a general speed ratio.

## Audit and interpretation

- The measured directory contains environment.json, a compressed setup ledger and one compressed file per interview. Each file stores both masks at every attempt, elapsed seconds, pivot, stage, proof cursor, proof objects and completion statistics. The historical search field method=box indicates that downward propagation is enabled in both methods. The enclosing arm key distinguishes the catalog pivot from the expanded ceiling.
- The checker verifies the exact range mask and replays every update with independent integer bounds. It checks traversal order, signed answers, all prefix IDs, proof validity, final masks and simulated target retention. It compares each available sibling cert23 first-pass proof sequence and test count. An identical sequence with the same checked range mask determines the same prefix IDs. Times remain observations. They are never copied from cert23.
- The states.csv table records each arm, interview, setup accounting and deadline, including completion. It carries retained, witnessed and unresolved counts, precision, recall, misses, returned fraction and additive slack. The evaluator alone uses the simulated utility scores. A true target has gap at most 1e-12. All reported cases passed the coverage check.
- The summary.csv table contains unweighted interview means, median first-pass times, number finished, number with no unresolved rows and number fully covering the true targets. The pooled rows describe 36 interviews with 18 paired weight seeds.
- The paired.csv table compares ceilings to dominance within traversal, truth, deadline and setup scope. The fewer, equal and more columns count signed differences from unrounded values. Time differences are in milliseconds. Only separate linear and nonlinear rows summarize additive slack. They count eligible and jointly covered pairs and compare unrounded values at tolerance 1e-12. Setup is a common cost within each paired trial.

## Recorded results

These figures describe one shared-host run. Warm states started with 63 retained rows, the exact range result. At 200 ms the ceiling search in increasing order retained the fewest rows on average. Decreasing order had found more witnesses by then. Every simulated target remained at all checkpoints. Each arm resolved 16 of 36 interviews before further refinement, with 16.19 rows retained and 14.64 witnessed on average across all 36 at first-pass completion.

| Method | Order of mean benefit | Mean retained at 200 ms | Mean witnessed at 200 ms | Median warm finish (ms) | Median cold-catalog finish (ms) |
|---|---|---:|---:|---:|---:|
| Dominance | Increasing | 46.14 | 1.86 | 804 | 1,144 |
| Ceiling | Increasing | 43.72 | 1.81 | 834 | 1,174 |
| Dominance | Decreasing | 50.47 | 9.92 | 751 | 1,091 |
| Ceiling | Decreasing | 48.03 | 9.75 | 695 | 1,035 |

The observed catalog setup took 340.23 ms, including 9.91 ms for the cache and 330.32 ms for range processing. All cold-catalog checkpoints consequently kept all 128 rows. Timed replays on another host can yield quite different counts at the same deadlines. The object-sequence checks use the packaged solver versions to compare deterministic first-pass decisions.
