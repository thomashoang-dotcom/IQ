# Which groups can a database remove with one proof?

The fixed-tree and IQ experiments use the same compatible buyers, the same exclusions and continuous power checks, and the same final refinement. Every strategy must justify its surviving IDs. All buyers are simulated. The test profiles, catalog choices, development split and execution budgets appear in [PLAN.md](PLAN.md) and [EXTENSION.md](EXTENSION.md).

## Reproduce

Run these commands inside this directory, keeping the repository structure intact. The first command replays the release. The other two commands measure and verify an independent run. Use a previously unused output directory for each fresh measurement.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq17-groups
python -B run.py --verify --out /tmp/iq17-groups
~~~

Use Linux, Python 3.12 and the repository dependencies, with assertions enabled. No GPU, network service or raw provider file is needed. Measurement uses at most two processes pinned to the first two available logical CPUs, with one numerical thread per process. With one CPU the same work is serialized. The release was measured on a shared CPU. Optimization tie breaking, development choices and timings can change between runs.

## Catalogs and interview budgets

Each buyer supplies one power interval [0.5, 1.5] and 14 comparison answers, with no volunteered constraints. The score threshold uses the factor 21/20. Evaluation alone uses hidden utilities. Search sees a fixed sequence of comparisons. Only identical sequences of ordered pairs and recorded replies count as the same history.

| Cohort | Source and questions | Evaluation units |
| --- | --- | --- |
| NYC | The original 17,167 normalized 2024 sales with 5,426 range survivors. Seed 84031 is reserved for tuning. | Six simulated buyers, five distinct histories. |
| additional | Six new weight draws on that same catalog, each evaluated with unit and independent uniform powers. The filtered entropy selector uses 80 auxiliary iterations with template wording and connected components. | Twelve new simulated buyers. Eleven distinct histories contribute to timing. |
| London | 5,000 structured listings with 4,140 range survivors. Retain the first four coordinates of the six-feature matrix from seed 73137. These are affordability, bedrooms, capacity and rating. The report benchmark uses six features and a different task. | Development uses seed 38730 linear. Three separate weights with unit and nonlinear powers yield six buyers and four distinct test histories. |

For London the pair generator rejects pairs without a tradeoff. It draws disjoint pairs independently of the simulated utilities. The NYC expansion preserves the v16 filtered policy, uses learner seeds distinct from user seeds and stores interview stage times separately. No comparison uses a ranking model during verification.

## Matched execution

1. Each strategy fits up to 18 initial profiles from comparisons alone. At each of two common powers, 1 and 0.5, one simplex LP maximizes the minimum gap. Eight LPs minimize or maximize individual weights under a 0.00001 preference margin. We round to integer masses on a scale of 2²⁴ and check every choice and target using outward enclosures scaled by 2³². Every method credits all witnessed real rows immediately. A protected corner means some verified profile gives it at least the required fraction of the best actual score. That profile prevents pruning the node. A hypothetical corner never joins the interview, rivals or returned set.
2. The median tree halves the stable ordering on the widest coordinate. The threshold tree first tests each coordinate in feature order at its catalog maximum divided by 1.05² and partitions if possible. It then uses the same median rule. Each index is built on the range survivors before reading the answers. The threshold summarizes when a profile concentrated on one attribute with power 0.5 reaches the cutoff. It is a heuristic split, with actual exclusion requiring a checked proof.
3. Development trials select each tree's maximum leaf size among 8, 32 and 128 by the median of three rotated search times. The second NYC batch reuses the original tuning. Tree traversal visits the high child first, skips empty nodes and bypasses corner LPs with a witnessed descendant or protected corner. Overlapping groups can be removed outside the subtree on a successful proof. All arms next visit the remaining real candidates in decreasing order of mean benefit. Dominance removes the rows dominated by an excluded pivot. IQ also extends each coordinate of the pivot if the continuous bound permits.
4. Both NYC cohorts use the original single-rival pass followed by the complete skyline. London proceeds directly to its full skyline because the single rival left many undecided rows in a development trial. All arms use the same rivals on a given catalog, 17 proposal powers, proof admission and power subdivision. The independent replay reconstructs both tree layouts, every candidate in order, each witnessed profile and each coordinate proof. It checks IDs and final classifications against the actual features. Cross-arm agreement alone cannot establish correctness.

## Read the measurements

- [Tuning](measured/tuning.csv) supplies the held-out times. [History summaries](measured/summary.csv) and [totals](measured/totals.csv) count each distinct history once. The four test trials rotate every strategy through every position. Each elapsed-time column sums per-history medians, so separately summarized stages need not add up to the median total.
- The cached time includes initial LP generation, profile and corner checks, candidate LPs, immediate checking and refinement. The setup estimate adds separately timed catalog preparation and the selected tree build, as if starting anew per interview. It excludes development tuning. Both measures exclude fitting, prior interaction, file I/O, diagnostic mixed witnesses and independent replay. The additional NYC catalog and index setup are measured separately for each worker. Peak RSS is a worker high-water mark including co-resident structures. Tree bytes measure a single in-memory index.
- Timings are descriptive. Shared-host load changed during the experiments. A concurrent verification occupied one worker CPU briefly during the new NYC measurements, around history 961702-linear. [Leave-one-history-out sums](measured/sensitivity.csv) show sensitivity to each individual history. This is a descriptive diagnostic. Comparisons between timings from separate batches do not measure speedups.
- [Frozen trials](measured/frozen_probes.csv) count the original v16 tree probes blocked by the verified initial profiles on an unchanged traversal. These counts are separate from the new search times. [Counterexamples](measured/construction.csv) test the paper's rational construction. On that family the first threshold split alone isolates every excluded point. The fixed-tree theorem depends on the splitting rule.
- [Session-level quality](measured/quality.csv) counts the actual buyers. It records missed targets, witness status and how many simulated target labels differ with and without the 1e-12 numerical buffer. [Paired alpha](measured/paired_alpha.csv) compares only jointly covered outputs within each cohort and truth family at an absolute tie tolerance of 1e-12.
- Each cohort subdirectory contains the original trials and compressed proof ledgers. Independent replay checks the integer inequalities and the summaries. It cannot establish elapsed wall time by proof.

## Scope of the evidence

Every held-out history in these three batches was fully resolved. The bank admitted 90 initial profiles on the original NYC histories, 144 on the additional histories and 72 in London per method, with repetitions excluded. In two new NYC histories no proposed initial profile passed. This led the search to proceed without that shortcut. The strongest fallback result concerns the specific splitting rules and these measured catalog and profile combinations. A different index can change the ordering.

When constructing the catalogue-size guards for independent checks, the archived transfer module defaults to 128 rows. The v17 checker restores the actual input size (17,167 or 5,000) before replaying any index or row certificate. No archived source is rewritten.
