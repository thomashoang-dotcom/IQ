# NYC 2023 policy transfer

This experiment uses the 128 disjoint parcels originally stored as a held-out utility evaluation matrix in the 2024 NYC export. It now treats them as a separate search catalog. All users are simulated. The input retains the empirical midrank transform computed from 17,167 eligible 2024 parcels. Its four benefit coordinates measure sale affordability, gross floor area, land area and building recency. No parcel identifiers are needed. The task searches an earlier-year sample. It does not test forecasting. Its purpose is to test transfer of the same acquisition code and question budget to another catalog and new users. All 36 sessions use one matrix.

## Running the experiment

Use the package environment with NumPy, SciPy and threadpoolctl. Keep the sibling v14/acquisition folder. Run the following command in this folder to verify all recorded sessions, answers, predicted point memberships, IDs, metrics, paired denominators and summaries. The auditor independently recomputes true utilities with scalar powers and compensated summation. It checks every answer and target membership against that implementation.

    python -B report.py

Use a new destination to generate fresh sessions and rebuild the tables.

    python -B collect.py fresh --workers 2 --preflight-only
    python -B collect.py fresh --workers 2 --resume
    python -B report.py fresh --write
    python -B report.py fresh

The first command runs each selector on a separate synthetic case. A repeat of the second command checks existing session files and reruns missing or interrupted sessions from their frozen seeds. A changed input or environment requires a fresh destination. One worker can be substituted in both commands. The reference job used two concurrent workers sharing CPUs 0 and 1 on a shared Linux host (Intel Xeon Platinum 8573C) with one numerical thread each. Warm online wall-clock intervals cover fitting, adaptive selection, template wording, graph construction, scoring and the corresponding point or union output. They exclude setup, simulated reply wait, evaluation, output I/O, independent verification and summary writing. Do not compare these intervals to the published GPU runs or the separate verification-only times. No policy was retrained here. The frozen checkpoint records its original 48-episode schedule with 6, 12, 24 and 48 attributes. The four-attribute setting falls outside those dimensions. The template path used the connected-components community fallback. The graph context is assembled after selecting each pair.

The original NYC ZIP is optional. With the exact archived source, the following command checks the absence of shared parcel IDs and writes an independent copy of the input.

    python -B extract.py /path/to/nyc-results.zip copy.json

## Data and decision rules

The design in design.json was frozen before the run. Its SHA-256 is 3852ee78ca106281ebe28e7d22ba1849425dbd28225a03c8f35ff17b05237a78. The 18 PCG64 seeds generate simplex weights. Each weight vector is reused once under unit powers and once under independent uniform powers. All three arms learn one power per attribute in [0.5, 1.5] in both families. Each uses the same initial learner seed within a weight block, then follows its own adaptive path. The random selector takes one uniform draw from each proposed pool. Entropy maximizes the binary entropy of the eight fits' mean choice probability. REINFORCE uses the archived learned logits. The bounded proposer and fitting algorithm are unchanged.

The simulator supplies one range reply, then answers 14 distinct requested pairs in sequence. A score difference within 1e-12 gives a tie. There is no volunteered order evidence. The scorer defines a target by 1.05 times the true utility reaching the catalog maximum within 1e-12. The evaluator alone uses the oracle to measure outcomes, including 512 simulated probe vectors per seed (PCG64 seed 400000 plus the profile seed). For top-1 ties the lower row index wins.

- **cases/** stores one JSON and checksum per paired-arm session, including weights and powers, recorded replies, fit diagnostics, graph fallback, estimated scores, point and empirical IDs, regrets and stage times. The preflight is outside this set.
- **interviews.json** is a compact interchange file. Each entry has a case ID, seed, truth family, arm, ordered [first row, second row, choice] triples and evaluation-only true scores. Choice 1 means first, -1 second and 0 tie. Only features, range and comparison history may reach the verifier. The score array belongs to the evaluator.
- **metrics.csv** carries a row per output. The point set thresholds the fitted score. The empirical union combines the point fit and eight ensemble fits. Neither certifies coverage. The same trajectory's learner outcomes repeat across those two outputs. The independent proof stage is a separate experiment.
- **summary.csv** reports case means, total coverage and miss counts and median online times. The combined rows reuse each weight vector twice. The point failure count concerns 14 post-answer point optimizations per run. Ensemble failure counts cover 14 times eight fits, with a separate last-round count.
- **pairs.csv** and **paired_alpha.csv** contain all three ordered contrasts split by truth and output. Additive slack is the largest positive gap from the threshold among extra items. Both values are undefined if either member of a pair misses any target. Lower, tie and higher compare the left arm to the right on the jointly covered subset with absolute tolerance 1e-12. F1 differences include all eligible pairs. These descriptive results do not establish how real people would answer the same questions.
- **sensitivity.csv** adds a post-run uncertainty analysis for F1. PCG64 seed 523121 generates 20,000 samples of 18 weight blocks with replacement. Each block includes all arms and both truth families. The reported limits are unadjusted 2.5th and 97.5th percentiles of the mean paired F1 difference. Combined results give the two families equal weight within each block. The last two columns give the smallest and largest mean differences after deleting one block. All estimates are conditional on this one catalog, simulator and learner settings. They quantify sensitivity to the simulated profiles without accounting for market sampling or user behavior.
