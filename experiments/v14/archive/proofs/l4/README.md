# Original nonlinear L4 study

The CSV describes nine saved IQ runs, one per catalog. The four IOD budgets use the same IQ output within a catalog. No additional trial is counted. The source notebook is `IOD_New_System_Complete_Updated_v4(4).ipynb` and the archive is `iod_complete_updated_v4_results.zip`.

## Checking saved counters

Run with Python 3 and the notebook and archive in the same folder.

    python read_counters.py /path/to/records /path/to/l4_operator.csv

The reader checks the notebook's embedded Python source digest against the recorded configuration, the per-case recovery digests, and the overlap of `new_state.json` with the two summary CSVs. It does not execute notebook code. The source digest for this run is `bdc13f5c275c2eb53fa8f10d2df26bba2bd5885e28ae4c3590b18dd058709db9`.

- Each candidate is counted on entry to the expensive loop. The counter does not require completion of all four anchor tests. An anchor attempt is counted before the cheap bound and before any remaining-time check for a weight LP. The LP count includes the initial feasibility LP. The coupled bound may use existing dual multipliers.
- The 89,549 records marked retained_unchecked never entered this candidate loop. All rows face the range envelope. A separate cheap simplex scan is possible if time remains. No per-row count for this scan is inferred.
- The time limit of 15 seconds applies to the filter. It is checked at particular steps. An observed elapsed duration can slightly exceed 15 seconds. The time_exhausted flag comes directly from the filter. The candidate limit is 64 and the anchor limit is four. The optional grid proposal is disabled above 64 attributes. The coupled check still ran for the first eight candidates.
- The counts do not establish that every retained row is possible for a compatible utility. Explicit mathematical witnesses can establish that claim independently of the original filter.
- The two mass orders and either two or three directions of curvature were volunteered at zero charged cost. Each session additionally uses one range response and fourteen pairwise answers. The archived policy saw the opening as input.

## Checking the original visible inputs

The ZIP contains per-case manifests and the rows used in questions. It omits the complete numerical matrices. The optional command below restores only the observed input matrices and the original comparison records for proof checking. It generates no hidden preferences, new interviews, task outputs or timing measurements.

    python restore_inputs.py /path/to/records /path/to/empty/cache

Allow about 1.6 GB of disk space. The input restoration script uses the notebook's two numerical generation functions, copied verbatim under the included license. It checks those functions against the embedded source without executing any notebook cells. The archived study used NumPy 2.4.6. The restoration check used NumPy 2.3.5 on x86-64. Floating-point library differences can cause mismatches on other machines. A fresh matrix is accepted only when the contiguous little-endian float64 bytes, excluding the .npy header, match all three SHA-256 values for numerical input, text-extracted input and recovery. All nine matrices passed. Each manifest supplies its own catalog seed, distinct from the outer trial seed of 42.

Sidecar JSON files contain the exact recorded opening, range, and responses. Indices start at zero. Each order is [more important, less important]. Each curvature pair records the attribute and the reported direction. In each transcript entry, answer +1 selects i and −1 selects j. The wins list orders each choice as [winner, loser]. A compatible strict witness also satisfies the implementation's weak comparisons. The restored files contain no hidden preference coefficients.

## Standalone proof of possible membership

From this folder run the following commands using an empty cache with about 1.6 GB of space.

    python materialize_local.py /tmp/iq-proof-cache
    python verify_l4.py /tmp/iq-proof-cache

The first command reads the nine small files in `recorded/` and uses the same two licensed generation functions with the archived settings (mixed distribution, 64 rows per block). The matrix and sidecar digests must match. The second command checks one witness in `witnesses/` per case. The optional source checks above also validate every sidecar against the author's input and comparison records when followed by `verify_l4.py`.

Each witness uses the integer coefficients divided by their sum and the listed twice-power values divided by two. One way to find a proposal is to fix powers matching the named directions, start near uniform mass and correct violated choice and mass inequalities. A regularized least-squares fit to a constant score subject to those inequalities can further reduce the score spread. These suggestions motivate the proof search only. The proof checker requires no solver or hidden utility.

The checker encloses scores using integer bounds on the grid with denominator Q = 2^22. For a square root it checks r² ≤ floor(Q² x) < (r+1)² exactly and takes [r,r+1] in grid units. For power 3/2 it multiplies the intervals for x and its square root, rounding outwards. It checks a worst-case 64-bit sum bound before nonnegative integer dot products. All subsequent comparisons use Python integers. The minimum mass-order and signed-choice margins must each exceed 4/100000. The lower bound on 1.05 times the minimum score minus the maximum score must exceed 2/1000. The output CSV provides numerators and denominators. Divide the mass-order numerator by `terms`, the sum of the coefficients.

A passing witness respects the validated statements about the named attributes. The opening gives no ranking of all remaining attributes. Under these inputs, every observed row is possible for at least one compatible utility. This does not imply that the simulator's own utility makes every row qualify or that every conceivable interview on the same catalog would have the same outcome.
