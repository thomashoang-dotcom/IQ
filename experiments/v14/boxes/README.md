# Interval refinement on manufactured inputs

Run `python boxes.py --output rerun` from this directory with Python 3.10 or later, NumPy and SciPy. Keep Python assertions enabled. The reference run used the versions in `results/environment.json`. This directory contains no private dataset and requires no download.

These tests evaluate a mathematical subroutine on rational examples. They have no hidden user, learned policy or measured end-to-end interview. They produce residual bounds for a single candidate, so empirical precision, recall and evaluated additive slack are inapplicable.

## Test protocol

Each catalog has two attributes, a power interval from 1/2 to 3/2 in each dimension and multiplier c = 21/20. For k equal intervals per attribute, solve all k² endpoint LPs of the finite LP corollary. Each LP assigns nonnegative masses summing to one across the two endpoints of each of the two coordinates. It minimizes the largest residual over all competitors and the signed comparison constraints.

- **six_ties** uses A = (1,0), B = (0,1), C = (1/2,1/2), D = (1/2,0), E = (0,1/2) and x = (9/10,1/25). The three tie replies A ~ B, B ~ C and D ~ E impose six weak inequalities. They force equal weights and both powers to be one. Consequently the candidate scores .47 against .5 and must be excluded.
- **three_keep** uses A, B and x = (13/20,13/20) with A preferred to B. At equal half powers and weights (.55,.45) the candidate is best and the comparison is strict.
- **three_drop** uses A, B and x = (4/25,4/25) with the same single reply. The best utility is at least .5 and c times the candidate utility is at most .42.
- **moving_candidate** uses the three ties with x = (4/5,16/105 − t²/20) and t = 1/(2k). This changes the candidate with the grid. It tests the sharpness proposition, not convergence on a fixed input.

The first test uses k = 1, 2, 4, 8, 16, 32. The three-row controls use 1, 2, 4, 8. The last family uses 1, 3, 5, 9, 17.

## Why the decisions are certified

Let A be the matrix with one row per residual and one column per coordinate endpoint. For any two simplex vectors u and v, the minimum of uᵀA over columns is a lower bound on the finite LP value. The largest entry of Av is an upper bound. SciPy HiGHS dual simplex proposes both vectors. Negative entries are clipped, masses are rounded to integers and each vector is normalized by its own positive sum. For x and p rational, the checker encloses 2⁸⁰ xᵖ by comparing integer powers. It evaluates both bounds by integer arithmetic and rational division. These bounds remain valid without trusting a solver termination threshold. Minimum lower and minimum upper bounds across boxes enclose the finite optimum R.

We use the rational lower bound on e from its series through order 10. This gives a conservative upper bound on δ = 2/(e² k²). A positive R_lower − δ_upper certifies exclusion. A negative R_upper + c δ_upper certifies a compatible pure profile. Every other case is retained as unresolved. The script makes all decisions before conversion to display numbers. CSV entries are nearest floating-point representations, not outward intervals for reuse in another proof. Rerun the script to check the exact rational inequalities.

## Additional check for the moving candidate

The middle interval has endpoints 1−t and 1+t. At equal weights each coordinate uses the mixture

    f(z) = (2^(−t) z^(1−t) + z^(1+t)) / (2^(−t) + 1).

Then f(1/2) = 1/2. The script verifies c times the sum of the candidate's transformed values exceeds one using outward bounds. Thus all ties and membership hold, and a tie forces the largest residual to be nonnegative. Both the endpoint optimum R and the relaxed optimum are exactly zero on these grids.

For one power per attribute, let r be the maximum residual and write s_j = w_j 2^(−p_j). The first tie implies |w_j−1/2| ≤ r/2. The next two imply |s₁+s₂−1/2| ≤ 3r/2 and |s₁−s₂| ≤ r. Hence |s_j−1/4| ≤ 5r/4 and |s_j−w_j/2| ≤ 3r/2. For z in [0,1] viewed as a function of 2^(−p), the absolute derivative of z^p is at most 2^(3/2) 2/(e log 2) < 4 over the allowed powers. Moving both powers to one changes the candidate utility by at most 12r. Restoring equal weights changes it by at most r/2. Since the best score is at least 1/2, r ≥ c t²/40 − 12.5 c r. Consequently the optimum ρ satisfies

    c t² / 600 ≤ ρ ≤ c t² / 40.

The upper bound uses equal weights and unit powers. These bounds apply to the pure problem even when the generic finite LP check is inconclusive. The positive lower bound divided by the squared width is 0.0004375 for all five grids.

## Recorded outputs

- `results/grid.csv` gives the checked LP envelopes, conservative residual bounds and decisions. The six-row fixed example is first excluded at k = 8 among the tested powers of two. The analytic tie argument can resolve the relaxed problem even earlier. The numerical test pays for its general error allowance.
- `results/sharpness.csv` gives the separate explicit lower and upper bounds for the moving input and the exact zero optima for its two relaxations.
- `results/environment.json` lists platform, versions, threads, total grid LP count and cumulative time.

The timing includes power enclosures, LP construction and solution, and arithmetic checks. It excludes imports, one four-LP preflight, the separate moving-candidate proof, and file writes. The endpoint-value cache persists across tests, in the order listed above. One solver and numerical thread were requested on a shared host. These single-run times only diagnose the small test. They cannot be combined with the paper's online or GPU clocks.
