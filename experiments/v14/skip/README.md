# Verified prechecks for possible membership

These two retrospective experiments time fresh proposal search and proof checking on stored interviews. They do not rerun interview policies. Every selected interview has one answer giving the power range [0.5, 1.5] and fourteen strict pairwise answers. Only the L4 sessions include volunteered statements. A precheck can skip exclusion work once every row is certified possible. An inconclusive search requires a fallback. The measurement scripts stop with a nonzero exit code on such a case so that it cannot become a recorded success.

## Reproduction

Run from this folder on 64-bit Linux with Python and NumPy. The reference machine used Python 3.12.16 and NumPy 2.3.5 on x86-64. No downloads, solver or GPU are needed. For the largest case, allow at least 2 GiB RAM. Regeneration can differ with numerical libraries. A digest mismatch aborts the run.

```sh
# Fast checks, including the first L4 instance
python3 -B verify.py --small

# Regenerate all three catalog proofs in both modes and verify all nine stored L4 profiles
python3 -B verify.py

# Repeat both timed experiments into a new directory
python3 -B skip.py --output rerun
python3 -B large.py --output rerun
```

To time a single small L4 input use `python3 -B large.py --small --repeats 1 --output smoke`. For an existing directory of restored matrices, add `--cached-matrices DIRECTORY` to the large experiment. Each filename must be the corresponding case identifier followed by `.npy`. The code checks every numerical digest in either mode. The saved run used an existing cache. The offline verifier was also run successfully without the cache.

`SHA256SUMS` covers code, inputs and measured records. The verifier checks file integrity, recomputes proofs, tests negative controls and matches counts and median timings to recorded trials. Negative controls include a singular matrix, an invalid residual, cyclic choices, an over-budget history, added advice, uniform masses under a strict mass order, incorrect powers, and reversed choices.

## Reading the measurements

Both studies used a single BLAS thread on a shared Intel Xeon Platinum 8573C host. The clock is elapsed time from Python's perf_counter_ns. Construction or loading of the immutable catalog, hashing, interview acquisition, empirical scoring, ranking and file output are excluded. Timing includes checking eligibility or constraints and creating an all-true Boolean output mask. The small-catalog experiment preloads each catalog by content digest. The L4 experiment accesses a prevalidated matrix in memory. These are local operator costs on known histories. The search settings were developed on these cases. The measurements support neither a cross-machine speedup nor a population hit rate.

- `results/medians.csv` summarizes five warm batches, with rotating arm order. Each batch starts with an empty cache and visits all 21 sessions grouped by catalog. Fresh means 21 builds and reuse means 3 builds. Per-interview cost is the median of batch time divided by 21. Search and verification are per build. Columns are separate medians and need not sum. Rank costs 50.86 and 6.97 ms per interview for fresh and reuse. The stronger cutoff condition costs 123.06 and 17.41 ms. Peak process RSS was 36,524 KiB. See `batches.csv`, `trials.csv` and `certificates.csv` for detail.
- `results/large_medians.csv` gives medians of three fresh runs per case after one warm-up. The median of nine total-time medians is 0.758 s, with range 0.042 to 3.156 s. Peak process RSS was 1,229,488 KiB across the nine cases. See `large_trials.csv` for exact rational margin components and `large_profiles.json` for freshly discovered witnesses. The separately archived profiles in older proofs can have different margins.
- The archived simulator's targets and timings in `data/archived_outputs.json` and `data/l4_operator.csv` serve only as provenance. Neither proposal nor checker reads the hidden target counts. The simulator's empirical targets differ conceptually from the union of possible targets. One compatible utility can certify all rows possible even when few rows qualify under the simulator.

## Small catalogs

Each of three 128 by 500 catalogs is shared by seven sessions. These are three independent units of reuse, with no inference from 21 independent catalog draws. The test checks the neutral opening, range, absence of volunteered facts, and strict acyclic comparisons. At unit powers write Z for the features and 1 for the vector of ones. The rank condition requests a full-row-rank Z and b strictly positive with Zb = 1. Consequently small perturbations in every score direction are achievable by positive masses, including strict rankings extending the choices with all scores within a factor 1.05. The cutoff condition seeks a positive lift B of G = 11ᵀ + I/20. This stronger condition also allows varying the qualifying prefix within a ranking. Normalizing masses preserves both order and relative membership.

The numerical proposal uses averaged alternating reflections with R = Zᵀ(ZZᵀ)⁻¹ and target M equal to 1 or G. Start with y = RM, take a = max(y, 0.0005) entrywise, z = 2a − y and h = z + R(M − Zz). Accept h for checking when its minimum exceeds 0.00035, otherwise update y by h − a for at most 256 steps. See Bauschke, Combettes and Luke (2004), [Finding best approximation pairs relative to two closed convex sets in Hilbert spaces](https://doi.org/10.1016/j.jat.2004.02.006), for the projection method. Acceptance depends entirely on the following residual checks.

Round h and R to grids of spacing 2⁻³⁴ and 2⁻²⁹, respectively. Enclose Z by adjacent multiples of 2⁻²⁷, choosing endpoint signs separately in each product bound. Fixed-width integer products require a checked bound on column absolute sums. Residual norms and comparisons then use arbitrary precision integers and rationals. All matrix norms here are maximum absolute row sums.

- Rank mode bounds η = ‖ZR − I‖ below 1. Correct b to b + R(ZR)⁻¹(1 − Zb). A correction bound of ‖R‖ ‖1 − Zb‖ / (1 − η) strictly below the smallest b entry certifies positivity.
- Cutoff mode bounds η = 40 ‖ZB − G‖ below 1, using ‖G⁻¹‖ < 40. Correct B to B(I + G⁻¹(ZB − G))⁻¹. A correction bound of ‖B‖ η / (1 − η) strictly below the smallest entry certifies positivity.

## L4 discovery and verification

Each of nine sessions specifies two weight orders and two or three directions of curvature. Search fixes the named powers to 0.5 or 1.5 accordingly. Unspecified powers start at 1 and fall back to 0.5 after 64 unsuccessful passes. Only the two independent-feature catalogs needed that fallback. Each attempt starts at uniform mass. A pass projects onto violated comparison and order halfspaces, then adjusts for the current highest and lowest score if their spread is too large. Negative weights are clamped to zero and masses renormalized. All proposal tolerances and loop limits are in `large.py`.

The checker normalizes integer masses rounded at scale 10¹². It verifies range, directions, orders and signed comparisons. For Q = 2²² the square-root interval follows from the exact test r² ≤ floor(Q²x) < (r+1)². The power 3/2 uses the outward product of the intervals for x and its square root. The checker bounds 64-bit dot products before use. It requires 21 times the lowest lower score to exceed 20 times the highest upper score. Across the nine witnesses the certified lower bounds exceed 0.00001900 for ordered mass differences, 0.00001048 for comparison differences and 0.00001130 for 1.05 times the minimum score minus the maximum. The witnesses apply to those histories only.

## Sources

The small fixture stores original little-endian binary64 feature matrices and accepted histories. The L4 fixture stores transcripts, seeds and numerical digests with two licensed generation routines in `generate.py`. Input checking compares the contiguous binary64 matrix bytes against the original SHA-256. The original notebooks and run archives were inspected separately and are unnecessary for these commands.

| Source | SHA-256 |
|---|---|
| IQ_AMPLe_Three_Experiments_Colab (1)(2).ipynb | 86266c794af0a56d1bab7c0fe5a12a951c825a2f3a1840bc40e59a23ba612532 |
| iq_ample_v1_full_all_results (1)(1).zip | 9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3 |
| IOD_New_System_Complete_Updated_v4(4).ipynb | d335627ed546c25f2c7b59df81e8c82ed94e14dd6116140f4ae4d879ffa9d149 |
| iod_complete_updated_v4_results.zip | 404f8f8731f2812955e00c04dab6c7577d7de355f5337e922b603c741f56884e |
