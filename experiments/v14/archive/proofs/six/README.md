# A complete classification of one archived interview

From this folder run the following with Python 3 and normal assertions. The first command checks all mathematical objects using the standard library and the included data. The other two optionally compare the evidence with the original serial IQ–AMPLe archive. The independent check needs NumPy.

    python -B verify_partition.py
    python -B verify_partition.py "/path/to/iq_ample_v1_full_all_results (1).zip"
    python -B check_chords.py "/path/to/iq_ample_v1_full_all_results (1).zip"

The case is synthetic_controlled_n500_structured_nonlinear_s73137_neutral. We chose it for its previously archived partial proofs. The inputs are the saved binary64 six-column array in raw/[case]/inputs.json.gz and the fourteen signed decisions in raw/[case]/IQ-Full.json.gz. The opening is neutral. The power interval is [0.5,1.5] and the multiplicative threshold is 21/20. The reported outputs with and without comparison cuts come from the final packed masks. The latter retains all 500 rows. The former drops only zero-based row 355. No learned score, hidden utility or new interaction enters the proof.

## Partition of the original 500 row IDs

| category in partition.csv | count | kept online | proof |
|---|---:|---:|---|
| range | 19 | 19 | An endpoint rival distribution excludes the row without feedback. |
| one_rival | 59 | 58 | Possible before comparisons. A fixed rival beats the row by the required factor for all compatible profiles afterward. |
| no_one_rival | 24 | 24 | Possible before comparisons. A mixture excludes it afterward. For each individual rival a compatible counterexample defeats the purported exclusion. |
| possible | 398 | 398 | A compatible pure profile certifies the row after comparisons. |

The first two columns of counts describe exact mathematical statements for this instance. Only the third column describes the online filter. Exact range preprocessing keeps 481. Intersecting that set with the measured output leaves 480. Adding all logically possible fixed-rival exclusions after preprocessing leaves 422. Full verification yields 398. The 101 unnecessary online survivors consist of 19, 58 and 24 from the first three classes. The audit includes all 24 × 500 counter-rival checks. It is compatible with a different rival succeeding on a restricted part of the parameter space.

## From proof proposals to verified statements

1. verify_low.py is invoked by the complete checker. It checks the original partial proof inventory against the actual array, including 362 pure witnesses, 83 exclusions, and the explicit v7 prior witness for row 355. The files low-witnesses.json, endpoint_witnesses.json and mixed_proofs.json came from the archived diagnostics named in source_digests.json. Their digests are checked. The old partial bound is extended below.
2. range_objects.json contains a vector of nonnegative masses or a rival distribution for each row. A candidate LP minimizes the largest discrepancy against any rival at power 1/2. The integer enclosures check strict feasibility or the strict dual inequality in every coordinate. This establishes the 19 exclusions on the original matrix independently of the earlier reconstructed version.
3. compatible.json is a reusable pool of pure profiles. Powers are supplied in eighths and weights are nonnegative integer masses divided by their sum. Proposals reuse original profiles and solve linear feasibility problems at selected powers. For difficult inequalities, continuous optimization suggested powers before rounding and resolving for weights. Only the certified profiles enter the proof. For each profile the checker requires every winner to have a strictly higher score, then tests all rows against the maximum. For each of the 24 exclusions it also verifies that every individual rival fails somewhere. The compatible user may differ across rivals.
4. single.json contains a particular rival and comparison multipliers for each of 59 rows. The proposals come from a grid of powers, followed by continuous verification. For each proof, subtract a nonnegative linear combination of the comparison gaps from the rival score minus 21/20 times the candidate. For every attribute, the resulting function must be positive over the whole interval. The checker encloses powers with integers using 96 fractional bits and bounds the sum term by term. Bisection at a midpoint uses the geometric mean of the endpoint values. Each square root is enclosed by integer bounds. The checker uses the same test for the 83 rival mixtures.
5. check_chords.py independently decodes the original archive. It uses 81-bit enclosures for profile comparisons and a different interpolation bound for exclusion. On the power range, the second derivative of a positive base raised to a power is between zero and 16/e², below 3. On a cell of width h, the chord overestimates each convex term by at most 3h²/8. Subtract that amount times the sum of positive coefficients from the smaller endpoint bound on the signed sum. Zero bases contribute zero. Subdivide if needed.

These are existence and impossibility proofs. Search costs, search success rates on new cases, and new online performance are outside this diagnostic.
