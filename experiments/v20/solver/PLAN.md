# Numerical and weak-comparison checks

The full public solver accepts a trusted four-benefit binary64 catalog with one range reply [0.5,1.5], epsilon 0.05, neutral opening and up to fourteen weak binary replies. Fewer than two comparisons yield a conservative fallback. These deterministic controls use no simulated labels during verification.

1. Reconstruct the 1,081 values in the v19 referee diagnostic. Check tight endpoint enclosures by exact integer inequalities at powers 0.5, 1 and 1.5. Test zeros, endpoints, 10⁻¹⁵, both sides of the former denominator cutoff and subnormal values.
2. Run both protected plans on the five six-row denominator probes. Only the dominated last row changes. Verify every exclusion and witness. Require the first five IDs and zero unresolved.
3. Run both plans on six disjoint-cycle rows and a variant adding the origin, a nonbinary variant, duplicated zero vectors and a binary conflict requiring a fallback. Reconstruct the old cycle test with the old solver on a fresh run. Record its LP count separately. Check the input and trust assumptions via a dedicated unit test for insufficient comparisons and untrusted input. There is no simulated elapsed-time comparison.
4. Replay all twenty v19 Dallas/Denver four-feature ledgers under the revised enclosures. They span two execution orders, two plans and five histories. A matching hash or an equal row count alone is insufficient. Check proofs and compare the final IDs.
5. Negative tests invalidate the original input and the reported witnesses. A failed fresh calculation must return a labelled conservative result. Keep these separate from the timed reporting workload.
