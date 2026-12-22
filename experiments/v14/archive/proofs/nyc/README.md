# Common NYC interview, seed 84031

Use Python 3 with assertions enabled. The standalone check uses the standard library.

    python verify_nyc.py

To compare every supplied record with the author's original serial IQ–AMPLe archive, include its path.

    python verify_nyc.py "/path/to/iq_ample_v1_full_all_results (1).zip"

The compressed file supplies only the common normalized 2024 feature matrix, ordered IQ choices, favorite index, two recorded output masks, and the five simulated profiles and guarded target indices. Extracted fields come from raw/stress_nyc_s84031_{linear,mild,strong_concave,strong_convex,mixed}/inputs.json.gz and IQ-Full.json.gz. These profiles belong to the curvature study, separate from the six main NYC comparison cases. The archived simulator profiles are used only for retrospective mathematical verification. No fitting, acquisition, online filtering, timing or new trial occurs.

## Exact arithmetic

Interpret numeric entries as the exact binary64 values loaded from the run records. Normalize weight masses by their exact sum, which preserves all signs of interest. Each feature is an exact multiple of 2⁻⁹⁶. For each positive feature, begin with powers zero and two. At an exponent midpoint, the power value is the geometric mean of the values at the endpoints. Taking floor and upper integer square roots of the products of 96-bit fixed-point bounds encloses the midpoint. Every stored exponent is dyadic, so bisection reaches it exactly. Zero features contribute zero at every allowed power. Weighted sums and all comparisons use integer arithmetic.

The same 14 choices are strict by more than 0.015 and the favorite is unique in all five profiles. For every row the signed difference between 21/20 of its utility and the maximum stays more than 0.0001 from zero. The signs reproduce all stored-score target masks. In profile order, the target counts are 13, 12, 42, 6 and 13. Their union of 42 is a lower bound on possible membership. Their intersection of six is an upper bound on necessary membership. The five point masks agree and the five guarded outer masks agree. These five witnesses alone cannot prove that the recorded outer mask protects every other compatible preference.
