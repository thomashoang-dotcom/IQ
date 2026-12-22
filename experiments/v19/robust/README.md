# When can the same interview hide a lost target?

The v18 review supplied a search for alternative buyers, a fixed NYC profile and a three-home construction. This directory adapts those diagnostics. New runs searched for the alternative profiles, regenerated the interviews, executed the three fixed-history plans and checked the rational examples. The review itself and its execution logs are excluded.

All profiles are simulated. The buyer confirms powers in [0.5, 1.5] and provides at most 14 weak binary replies. The tolerance is 0.05. A pair is close if 1.05 times its lower true score reaches its higher score. Only the simulator and evaluator can see the true utility. The ordinary set uses every signed reply. The protected set allows one wrong signed reply under the same range.

## Run or check

Use the repository's Linux CPU environment and run these commands from this directory with Python assertions enabled.

~~~bash
python -B test_robust.py
python -B run.py --verify
python -B run.py --run --out /tmp/iq19-robust-fresh
python -B run.py --verify --out /tmp/iq19-robust-fresh
~~~

The quick check validates the recorded alternate profiles, transcripts and targets, replays the fixed-history proofs and rebuilds the summary tables. It reads the original NYC 2023 lists from the [v18 close-pair study](../../v18/close/README.md). The parent verification mode also checks the proofs behind those lists. The third command performs a fresh search and selector replay and rebuilds the NYC 2024 proof ledgers. Use a new or empty output directory. It retains v18's original lists as the reference for adaptive interviews. The proposed profiles may differ across LP solver versions. Only validated witnesses count.

## Three distinct tests

**1. Adaptive NYC 2023 interviews.** The original 89 triggered sessions retained all 420 targets after reversal. For each such session, [alternate_search.py](alternate_search.py) tries a buyer at common unit powers, common square roots, common powers of 1.5 and then the remaining corners of the four-dimensional power box. For each candidate in the protected set absent from the ordinary set, a linear program seeks a positive common margin for the truthful signs, the first close location and membership. The first power vector yielding witnesses determines the candidate pool. Choose a buyer losing the favorite if possible and otherwise favor a larger fraction of missed targets. The search found no lost favorite among its selected examples.

The LP only proposes weights. We round to integer masses, adjust a proposal near the threshold and verify all signs, the trigger and the entire target set using outward integer enclosures with 96 fractional bits. [adaptive.py](adaptive.py) replaces only the simulator profile, preserves the original selector and seed, and checks all fourteen pairs and replies. The 49 validated alternatives cover 40 of the 75 distinct signed histories. Ordinary search retained 438 of their 520 target occurrences, and protection retained all 520. These are deliberately selected cases. The original users did not lose those targets. A search failure gives no evidence that an interview is safe.

- [Alternate profiles](measured/alternates.json) include all true and missed IDs. Integer weights are normalized by their sum. The original truth family identifies the reference simulation.
- [Replays](measured/replays.json) give the actual normalized question IDs, signed responses, seed and trigger for all regenerated interviews. Compare them to the frozen [v18 questions](../../v18/close/measured/questions.csv).
- [Per-case outcomes](measured/adaptive_cases.csv) label the alternate buyer's own truth family. Seven have unit powers and 42 use nonlinear powers. The deliberate ordinary coverage failures preclude joint slack comparisons.

**2. Fixed NYC 2024 interview.** Keep seed 73141 and reverse only [answer two](measured/fixed_pairs.csv), with all later questions held fixed. The two original profiles each retain all ten targets. A third buyer, selected in the supplied diagnostic for a large loss, has weights (119, 2, 13, 66) divided by 200 and all powers 0.5. [fixed.py](fixed.py) verifies all fourteen truthful signs, first close location and targets by integer enclosures. Ordinary search keeps 64 of 109 targets. Both protected searches retain all 109. Both result sets also include other homes.

- [Per-buyer outcomes](measured/fixed_cases.csv) and [work counts](measured/fixed_work.csv) are separate. [Proof ledgers](measured/fixed/) contain the returned IDs, certificate events and execution environment. Only the protected searches have to return identical IDs. The fixed reversal does not use the optional redundancy check.
- One execution per plan yields 3,966 row LPs without proof transfer and 874 with it. These runs use prepared inputs. No speedup estimate is based on these three individual observations. For timing on clean interviews, consult the [balanced comparison](../pruned/).

**3. Arbitrarily close reversals.** For any positive δ at most 1/32 let A = (1, 1/4), B = (1 − δ, 1/4 + δ/32), C = (0, 1). Use one range response and one comparison. Under unit powers and weights (2/3, 1/3), A and B qualify, C fails, and A beats B by 21δ/32. Unit powers and weights (1/40, 39/40) rationalize the reversal B ≥ A.

On [1/4, 1], the derivative of a power transformation lies in [1/2, 3] for every allowed exponent. For exponents up to one the derivative is at least the exponent. For larger exponents it is at least the square root of the input. The derivative is at most 1.5 times the reciprocal square root. Thus B ≥ A forces the first weight to be at most 3/16 of the second. Each point of the segment AB then scores at most (3/16 + 0.51) times C's score. Multiplication by 1.05 still leaves it strictly below C. The exact ordinary list contains only C. The protected list retains every ID. A bounded numerical filter may conservatively retain undecided rows.

[rational.py](rational.py) checks exact fractions at [eight gaps](measured/rational.csv) with either two or 1,001 true segment targets. A proof for the whole interval uses the derivative argument above.

## Reading the summary

In [summary.csv](measured/summary.csv) each adaptive row counts the triggered sessions searched, the selected alternatives found, and their distinct signed histories. Target columns refer only to the selected alternatives. The first row aggregates the three selectors. The fixed row describes only the constructed buyer. For the rational controls, histories count different gap fixtures, each with the same reversal. Keep the three studies separate when interpreting results.
