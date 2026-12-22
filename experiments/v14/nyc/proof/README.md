# NYC membership audit for IQ v13

**This is a new, retrospective proof for one simulated interview in §7.1.** The four normalized attributes, one power range response and fourteen choices come from the existing NYC curvature study at seed 84031. No new answers were collected. The verified counts below are independent of fitted scores. They do not measure the speed or accuracy of a revised online system. The six comparison cases in Table 2 are a different experiment.

## What is proved

The fixed input has 17,167 rows. We use nonnegative weights that sum to one, one continuous power in [0.5, 1.5] for each attribute, and a multiplicative threshold of 21/20. There is no volunteered evidence. A row is possible when at least one allowed profile satisfies the choices and makes that row qualify. Different rows may need different profiles. The shared favorite of the five original simulated users is an observation. It is not an extra constraint.

| Question | Verified result |
| --- | ---: |
| How many rows can qualify before the comparisons, given only the range? | 5,426 |
| How many rows did the numerical filter retain? | 5,970 |
| Of those retained, how many pass the exact range test? | 5,384 |
| How many remain after every possible exclusion by a single rival, conditional on the answers? | 712 |
| How many can qualify after taking all rivals into account? | **690** |

The two lists of 5,426 and 5,970 rows are not nested. They overlap in 5,384. The online result correctly excluded 42 rows that were possible before the answers. Each of the 690 rows has a verified witness, and the remaining 16,477 rows have strict exclusion proofs. All 690 occur in the recorded numerical output. Within the 5,970 retained rows, the disjoint accounting is as follows.

| Classification | Rows |
| --- | ---: |
| Impossible from the power range alone | 586 |
| Possible before answers, then excluded by a single rival | 4,672 |
| Possible before answers, then excluded only by considering multiple rivals | 22 |
| Possible after all fourteen answers | 690 |

The 22 are a strict separation between the two reasoning methods. For each of those rows and each of the 17,167 individual rivals, the checker verifies a compatible profile under which the rival fails to exclude the row. A separate positive bound using several rivals excludes it. This result concerns the logical strength of the tests. It does not imply that mixtures save enough work to justify their cost.

A short witness makes the opening example stronger. In stored feature order, set the weights to (5, 2000, 1, 300) / 2306 and all four powers to 1/2. All fourteen answers agree strictly. The same row, index 1157, is uniquely best and 649 homes qualify. This deliberately constructed profile favors one attribute heavily. It demonstrates possibility under the stated model, not prevalence among actual buyers. Seven constructed witnesses together cover 690 rows. They do not all have the same favorite and they do not establish the necessary set.

## Reproduce the check

Unzip the package and run the following from its directory with Python 3.10 or later, with assertions enabled. No model, optimizer, installation or network is required.

```sh
python verify.py
python verify.py --csv fresh_rows.csv
```

The second command writes a new file and refuses to overwrite an existing one. It should match `nyc_rows.csv`. To check provenance against the original three-experiment export, supply its path. Duplicate suffixes on identical downloads do not matter.

```sh
python verify.py --archive "/path/to/iq_ample_v1_full_all_results (1)(1).zip"
```

The expected SHA-256 of that archive is `9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3`. The optional check reads the five records whose IDs start with `stress_nyc_s84031_`. It compares the features, range, budget, answers, ranked favorite and masks. The checker contains no fitted preference model. The supplied input omits addresses and evaluator-only preference parameters. It uses the exact stored binary64 feature values. Keep the feature order and scaling unchanged.

## How the proofs work

1. **Range only.** Theorem 2.4 reduces this step to power 1/2. A qualifying profile proves possibility. A rival distribution with strictly larger expected square-root value than 1.05 times the candidate in every coordinate proves impossibility for all allowed powers by convexity. The checker directly handles easy rows with one feature or one rival. It checks the remaining 793 rows using the weights or rival distributions in `range.json`.
2. **After answers.** Every witness uses integer masses normalized by their sum. Each power is stored as twice its value. The checker compares the lower score of the chosen row with the upper score of its alternative. It also checks every witnessed target against the maximum of all upper scores. For the first witness it verifies uniqueness of the favorite. All fourteen choices are strict, even though the exclusion proofs allow weak inequalities.
3. **Exclusions.** For each candidate x, let a and b denote the winner and loser in a comparison. Let m be nonnegative integer rival masses, M their sum, and L nonnegative integer multipliers. For each feature, the checker proves strict positivity over the entire power interval of the following expression, with feature subscripts suppressed.

   `20 sum_q m_q q^p - 21 M x^p - 20 sum_t L_t (a_t^p - b_t^p)`

   Multiplying by the feature weights and summing gives a positive residual. The comparison terms subtracted are nonnegative after summing. The best competitor must therefore beat the candidate by more than the required factor. For the simplest rows the checker uses the competing feature at power 1.5 and the candidate feature at power 0.5.
4. **Numerics.** Integer square roots enclose each power value with scale 2^96. A feature in [0, 1] is nonincreasing in the exponent. On each interval the right endpoint gives the lower value and the left endpoint gives the upper value. If those bounds are inconclusive, the geometric mean of endpoint values encloses the midpoint power using outward integer rounding. Both halves must pass. Exhaustion of the depth limit causes an error. No unresolved row is silently classified.
5. **Completeness.** The checker verifies the union of seven witness sets, excludes its entire complement, checks the numerical filter contains the union, and verifies individual-rival counterexamples for each mixture row. It never infers impossibility from an unsuccessful search for a witness.

## How the proof objects were found

The proof search was exploratory. It used the recorded catalog and choices. Floating-point linear programs proposed objects. Only the independent integer checks justify the result. For the range test, the proposal LP used undominated competitors and optimized the candidate's worst margin at the lower power. The input normalized features were retained for every row in final verification.

For witnesses I searched fixed powers in {0.5, 1, 1.5}, looked for feasible weight vectors near the vertices of the comparison constraints and checked their target sets. I tried additional linear feasibility problems on unresolved candidates. The first simple positive witness was chosen to preserve the original favorite and illustrate a large target set. The remaining witnesses cover rows it missed.

For exclusion I first tried row 1157, which maximizes the minimum normalized feature. I then proposed mixtures from a small pool of rivals, including competitors exposed by intermediate solutions. The proposal LP maximized a shared lower bound across four attributes on 17 equally spaced powers. I rounded coefficients to integer masses and checked each proposal over the continuous interval. The supporting rivals in the final proof objects are rows 1157, 1250, 2823, 8451 and 10002. When one rival did not suffice, I also searched for compatible profiles against the remaining individual rivals. The archive provides the completed mathematical objects and their verifier, not a timed optimizer or a general-purpose query implementation.

## Files

| File | Contents |
| --- | --- |
| `catalog.json` | Normalized inputs, signed choices, recorded outer and point masks as row indices |
| `proofs.json` | Seven profiles, exclusion multipliers, and per-rival counterexamples |
| `range.json` | Additional proofs at the lower power before feedback |
| `verify.py` | Standard-library integer checker with optional archive comparison and CSV export |
| `nyc_rows.csv` | Zero-based row index, two recorded masks, range possibility, after-answer classification, and witness index |

The two exclusion categories in the CSV refer to the final transcript. Filter on `range_possible` first to reproduce the finer breakdown. The integer checker is specialized to this fixed case. Adaptation to new data requires new proof objects.
