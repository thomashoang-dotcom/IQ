# What changed in IQ v20

[Reproduction](REPRODUCIBILITY.md) · [Evidence tests](../tests/test_v20.py)

The same signed rental interview now drives fitting, search and JSON delivery. The separate and shared plans allow one arbitrary wrong weak comparison. They eliminate redundant corrections and share witnesses. Only the shared plan reuses exclusions across corrections. The comparison with a simple screen exposes the cost of raising the standard from a safe list to an exact list.

| Study | Question and result |
| --- | --- |
| [Arithmetic and ties](../experiments/v20/solver/README.md) | Do valid inputs fail near zero? We checked 3,243 endpoint enclosures across three powers. On two weak cycles, one rational witness certified all six rows. The previous solver left all six unresolved after 2,748 LPs per plan. |
| [Stable filtering](../experiments/v20/stable/README.md) | Does moving rows or columns change the answer? All 14,400 crossed layouts mapped to the same solver input and logical IDs. These checks reuse a proof. All 324 earlier ordinary NYC lists were unchanged. |
| [Corrections](../experiments/v20/branches/README.md) | Where does sharing save work? Across five histories the plans tied at 409 candidate LPs with one viable position each. Allowing all surviving positions required 2,166 separate or 831 shared LPs. |
| [Mistake size](../experiments/v20/close/README.md) | Is it safe to assume a mistake is close? That condition shrank 73 of 89 first-reversal lists. It missed 33 of 276 targets on separated reversals. The default protects against an arbitrary weak mistake. |
| [Reports from the same interview](../experiments/v20/bridge/README.md) | How long does it take to fit, select and encode reports? Sharing reduced the sum of per-history medians from 9.764 to 5.441 s in Dallas and 8.411 to 3.707 s in Denver. Both protected plans delivered identical bytes per history. The faster screen emitted 1,789 and 1,104 additional reports respectively. |
| [Return visits](../experiments/v20/cache/README.md) | Can an additional catalog mask help? On six-feature returns it reduced time in all three cities. Building it would pay back after an estimated 30 London, 39 Dallas or 20 Denver batches under fixed costs. Each batch contains three requests. |

## Which guarantees changed?

The arithmetic kernel now constructs outward integer bounds from the full binary64 denominator. Equality checks use exact rational witnesses, with finite vertex tests on supported binary inputs. Any unresolved home remains in the protected result. A general continuous input may still have unresolved rows.

The bounded interface orders the fixed catalog and the mapped comparisons deterministically. It retains duplicates together and returns the full catalog for ambiguous column signatures. Changing the normalization or score origin can move the cutoff even when ranks are identical. Recompute on a changed input. Replay requires the original metadata.

The comparison budget stays at one interval response followed by at most fourteen turns. All buyers are simulated. Counting rotations as additional independent interviews would overstate the evidence.

---

## Earlier changes in IQ v19

[Commands and data](REPRODUCIBILITY.md) · [Experiment runner](../experiments/run.py) · [Evidence tests](../tests/test_v19.py)

A service may want to keep every home that could qualify for a buyer who made one mistaken choice. An exclusion can still apply after correcting that choice if the proof never relied on it. This release tests how much work those reusable proofs save against a competitor that already skips redundant corrections. It also measures how many reports a service prepares when it keeps the extra homes.

All buyers are simulated. A range response and at most fourteen comparisons remain the interview budget. The six studies use earlier data sources, additional simulated profiles and analytic controls. Repeated timings measure execution variability.

## What does sharing save after removing redundant corrections?

For each reply, test whether reversing it contradicts the rest. A proof of contradiction means the remaining replies already imply the omitted choice. In the one-error union, this omission adds no new buyer if another branch remains. Both plans run all of these checks and share witnesses. Only the second transfers exclusions.

The [balanced trials](../experiments/v19/pruned/measured/trials_summary.csv) removed 28 of 70 omissions across five truthful histories. Every result agreed with the [original protected IDs](../experiments/v18/scale/measured/snapshots.gz). The two additional rental catalogs use the [standalone solver](../experiments/v19/transfer/solve.py) and [new histories](../experiments/v19/transfer/measured/summary.csv).

| Catalog and evidence | Histories | Row LPs, separate → shared | Verification seconds, separate → shared | Exact IDs across histories |
|---|---:|---:|---:|---:|
| NYC 2024, truthful | 1 | 1,698 → 449 | 12.355 → 3.756 | 434 |
| NYC 2024, final answer reversed | 1 | 280 → 280 | 3.184 → 3.240 | 202 |
| London, truthful | 4 | 6,960 → 2,700 | 39.869 → 16.435 | 1,608 |
| Dallas, truthful | 3 | 1,164 → 482 | 8.598 → 4.026 | 473 |
| Denver, truthful | 2 | 1,002 → 349 | 7.421 → 2.681 | 386 |

Times sum per-history medians. NYC and London start from a prepared range mask. Dallas and Denver start from all rows and report preparation separately. All four catalogs here use four numerical features. The numbers count LPs for candidate rows only. Clocks also include the additional consistency tests. When only one omission survived the final NYC reversal, the plans needed identical work counts.

## When do the same answers conceal different buyers?

- The [full interview construction](../experiments/v19/sharp/README.md) uses fourteen disjoint pairs of nondominated homes. One arbitrarily close reversal makes ordinary exact recall zero. A second buyer can truthfully give that same recorded interview. Protection retains the entire catalog and has precision 1/n for this second buyer.
- In the [sampled first-close reversals](../experiments/v18/close/measured/summary.csv), the ordinary search retained all 420 target occurrences across 89 sessions. The [alternate profiles](../experiments/v19/robust/measured/summary.csv) preserve the first close location, all truthful signs, all questions and all recorded choices. For 49 separately constructed examples across 40 of 75 signed histories, ordinary verification retained 438 of 520 target occurrences. Protection retained all 520.
- In a [separate fixed-question experiment](../experiments/v19/robust/measured/fixed_cases.csv) on 17,167 sales, the first two buyers retained all ten targets each. A third buyer giving the same answers retained 64 of 109 targets ordinarily and all 109 under protection.

The alternate buyers were selected after observing the histories. These examples establish that losses are possible. They do not estimate how often actual buyers make mistakes.

## Which implementation should I run?

The [full four-feature solver](../experiments/v19/transfer/README.md) exposes proof transfer, optional separate proofs, proof export and replay. Check the returned status before treating the result as exact.

The [bounded interface](../experiments/v19/interface/README.md) checks at most twelve candidate rows per ordinary call. Its one-error wrapper runs the omissions separately. The new canonical order reduces the [five-feature example](../experiments/v19/interface/measured/permutations.csv) to the same single home under all 120 column orders. Previously, 72 orders retained six. No target was lost in either version. All [324 NYC 2023 ordinary lists](../experiments/v19/interface/measured/cases.csv) were unchanged. A bounded list can contain unresolved homes.

Protection assumes that features and the power range remain valid. In the [earlier sensitivity check](../experiments/v18/interval/measured/summary.csv), moving the lower endpoint from 0.5 to 0.5625 excluded at least 11 of 649 genuine targets even with one-error protection. When no interval is trusted, keep all rows.

## Does a shorter list reduce total report time?

The [six-feature report study](../experiments/v19/delivery/README.md) measures two visits and includes JSON generation for eight neighbors per retained listing. Across three London inputs, screening against 16 rivals on each visit produced 26,128 reports in 1,177.6 ms. Building a twelve-test mask and screening again on return produced 21,020 in 3,247.4 ms. On the return alone, reuse lowered time from 502.5 to 406.2 ms.

The cached plan won the return request on all nine inputs across London, Dallas and Denver. It never recovered the initial investment over the measured pair of visits. [Detailed costs](../experiments/v19/delivery/measured/summary.csv) include a separate total with fitting. Storage and network transfer are excluded.
