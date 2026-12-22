# Closing the remaining six NYC case ledgers

Run these commands from the parent NYC folder. The first step checks the prior range, box and profile records. The second step verifies the additional ledger, conditional on those records, using the Python standard library. Both commands require assertions enabled.

```sh
python3 -B check.py --results results
python3 -B finish_check.py --data results --output finish
```

To repeat discovery, install the same NumPy and SciPy versions as the base search and use a new output folder. The replay includes the supplemental verification. A base search repeated from scratch must cover all cases.

```sh
python3 -B finish.py --data results --output repeated_finish --reps 3
```

All inputs are the visible four-column catalog, archived histories and sets from the previous ledger. Each history begins with one response bounding all powers in [1/2, 3/2] and contains fourteen strict signed judgments. No simulator targets or parameters enter the search.

| Session | Initially open | New pure witnesses | Local exclusions | Pure possible | Relaxed possible |
|---|---:|---:|---:|---:|---:|
| 73137 linear | 4 | 4 | 0 | 38 | 38 |
| 73137 nonlinear | 0 | 0 | 0 | 41 | 41 |
| 73139 linear | 7 | 7 | 0 | 51 | 51 |
| 73139 nonlinear | 0 | 0 | 0 | 39 | 39 |
| 73141 linear | 31 | 24 | 7 | 202 | 209 |
| 73141 nonlinear | 31 | 24 | 7 | 202 | 209 |

Both 73141 sessions share one transcript. These rows describe six cases and five distinct histories. An identified possible set is a union over compatible utilities. A row can be in that union and outside the simulated buyer's qualifying set.

## Proof format and method

The file `proofs.json.gz` decompresses to a JSON object. All row indices begin at zero. The checker validates that each input row is weakly dominated by some record in the 85-row `cover`. This permits the maximum in every witness check to range over that cover. Positive powers and nonnegative masses preserve weak coordinate domination.

**Pure witnesses.** A `cases` item beginning with w includes the candidate row, four power numerators and four integer masses. Divide the power numerators by 65,536 and normalize the masses by their sum. For proposal generation SLSQP maximizes the common slack of the target and recorded choices, starting at all unit powers, then at all half powers and all three-halves powers if needed. At each start and after rounding powers, a simplex LP fits masses. The check uses 96-bit fixed-point enclosures at the power endpoints and repeated geometric midpoints for dyadics. It verifies every choice strictly and checks 21 times the candidate's lower score against 20 times the maximum upper score.

**Local exclusions.** An item beginning with e gives the candidate and a binary tree. Split nodes bisect coordinate j and contain both child proofs, starting at the full range. A leaf records nonnegative integer multipliers for rivals and observed comparisons. Divide both groups by the sum of the rival multipliers. For each coordinate, the certified expression is the rival mixture minus 1.05 times the candidate minus the priced winner-loser differences. If its lower bound is positive on the entire interval, then summing with any compatible unit mass shows that the candidate cannot qualify. Each leaf is domain specific. A single pure power vector belongs to at least one leaf, which suffices to rule out that vector.

At each node, one LP proposes a separating mixture from 17 equidistant grid points per coordinate. If certification fails, the solver bisects the coordinate with the largest mass-weighted power variance under the LP dual, using the widest coordinate when the dual is degenerate. The tree search stops after 3,000 nodes per candidate or at the dyadic resolution. Search failure leaves a row open. In the stored ledger all seven distinct exclusions split only on affordability. Five use two leaves and two use three. The entire shared history needs 25 visited nodes and 16 accepted leaves.

For continuous interval checking let f(t) be x raised to t, and C be its chord on [l,r]. A negative coefficient uses f(t) ≤ C(t). A positive coefficient uses f(t) ≥ 2 f((l+r)/2) − C(l+r−t), by convexity. The resulting lower bound is affine. The checker evaluates both endpoints using outward integer enclosures and bisects as needed. It checks 160 scalar intervals across the 16 leaves. This subdivision inside a leaf strengthens arithmetic bounds and leaves the multipliers fixed.

**Relaxed witnesses.** Entries in `relaxations` give a row and 68 integer masses, indexed by 4k+j for coordinate j and power 1/2+k/16. Their common divisor is the sum of all masses. These permit distinct powers on one attribute. For all seven excluded rows a separate LP after the pure search found a strict mixed witness. Each uses both affordability endpoints. The smallest verified common margin exceeds 0.0000527153. A second short example in the checker assigns weights (2,9,9)/20 to the square root of affordability, affordability to the power 3/2 and the square root of building recency. It supports row 1024 with common slack above 0.00020484. The checker rejects that example with all choices reversed.

The base global exclusions remain valid under power mixing because their fixed inequality holds for every attribute-power atom. Pure witnesses also qualify in the relaxed model. Consequently the only additional relaxed rows are 1024, 4286, 4379, 5862, 6329, 6778 and 11641 on the shared 73141 history. The `sets` object stores sorted `witnessed`, `kept` and `relaxed_witnessed` lists per case. In this run the first two coincide for every case.

## Timing

`times.csv` records three repeats. The middle repeat reverses case order. A single initialization LP runs before measurement. Interval caches are cleared at each case. `elapsed` includes the supplemental search and immediate proof checks. It excludes input loading, the base search, separate mixed diagnostic, file writing and independent replay. `mixture_s` is the additional mixed diagnostic. `cover.csv` records constructing and validating the shared cover once per repeat. `rows.csv` gives per-row search and proof details, including the integer ratio for the certified relaxed margin. Timings are wall seconds on a shared host. They do not measure interactive latency. The two cases with no open rows skip the search. `environment.json` records interpreter and library versions.
