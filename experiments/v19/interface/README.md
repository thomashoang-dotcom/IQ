# The bounded IQ filter

[IQ v19](iq19.py) exposes an ordinary filter and a one-error filter. They both return a **conservative set of row IDs**. A row on this list might still be undecided. The full proof-sharing solver for the prepared four-attribute catalogs has its own [experiment](../pruned/). Its timings do not apply to this interface.

## Try one interview

With the repository dependencies installed, start Python in this directory.

~~~python
import json
import numpy as np
from iq19 import filter_catalog, protect_catalog

X = np.array([[1., 0.], [0., 1.], [.25, 0.], [0., 9/64], [1., 1.]])
H = [(0, 1, "weak"), (3, 2, "weak")]
mask, proof = filter_catalog(X, H, trusted=True, interval=(.5, 1.5))
assert proof["retained"] == [4] and proof["turns"] == 3
again, _ = filter_catalog(X, H, json.loads(json.dumps(proof)), trusted=True)
assert np.array_equal(mask, again)
protected, log = protect_catalog(X, H, trusted=True)
assert np.all(protected[mask])
assert filter_catalog(X, H)[0].all()
~~~

Each row has a stable zero-based ID. Supply a nonempty binary64 array with normalized benefits in [0,1] and higher values preferred. The tolerance is 0.05. Supply one common power interval. Filtering requires explicit trust in the features and the range. If the buyer is unsure, leave trust off. The filter retains all rows when trust is absent or the requested interval is unsupported. On supported intervals narrower than [0.5,1.5], a compatibility witness must lie inside the given interval. Exclusion proofs still cover [0.5,1.5].

The first ID is the winner for weak and strict replies. The ordinary filter also accepts tie, near and abstain. A tie contributes equality. Near and abstain supply no inequality and each consumes a turn. With proved conflict, unknown compatibility or a failed exclusion search, ordinary verification retains the range-only list. At most 14 comparison turns follow the range.

The bounded protected wrapper accepts weak replies, near and abstain. Each branch omits one signed reply without refunding the turn. It independently recomputes a conservative mask for each omission and then takes their union. Only a proved contradiction can eliminate a hypothetical branch. If all branches conflict it retains the range-only list. A wrong feature, incorrect interval or second mistake can still invalidate the guarantee.

## Column order and replay

A finite proposal budget previously favored some columns. For a fixed row order, v19 sorts columns lexicographically by the sequence of numeric values before calling the underlying [v18 verifier](../../v18/interface/). Duplicate columns are interchangeable. No column names, hidden scores, learned parameters or labels influence the sort. A permuted input gives the same ordered matrix. The search may still miss an available profile under every permutation. The sort requires a copy of the matrix and additional storage proportional to the number of entries. The implementation has no input for feature-specific constraints. An extension with separate feature metadata would need to permute that metadata consistently.

The top-level input binds the original catalog bytes, shape, mode and permutation. The canonical ledger carries the validated events, trust, effective interval and proofs in solver order. Canonical column j comes from input column proof["input"]["canonical_to_input"][j]. The order applies to proof ceilings and range-witness coordinates. Returned row IDs remain in the original indexing.

The profiles field records compatibility witnesses in **caller column order**. Divide powers_twice by two and normalize weight_masses by their sum. A missing profile has value None. An ordinary result has one entry. A protected result has one entry per attempted omission in the order of the canonical omissions list. These profiles certify compatibility only. They need not witness membership of each retained row. Supply the same input and log to replay proofs without solving the original LPs. Reordering columns changes the input identity even when the output list is identical.

## Repeat and check

~~~bash
python -B run.py --verify
python -B test_interface19.py
python -B run.py --run --out /tmp/iq19-column-study
python -B run.py --verify --out /tmp/iq19-column-study
~~~

Use a fresh directory for an independent timing run. Keep Python assertions enabled. The [plan](PLAN.md) specifies the cases and timing scope. One Linux CPU worker ran both arms sequentially with two alternating orders. Each interval begins with the resident matrix and current answers. It includes range construction, consistency, up to twelve candidate tests when applicable and creation of an in-memory proof record. The v19 timing includes ordering and restoring the profile coordinates. This shared hardware also served other tasks. Compare versions on the same histories. Small timing differences have limited predictive value.

[Results by session](measured/cases.csv) separate the three interventions, selectors and truth families. [Raw timings](measured/trials.csv) report nanoseconds. [Summaries](measured/summary.csv) use sessions as observations, including repeated histories. The changed_ids column counts sessions whose retained list differs from v18. [Paired slack](measured/paired_alpha.csv) compares only jointly covered sessions by condition, selector and truth. Ties allow 1e-12. [Protected cases](measured/protected.csv) include only ordinary v19 failures, outside the timed experiment. Each saved ordinary and protected proof is replayed and compared to the appropriate archived full-search reference by set inclusion. The [permutation test](measured/columns.csv) uses the supplied referee fixture and [permutation counts](measured/permutations.csv) count orders of a single matrix.

## Findings

With column ordering, the ten-row example retained its unique qualifying home and no extras in 120 of 120 orders. The earlier filter did so in 48, retaining six homes in the other 72. Neither version lost a target. In a separate NYC replay, the two versions delivered identical IDs in all 324 sessions.

| NYC 2023 condition | Full coverage | Range fallbacks | Mean rows | v18 median ms | v19 median ms |
|---|---:|---:|---:|---:|---:|
| Truthful | 108/108 | 0 | 50.65 | 94.78 | 95.70 |
| Skip reply three | 108/108 | 0 | 50.45 | 221.38 | 216.98 |
| Reverse reply three | 101/108 | 27 | 52.90 | 109.43 | 106.74 |

The bounded one-error union retained all 13 target occurrences lost in the seven ordinary failures. The paired ordinary runs executed in condition order on a host with changing load. These times compare v18 and v19 within the same scenario. They do not isolate the cost of abstention or reversal.
