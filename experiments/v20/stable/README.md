# Bounded IQ with storage order and score normalization checks

[Implementation](iq20.py) · [Study plan](PLAN.md) · [Proof replay](run.py) · [Unit tests](test_stable.py)

Use this Python interface when a conservative list is acceptable. An ordinary call may try twelve candidate rows **after** range and feasibility checks. The protected call repeats that budget separately for each omitted reply. Returned IDs include unresolved rows. For a search that can transfer exclusion proofs and distinguish witnessed from unresolved rows, see the [four-attribute solver](../solver/).

## Example

With the repository dependencies installed, start Python in this directory.

~~~python
import json
import numpy as np
from iq20 import filter_catalog, protect_catalog

X = np.array([[1., 0.], [0., 1.], [.25, 0.], [0., 9/64], [1., 1.]])
events = [(0, 1, 'weak'), (3, 2, 'weak')]
scale = [dict(source='price', zero=400000, one=100000, direction='lower'),
         dict(source='area', zero=0, one=2200, direction='higher')]
mask, record = filter_catalog(X, events, trusted=True, normalization=scale)
assert record['retained'] == [4] and record['turns'] == 3
again, _ = filter_catalog(X, events, json.loads(json.dumps(record)),
                          trusted=True, normalization=scale)
assert np.array_equal(mask, again)
protected, audit = protect_catalog(X, events, trusted=True, normalization=scale)
assert protected[4]
~~~

Rows have zero-based IDs. The input is a nonempty binary64 matrix of normalized benefits between zero and one. Higher is better on every coordinate. The tolerance is 0.05. Each event has two different row IDs and a label. A weak or strict preference favors the first ID. The ordinary API accepts weak, strict, tie, near and abstain. An exact tie contributes both weak inequalities. The protected API allows one incorrect weak reply and also accepts near and abstain. Both of those labels consume turns without adding constraints. Each clarification consumes one of the fourteen turns after the initial range response. Do not collect unrecorded additional answers. The wrapper accepts no opening judgments.

Trust is off by default. Enable it only for accurate features and a confirmed common interval containing the buyer’s powers. A valid subinterval of [0.5, 1.5] constrains the witness search. Exclusions remain conservative on the full interval. Without trust or a supported interval, the API keeps all rows. With ordinary contradictions, failure to establish feasibility or no checked exclusions, the filter can revert to its range result. A proved contradiction can remove a hypothetical branch. With no usable branch the protected wrapper restores the range. A numerical failure escaping the internal proposal checks causes a retain-all fallback. Malformed inputs and invalid replay records raise errors. The bounded engine already uses integer enclosures with arbitrary binary64 denominators. Its tests include the smallest positive subnormal.

## What is invariant

For the same fixed matrix, answers in the same order, common interval, trusted status and deterministic solver environment, a fresh run returns the same logical row set under arbitrary row and column permutations. Remap every event’s row indices and every column’s normalization metadata. Map output positions back to the original IDs before comparison.

1. List each distinct row mentioned by the interview in order of first appearance, scanning left to right within each event. For each column collect its values on that list. Sort the columns by those sequences, then by the sorted multiset of values down each column.
2. Identical columns may tie because exchanging them leaves the matrix unchanged. If different columns have the same signature, the interface keeps all rows with reason `ambiguous-column-signatures`. This can reduce selectivity on symmetric catalogs and empty histories.
3. Place interviewed rows first, then sort remaining rows by their complete ordered vectors. Normalize signed zeros. Run the bounded logic on this matrix and the remapped events. Return the entire group of identical rows whenever any member survives.

Each ordering key stays the same under the corresponding change of storage positions. The solver therefore sees identical inputs, up to exchanges of equal vectors. Mapping back preserves all such copies. Reordering interview events, adding or deleting rows, changing features or switching numerical environments lies outside this claim. The two inserted-row checks are regression cases. They establish no general invariance under insertion.

The record’s rows and columns map solver positions to positions in the caller’s input. The canonical proof lives in solver order. The profiles list uses the caller’s column order. Divide powers_twice by two and normalize weight_masses by their sum. These profiles establish compatibility for the corresponding branch. They do not establish membership of every retained row.

## When a catalog changes

Pass a list of JSON dictionaries in column order. Include the raw zero and one endpoints, source and units, direction, transformation and all fitted parameters relevant to each feature. For a percentile mapping include a version or hash of the immutable reference distribution, tie policy and clipping rule. The API expects the matrix already transformed. It uses the normalization record to bind replay. With no metadata supplied, zero and one refer to the fixed normalized input scale. This default cannot detect an undisclosed change of upstream semantics.

Replay checks the original matrix bytes, shape, complete scaling record digest, utility origin, tolerance ratio, interval, trust, ordered replies and mode. A changed identity requires fresh verification. Preserve the original scale when incorporating new rows. If the mapping changes, recompute features and establish that earlier replies still describe the same comparisons before using them. With uncertain semantics, withdraw trust. A buyer assigning unit power to a single benefit ranks 1 over .94. The second item fails the 1.05 cutoff, while a shift to 1 and .97 makes it qualify. The relative order alone cannot justify a cached exclusion.

## Reproduction

Run these commands here on Linux with Python assertions enabled.

~~~bash
python -B test_stable.py
python -B run.py --verify
python -B run.py --run --out /tmp/iq20-stable
python -B run.py --verify --out /tmp/iq20-stable
~~~

[Collection](collect20.py) uses at most three independent workers with one numerical thread each. Supply a new path for fresh work. A repeated path resumes complete blocks only if code, environment and CPU assignment match. Nanoseconds in the measured tables describe individual calls from resident inputs through in-memory records. Worker scheduling, disk, independent replay and evaluation are outside these intervals. There is no timing comparison here. Verification checks the original records and reconstructs the tables.

- [Layout counts](measured/permutations.csv) and [raw calls](measured/layouts.csv) cover the ten-row example. Of 120 permutations of the first five rows, v19 kept the singleton 48 times and six homes 72 times. V20 kept ordinary ID 9 in every order. With one arbitrary weak mistake it kept IDs 0, 2, 3, 4 and 9. Results were stable across 120 column permutations too. These axes share the identity layout. Four further calls per mode test the two prepended rows and one full shuffle of each variant.
- [Crossed test](measured/crossed.csv) verifies the same ordered solver matrix, answers and remapped retained IDs for all 120 × 120 layouts. It reuses the checked canonical proof. The 14,400 checks are not independent searches.
- [NYC results](measured/summary.csv) and [per-session details](measured/cases.csv) compare 324 ordinary lists to the v19 release. None changed. Each history also receives an independently seeded row and column permutation for canonical comparison. The [paired slack table](measured/paired_alpha.csv) restricts comparisons to joint coverage. [Protection](measured/protected.csv) preserved every target on the seven reversed-answer sessions with ordinary misses.
- [Scale audit](measured/normalization.csv) checks six rejected stale records. The proof archives, recorded CPU affinity and source hashes are in [measured](measured/).

The v19 referee diagnostics supplied the row permutation and score-origin examples. The column test comes from the earlier [bounded interface](../../v19/interface/README.md).
