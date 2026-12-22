# Protected membership on four numerical attributes

[Public solver](solve.py) · [Input example](example.json) · [Numerical kernel](kernel.py) · [Equality handling](tie20.py) · [Study design](PLAN.md)

## Run one query

Use the Linux and Python environment in the repository README. These commands run from this directory. Use a new output filename for each proof. Run one request per process because the earlier branch engine binds its matrix and LP counters during a request.

~~~bash
python -B solve.py example.json --write-proof /tmp/iq20-proof.gz
python -B solve.py example.json --replay /tmp/iq20-proof.gz
python -B solve.py example.json --separate
~~~

Each command should return the first five IDs as witnessed, with an empty unresolved list. The example uses one range answer and three weak choices. By default a checked exclusion transfers to every omission retaining the proof's signed support. The separate plan checks its own exclusions and shares witnesses. The binary shortcut applies to both plans. To obtain both a result and a ledger in a standalone Python process, use `result, ledger = solve.checked(data)`. Serve the checked result. The internal search ledger by itself is insufficient.

## Input and output

Supply JSON with a nonempty matrix `X` containing exactly four binary64 benefit coordinates per row, each in [0,1]. Array positions are the row IDs. Use a neutral opening, the fixed interval [0.5,1.5], epsilon 0.05, and 0 through 14 weak winner–loser pairs in `answers`. A pair contains two distinct zero-based integer IDs. Do not repeat an unordered pair. The solver assumes at most one mistaken comparison among the replies actually recorded. A tie can satisfy either weak direction. The input contains no free extra comparison, explicit equality, user abstention or clarification. If an interview includes abstentions or clarifications, charge those turns upstream and reduce the remaining comparison budget. Malformed or unsupported input is rejected.

Set `trusted` to true only if both the interval and the numerical features are reliable. Keep the original raw-to-benefit transformation fixed. Changing units, imputation, percentile maps, offsets, range, rows or feature order requires a fresh input and invalidates the old query. The digest checks the supplied JSON values after parsing. The caller is responsible for the upstream data and transformation.

| Status | Meaning |
| --- | --- |
| exact | Every retained row has a checked qualifying profile, and all omissions of excluded rows have been settled. |
| outer | The verified set can still contain unresolved rows. Do not remove them. |
| untrusted or insufficient_comparisons | The trust flag is false or there are fewer than two recorded replies. The service returns all IDs. |
| conflict_fallback | The solver proved all allowed histories inconsistent. Check the model and the input. The service retains all IDs for review. |
| arithmetic_fallback | A numerical or verification check failed on a fresh request. No row is excluded. |
| invalid_proof | A supplied proof could not be replayed. The CLI prints all IDs as unresolved and exits with status 2. |

The solver relies on enabled Python assertions for independent certificate checks. Never pass `-O` or `-OO`. Process termination, resource exhaustion and input/output failures require the service to fail conservatively as well. Use locally generated proof ledgers. Result witnesses are conditional on the model and are unrelated to an estimated buyer's point ranking.

## Outward rounding

For binary64 input x = a/b and power k/2 with k in {1,2,3}, let N = 2^192 a^k and D = b^k. The lower endpoint for 2^96 x^(k/2) is the integer square root of floor(N/D). Call this integer l. Use l as the upper endpoint if l²D = N, and l + 1 otherwise. Integer arithmetic covers subnormals, exact squares and dyadic denominators larger than 2^96. Subsequent refinements keep the prior outward midpoint check. A context manager supplies these endpoints to the search and replay routines and restores the historical engine's bindings afterward. The [v19 engine](../../v19/transfer/solve.py) is preserved to reproduce the earlier measurements.

## Weak comparisons and equality

Satisfying all weak edges of a directed cycle forces equality of the scores along that cycle. Removing an edge can destroy that implication. Cycle detection triggers a unit-power, uniform-weight witness test performed with exact rational comparisons on the entire catalog. It permits at most one violated answer. The solver never assumes that every cycle survives an omission.

For an entirely binary matrix, powers leave every entry unchanged. At most 16 different feature vectors exist in four dimensions. For each target x and each omission, combine the nonnegative weights, the retained weak comparisons and the constraints (21x − 20y)·w ≥ 0 for every distinct rival y. The sum of weights is one. A feasible closed polytope lies in a compact simplex, so it has a vertex. Three linearly independent tight homogeneous rows there have a nonzero cofactor vector. Pick its nonnegative orientation, divide by its sum and check every inequality. Enumerating all triples is complete even if the feasible region has zero volume. The implementation works with integer weights because the common denominator cancels. Accepted profiles may witness several targets. Replay checks each witness directly and repeats the finite enumeration. On nonbinary inputs the general procedure can still retain unwitnessed rows, including ties that its limited search cannot resolve.

## Reproduce the controls

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq20-solver-study
python -B run.py --verify --out /tmp/iq20-solver-study
python -B -m unittest discover -s . -v
~~~

[Endpoint probes](measured/bounds.csv) contain 1,081 values at three powers. [Solver cases](measured/cases.csv) include both plans and all compressed proof ledgers. Each plan resolved all five denominator probes, including the smallest positive binary64 subnormal. In the two-cycle example a single uniform witness settled all six IDs without a linear program. The earlier engine solved 2,748 LPs per plan and left six rows unresolved. The origin variant exercises the full finite test. [Archived replay](measured/archived.csv) verifies all twenty earlier Dallas and Denver four-feature trials with the repaired bounds. [Tests](test_solver20.py) include an independent exact Fourier–Motzkin feasibility calculation on 24 seeded binary catalogs, invalid input and proof rejection, and injected failure controls.

These probes and the integer rounding formula extend the supplied v19 referee diagnostics. The controls measure correctness, with no claim about runtime on larger catalogs. The [common-workload study](../bridge/README.md) measures application costs.
