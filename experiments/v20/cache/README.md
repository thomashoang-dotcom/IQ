# Return visit on six structured features

The [design](PLAN.md) extends the supplied review of v19. Run from this directory on Linux using the project environment.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq20-cache
~~~

One process uses one logical CPU. Each [input](measured/inputs.csv) reuses the trusted original buyer mask and frozen narrower refit from [the two-visit study](../../v19/delivery/). All plans rebuild the full neighbor index. The clock covers mask lookup and filtering, feature transformation, neighbor queries and JSON encoding. Refitting, independent replay, transmission and storage are separate. All emitted payloads are checked against the corresponding lines for the whole catalog. The release includes each new range proof, all 162 [trials](measured/trials.csv) with output hashes and the [summary](measured/summary.csv). Verification replays the proof records, reconstructs the reference reports and recomputes every table. Wall times are observations.

Build is the sum of the three fresh catalog-mask creation times in milliseconds. Return times sum three per-input medians across all six orders. Payback divides this build sum by buyer_screen minus both and rounds up. It assumes repeats of these same three return requests, stable timing and fixed inputs. The count is not an observed number of visits. A new matrix, score origin, scale, interval or feature meaning requires new evidence or an explicit validity check. This benchmark uses the normalized matrices as immutable inputs.
