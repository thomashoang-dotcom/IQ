# Two visits with personalized rental reports

This experiment extends [the distance-only workload](../../v18/reports/README.md) with actual JSON serialization. Every plan performs the same report task on its retained listing IDs. See [the fixed design](PLAN.md) for inputs and timing boundaries.

## Reproduce

Use the repository's Linux CPU environment. Run the following from this directory. The first command replays the supplied results without fitting or LP search. The other commands collect new timings in a separate directory and validate them.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq-rental-reports
python -B run.py --verify --out /tmp/iq-rental-reports
~~~

The generation script pins one CPU and sets numerical thread counts to one. To resume a new run, use the same source, software environment, CPU assignment and output path. Completed six-request blocks are written atomically, with one file for all three plans in one order. An incomplete block starts again. The output archives preserve input identities, point fits, comparison answers, confirmation of parity, hashes of the exact output bytes, the exclusion evidence and the timing breakdown. The verifier independently checks the evidence, recomputes all report payload hashes from the full set and checks every derived table. It checks logical consistency of the timer records. Wall times are observations.

## What the code computes

For each request, first determine which homes receive a report.

- **all** prepares one for every catalog ID.
- **screen** chooses 16 actual rivals by the six marginal histograms and uses outward integer rounding to check their scaled dominance at the current lower power. It starts over on return.
- **verify+screen** builds the range mask and tries 12 candidate exclusions on the first visit. On the second visit it validates the matrix, signed answers, tolerance and interval nesting, and intersects the cached mask with a fresh 16-rival screen. The masks are conservative. The procedure never requires a fitted score to justify exclusion.

Next, a fresh index contains **every** listing. The transformed coordinates are the powered benefit features multiplied by the square roots of the fitted weights. A listing never appears among its own neighbors. Distance ties at 12 decimal places are resolved by local ID. The code scans the catalog again for a tied eighth-neighbor boundary. Each retained listing produces one UTF-8 JSON line. The listing and its alternatives use zero-based matrix IDs. The record includes the fitted score, eight neighbors, their distances and fitted scores, and the six signed differences of their normalized benefits from the listing. Positive differences favor a neighbor. These normalized values do not give dollar amounts. The fitted scores have no formal membership guarantee.

The timer includes the selected plan's mask, transformation and scoring, the fresh full index, queries, deterministic tie handling, building the reports and assembling the final byte stream. Each plan starts with an empty cache shared only between its two visits. The two fits are timed once per seed and city and shared across plans. The recorded comparisons are held fixed. The benchmark excludes acquisition, network latency, disk persistence, independent audit and user wait. It measures no PDF rendering, human report review or external data service. No synthetic delays are added.

## Read the results

[Summary](measured/summary.csv) sums per-seed medians. Each input uses all six plan orders. Times are in milliseconds. The columns **first_rows** and **rows** count reports on the first and narrower requests, respectively. The first, narrow and combined values use separately calculated medians, so their rounded values need not add. **both_with_fit** includes the shared measured refits. **both_bytes** counts uncompressed JSON bytes. Each stage column covers the two visits and has its own median. The final output is retained in memory until parity checks finish.

[Visits](measured/trials.csv) and [pairs](measured/sequences.csv) contain the individual trial records. [Paired slack](measured/paired_alpha.csv) considers each input once at each visit, only for jointly covered final masks. Every buyer has linear truth while IQ can fit powers throughout the reported interval. A tie has absolute difference at most 1e-12. Inputs share catalogs and simulated profiles across requests. Treat repetitions as timing replicates.

During generation, every recipient's report must be byte-identical to that ID's report from the full list. Every distance is checked against an exhaustive scan within rounding tolerance. These tests happen outside the timer. For an independent look at the generated records, run the following in the study directory.

~~~bash
python -B - <<'PY'
import delivery as d
city,seed,_,o,X,_=next(d.old.cases())
req=d.json.loads((d.D/'measured'/f'{city}_{seed}_fits.json').read_bytes())
_,payload,_,_=d.render(X,req[0],o['matrix'],'screen',{},True)
print(payload.splitlines()[0].decode())
PY
~~~

Two pilot runs were interrupted when other experiments were discovered on the assigned logical CPU. Their completed blocks remain in the contention_pilot and contention_pilot_6 directories. The first pilot used CPU 8 and its source snapshot is driver.py.txt. The second used CPU 6. Once the other jobs moved off that CPU, the study restarted from an empty directory on CPU 6. Only this complete run contributes to the tables. All rotations are included. Other work could still affect timings on the shared host.

## Measured outcome

The table reports milliseconds summed over per-input medians for both visits, excluding the common fit. The last two columns compare only the narrower return request.

| City | Both, all | Both, screen | Both, tests and screen | Return, screen | Return, tests and screen |
|---|---:|---:|---:|---:|---:|
| London | 1,306.2 | 1,177.6 | 3,247.4 | 502.5 | 406.2 |
| Dallas | 265.5 | 222.8 | 1,120.6 | 105.3 | 63.8 |
| Denver | 250.9 | 219.7 | 1,055.6 | 104.0 | 65.7 |

Fresh screening had the lowest two-visit median on eight of nine individual inputs. Preparing every report won on London seed 73139. Reusing the twelve-test mask with a fresh screen had the lowest median on the return visit alone for all nine inputs. The extra cost of building that mask was never recovered by the second visit. In London, across the three pairs of requests, the latter plan generated 21,020 reports compared with 26,128 for screening and 30,000 when returning all. All 18 point fits converged. Every retained mask covered the true simulated targets. All shared reports matched byte for byte.
