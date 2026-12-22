# When can one mistaken answer matter?

This experiment follows [the study plan](PLAN.md) on 128 sales in New York City in 2023. The simulator checks each pair at the moment of asking it. A pair is close if 1.05 times the lower score reaches the higher score. On the first such pair the simulator reverses the answer or abstains exactly once. The acquisition policy cannot see the scores, the intervention condition or the impending trigger. The runs describe responses to a prescribed intervention. They do not estimate human error probabilities.

## Reproduction

Run these commands from this directory on Linux with the release dependencies and Python assertions enabled. The first command checks every first-close proof and all paired summaries. The second performs four fast standard-library regressions. The last two measure a new job and validate it. Use a fresh output directory for a new measurement.

~~~bash
python -B run.py --verify
python -B test_close.py -v
python -B run.py --run --out /tmp/iq18-first-close --workers 3
python -B run.py --verify --out /tmp/iq18-first-close
~~~

The [recorded run](measured/design.json) used CPUs 3–5 on a shared Linux host, three processes and one numerical thread per process. The command defaults to two processes. Use the same runtime, worker count, inputs, code and output directory to resume. Each completed profile and each completed signed history is a checkpoint. An interrupted unit restarts from its recorded seed. The driver repeats the original trajectory checks before taking measurements. The existing v17 verification stage separately replays the proofs behind the archived third-reply analysis.

## What was run

Each of 18 weight draws appears with both linear and nonlinear utility. Random, REINFORCE and entropy selection use the same catalog, seeds, eligible pairs, template wording, neutral opening, graph implementation with connected components and 80-iteration auxiliary fit budget as the previous adaptive study. A range response specifies [0.5, 1.5]. Every interview then pays for 14 comparisons, including abstentions. The wrapper removes a blank from later graph context, skips its fit update and omits it from the proof constraints. The pair remains unavailable for later selection.

The [interviews](measured/interviews/) contain 324 newly generated trajectories including the 108 controls and 108 scheduled interventions of each kind. Selection runs again after the altered reply. We check all 4,536 proposal pools, the prefix through the affected pair, the random selector's indices and the actual oracle response at each comparison. The clean runs reproduce the archived point scores within numerical tolerance and the same output IDs. [Question records](measured/questions.csv) give the actual pair, oracle reply, recorded choice and trigger. A blank answer is an abstention.

| Selector | First close opportunity | No close pair | Changed later pairs after reversal, sessions | Changed later pairs after abstention, sessions |
| --- | ---: | ---: | ---: | ---: |
| Entropy | 36 | 0 | 36 | 36 |
| REINFORCE | 24 | 12 | 24 | 24 |
| Random | 29 | 7 | 27 | 24 |

In two random sessions the first close pair occurred on question 14. The 19 sessions with no close comparison had unchanged responses in all three schedules. They contribute no intervention evidence. The other 89 sessions represent 420 qualifying-home occurrences per schedule. The 89 reversals produced 75 distinct signed histories and the 89 abstentions produced 72. The four-feature catalog and paired utility draws are shared across conditions.

## Search and outcomes

The observed solver takes every signed answer as correct. On a verified contradiction it restores all 63 range survivors and gives none credit as an answer-dependent witness. The protected solver unions all single omissions with sharing. An abstention leaves 13 signed answers and thus 13 branches for one additional potential error. These are full solver experiments. The separate bounded public filter can have a different fallback policy.

[Proof records](measured/proofs/) and [verified history totals](measured/histories.csv) describe one solve per output per distinct signed history. The plans use the [same engine](../../v17/branches/search17.py) as v17. Their order alternates by history. Time includes contradiction checks, row LPs, immediate proof checks, sharing and refinement with the range mask resident. The engine allows up to 3,000 boxes per refinement search. The [independent checker](../../v17/branches/audit17.py) validates continuous signs and witness coverage offline. The [additional search](../../v17/adaptive/close.py) runs only for nonfallback open rows. One [extra witness](measured/followup.csv) took about 0.087 seconds for a clean protected entropy session. All triggered reversals and abstentions resolved during their timed pass. Both observed and protected outputs kept all 420 targets in each schedule. No first-close condition required a fallback. The activated subset differs by selector.

| Triggered sessions only | Observed mean homes | Protected mean homes | Observed median verification s | Protected median verification s |
| --- | ---: | ---: | ---: | ---: |
| Clean | 22.09 | 30.54 | 0.255 | 0.587 |
| First close reversal | 19.82 | 29.53 | 0.267 | 0.641 |
| First close abstention | 24.53 | 32.54 | 0.245 | 0.637 |

Acquisition, fitting, classification, data preparation, scoring, simulated wait, storage and independent replay are outside verification times. A session median can reuse the time of a shared history. Repeated sessions and the two matched truths are dependent. Timing on another machine can vary. The fitted point estimate and empirical union have their own [uncertified results](measured/empirical.csv). Coverage of a simulated buyer and proof of an exact answer are separate tests.

## Finding comparisons

- [Session records](measured/cases.csv) contain observed and protected IDs, losses, timing and status. The field **fallback** on either output always indicates whether its paired observed method restored the range. **lost_favorite** means the output contains none of the buyer's maximizers. **lost_all** means it contains no qualifying row. **best_loss** measures the fractional shortfall of the best surviving score.
- [Summary](measured/summary.csv) uses **protocol=first** for the new experiment and **protocol=third** for the historical fixed-third intervention. For the first protocol, **segment=trigger** and **unreached** separate the activated sessions from those with no close pair. The clean controls carry the same grouping as their paired interventions. For the third protocol, **close** and **separated** distinguish the third pair's score gap. The column **status** takes **all**, **regular** or **fallback** based on observed fallback. Aggregates overlap their strata. Never sum across them.
- **timed** fields report the primary pass. **median_s** is median timed verification alone. **median_final_s** adds follow-up work. **mean_rows** uses final IDs. **median_total_s** also adds the point stage. The recorded follow-up seconds count a history once within a group. Use [paired alpha](measured/paired_alpha.csv) within a selector, condition, stratum and truth family. The eligible count includes misses. Evaluated additive slack is defined only for full coverage. Means and lower, tied and higher counts use jointly covered pairs with absolute tolerance 1e-12.
- The [fixed-question totals](measured/fixed_lps.csv) count one copy of the deterministic row LP count per history across three trials in the earlier final-reply study. Its measured medians are independent of the new timings. The [v17 adaptive archive](../../v17/adaptive/measured/) supplies the third-reply comparison and its own clean controls.

The third response reversal lost 48 qualifying-home occurrences. All arose among the 90 sessions with a separated pair. Ten lost every favorite, and five lost every target. The other 18 reversed a close pair and lost no targets. Across all 36 historical entropy reversals the ordinary mean of 25.92 includes nine 63-home fallbacks. Among the other 27 the mean rises from 13.56 to 22.11 with protection. With truthful replies the ordinary and protected entropy means are 15.33 and 21.33. The protected output trades additional rows and work for a conditional guarantee.

## Exact counterexample

Zero observed misses on these close reversals gives no general guarantee. [Exact fraction checks](edge.py) use A = (1,0), B = (0,1) and D = (1,q²). Let ε = 1/20, c = 1 + ε, true powers 3/2 and weights proportional to (r,1), with 1 < r < c and ε < q³ < εr. The tiny example takes r = 26/25 and q = 10/27. A beats B by less than the allowed factor c. The true best score is proportional to r + q³. A qualifies. Reversing the pair requires the second weight to be at least the first. The score of D is then at least the first weight plus q³ times the second for every allowed power. This is strictly greater than c times A's score. The wrong reply still admits equal weights.

The [sweep](measured/edge.csv) tries r = 1 + 2^(-j) for j in 5, 10, 20 and 40. It takes q as the lower dyadic approximation to the cube root of ε(1+r)/2 at j+10 fractional bits. Replace A by m rows of the form ((1−i/d)²,0) including A itself, with i = 0,…,m−1 and d = 2^(j+22). Every one qualifies under the true profile. Each is dominated by A and becomes impossible under the reversal. D remains possible. Thus observed recall equals 1/(m+1), reaching 1/1001 in the sweep. This mathematical construction uses exact fractions. In the smallest gaps a binary64 catalog can merge distinct coordinates, and the simulated interview tolerance can treat a difference as a tie.
