# What changes after an early mistake?

This study reuses 36 simulated buyers on a 128-home NYC 2023 catalog, with 18 weight draws and both truth families. It compares the filtered random, REINFORCE and entropy selectors using 80 auxiliary iterations. The range response specifies [0.5, 1.5] and the threshold multiplier is 1.05. Buyers supply no unsolicited evidence. Each session uses the original feature view, the template engine, connected components and the original seeds.

## Run or check

Keep this directory in its original experiment tree. Run from here on Linux using the supplied numerical environment. Two processes with one numerical thread each ran the measurements on CPUs 5 and 6. A fresh invocation uses the CPUs made available by the host.

~~~bash
python -B run.py --verify
python -B test_adaptive.py -v
python -B run.py --run --out /tmp/iq17-answer-change --workers 2
python -B run.py --verify --out /tmp/iq17-answer-change
~~~

Fresh executions accept external output directories. Repeating the command checks identities and reuses completed cases. The case is the unit of recovery. The quick tests describe this exact release. Verification replays the submitted proof records, reconstructs targets and metrics, checks trajectory diagnostics, and recomputes the CSV tables. Fresh execution also regenerates questions and measures new wall times. Allow for machine-dependent timing. Keep the pinned versions for deterministic policy replay.

## Interview design

The clean condition uses the archived v16 trajectories. The intervention is fixed before inspecting any gaps. On the third pair, reverse the answer or charge an abstention. Ask the next 11 questions adaptively. Each of 216 new interviews still costs exactly 15 turns including the range. An abstention consumes one turn and the pair cannot recur. It supplies no fit update, graph observation or verifier constraint. The simulator produces no ties on these questions. Inside the legacy wrapper, the unused zero value temporarily carries an abstention. The wrapper skips that update and records a null response. The two scenarios deliver 14 or 13 signed answers. Hidden scores supply only simulated replies and evaluation.

Random selects a uniform **index** in a pool of 32 eligible pairs. The fitted model helps construct that pool for all selectors. For 75% of the first-item proposals in expectation, the item is drawn from the fitted leaders and ensemble favorites. Consequently the same random index can select a different pair after the fit changes. A separate repeat of all 324 trajectories matched the pair sequences, fitted scores and output IDs. All three conditions shared the first three pairs. In the random arm the chosen indices matched on all 14 turns for each buyer. We checked every pair against the previously asked pairs, including the abstention.

The [question records](measured/questions.csv) compare each slot to its own clean condition. The [gap summary](measured/gaps.csv) measures close comparisons by 1.05 times the lower oracle score reaching the higher score within a pair. This diagnostic threshold supplies no estimate of human error. Entropy, REINFORCE and random chose 249, 33 and 53 close pairs, respectively, among 504 clean questions each.

## Evidence for each output

- **Point and empirical.** Fitted near-optimal IDs and the empirical union use the 80-iteration fitting rule. These outputs have no proof status.
- **Observed.** Treat every signed reply as correct. A certified contradiction returns the 63 range survivors. All those rows are marked unresolved with respect to the answer-dependent task. No exactness is claimed for a fallback. Failure to prove a contradiction does not justify deleting a branch.
- **Protected.** Omit one signed reply at a time on the questions actually asked and take the union. The [shared engine](../branches/search17.py) transfers exclusions only where their answer supports remain valid. This is equivalent to allowing at most one binary error under weak preferences. For an abstention the protection applies to the remaining 13 answers. Correcting an answer never reconstructs the questions an alternative policy might have asked.

Each distinct signed history is solved once per verification policy. Two policies on 220 histories supply all verification records. A single witness in any surviving branch settles the row for the union. Excluding the row requires every branch to exclude it or be impossible. The continuous search uses at most 3,000 boxes per row and branch, with additional dyadic resolution limits. [Independent replay](../branches/audit17.py) validates the signs, assignments and masks.

## Primary and secondary checks

The [primary summaries](measured/summary.csv) preserve the original search. After an early reversal, protected execution covered all targets and was exact in 107 of 108 sessions. Random left two rows unresolved. With clean replies, protection left one entropy row unresolved. The observed method left two rows open for one REINFORCE history shared by two buyers, in addition to 27 range fallbacks.

A separate post hoc [extension](close.py) tried four additional seeded starts per open row and remaining branch. It then permitted a one-unit rival weight on an otherwise empty rival list and rechecked the complete continuous bounds. The solver quantizes proposals on a scale of 10^12. [A further check](zero.py) removed that one-unit term as well as the pivot term and directly certified each of the four affected subboxes solely from the comparison multipliers. [Extra checks](measured/secondary_checks.csv) distinguish four exclusions from one new witness. This follow-up changed no missed-target counts. Keep the original and secondary costs separate.

| After reversal, 36 sessions per policy | Observed coverage | Range fallbacks | Missed targets | Protected mean size after follow-up | Protected exact after follow-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entropy | 29 | 9 | 11 | 21.42 | 36 |
| REINFORCE | 24 | 3 | 29 | 33.56 | 36 |
| Random | 33 | 15 | 8 | 37.31 | 36 |

The protected output after the follow-up was exact in all 324 sessions under the error model. A set can be exact for the recorded answers yet miss targets for a buyer who gave a wrong answer. The 81 observed, nonfallback reversal sets illustrate this distinction. With an abstention alone all 108 observed sets were exact and covered the targets. Mean sizes were 17.06, 23.19 and 33.47 in the table's order.

## Timings and matching

[Primary cases](measured/cases.csv) and [follow-up cases](measured/secondary_cases.csv) include zero-based IDs. Stage time for a point or empirical output measures acquisition and fitting through that result. For verified outputs it measures proof search and checks on a resident range mask. The sum column adds the point-stage time once for verified outputs. Clean acquisition times are archived. Search times for all conditions were measured afresh. The secondary stage adds the individual extra search times. Offline replay, comparison of trajectories, preparation, scoring, I/O, simulated response wait and template summary generation are separate. Session medians count each session and can reuse a search observation for an identical signed history.

Read [paired alpha](measured/paired_alpha.csv) or [follow-up paired alpha](measured/secondary_alpha.csv) within each truth family. Each contrast has 18 eligible pairs. Values and lower, tied, higher counts use only jointly covered pairs. A miss leaves alpha undefined. The absolute tie tolerance is 1e-12. The benchmark targets agree with strict numerical evaluation of the inclusive cutoff without the additive tolerance. This is a fixed-catalog simulation with shared weight draws and a fixed intervention position.
