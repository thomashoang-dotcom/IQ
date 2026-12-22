# NYC 2023 · How the choice of questions affects verification

This experiment separates two issues. Does giving the eight auxiliary fits more iterations change membership when the answers are fixed? Does it change the next question and the final verified set when answers are gathered adaptively?

## Run or check the study

Use the Python environment in the repository. From this directory, run the following command to check the supplied cases, audit each proof with the independent NYC checker, and regenerate all tables in memory. No network, GPU or external model is used.

~~~sh
python -B run.py --verify
~~~

Run a new experiment using a separate output path. Reissue the same command after an interruption to resume at complete case and proof boundaries. Use the same sources, inputs, packages, CPU affinity and worker count for a resume. The collector verifies these identities before resuming and saves each result by atomic replacement. Partial simulated interviews restart at their original seeds.

~~~sh
python -B run.py --run --out /tmp/iq-v16-selector --workers 2
python -B run.py --verify --out /tmp/iq-v16-selector
~~~

Use one to three workers. The reference run used three single-threaded CPU processes sharing logical CPUs 3–5. The trial environment, source hashes and design are in [environment.json](measured/environment.json). The frozen selector and simulator come from the original [transfer study](../../transfer/README.md). Both original learner and policy digests are checked at import. No policy training or independent human interviews took place.

## Design

The 128 visible rows all belong to the same transformed NYC 2023 sample. Each of 18 independent seeds, 912001 through 912018, generates one weight vector used with both linear and nonlinear simulated truth. Each learner has access to the same power range of 0.5 to 1.5, and fits separate continuous powers in both conditions. The simulator answers comparisons using the hidden preference. Its oracle scores otherwise enter only the evaluation. One power-range answer and 14 pairwise responses are charged. No volunteered preferences, ties or abstentions occurred. The template interface used the connected-components fallback. The main fit always has up to 80 iterations.

1. **Fixed histories.** Replay the 108 original interviews from [transfer/cases](../../transfer/cases) at auxiliary iteration limits of 12 and 80. Keep the 14 pairs and their answers, learner seed and bootstrap stream fixed. Only the fitted outputs need recomputation since the verifier depends on the catalog and transcript alone. Original membership records remain in [cert23/measured](../../cert23/measured).
2. **Adaptive interviews.** Use the same eligibility check in both normal proposal and fallback for entropy, REINFORCE and uniform random selection. Ignore pairs with identical feature vectors. Skip the pair if all four benefit coordinates favor the same item by more than 1e−7 each. For a positive feature gap d and a power in [0.5,1.5], the transformed gap is at least d/2 below power 1 and at least d to the power 1.5 at or above 1. Consequently, under all simplex weights the rule only skips clear wins outside the simulator’s 1e−12 tie tolerance, or identical rows. Keep pairs that can tie because coordinates coincide. Filtering applies before insertion into the pool, bounded at 32 pairs and 384 draws before deterministic fallback. The fallback returns an empty pool if no eligible comparison remains. The fixed-length study then halts rather than fabricating a response. Every recorded interview filled the budget. All listing IDs remain available as output rows. The altered pool also changes RNG consumption. The comparison does not isolate a causal effect of removing obvious questions alone.
3. **Proofs.** On the 216 adaptive histories, compute one low-mean-first checked ceiling search through refinement for each distinct ordered transcript. All use the same catalog, range, tolerance and neutral opening. Reuse only an identical transcript. Save the proof log for each, then check exclusions, witnesses and refinement objects with the [independent replay routines](../../cert23/verify23.py). For a nonempty unresolved set the result would remain an outer set. All 98 distinct measured histories reached exact membership.

## Measured results

All 216 fixed-history point score vectors had the same digest as their corresponding original. Increasing the auxiliary iteration cap eliminated 792 out of 864 reported final optimizer failures in the 108 fixed-history cases. Four empirical unions changed, despite unchanged point scores. On the adaptive rerun all auxiliary optimizers reported convergence at cap 80. Convergence alone gives no guarantee that the implied choice probabilities are calibrated.

| Adaptive selector | Auxiliary cap | Fitted point F1 | Full point coverage | Exact rows, mean | Exact F1 | Final optimizer failures out of 288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entropy | 12 | .806 | 19/36 | 15.86 | .466 | 288 |
| Entropy | 80 | .812 | 20/36 | 15.33 | .470 | 0 |
| REINFORCE | 12 | .707 | 15/36 | 24.89 | .315 | 280 |
| REINFORCE | 80 | .708 | 17/36 | 24.44 | .316 | 0 |
| Random | 12 | .622 | 11/36 | 31.67 | .266 | 256 |
| Random | 80 | .625 | 10/36 | 31.44 | .263 | 0 |

Every exact output covered all targets. The paired profile bootstrap averages both truth conditions within a weight block and resamples 18 blocks with replacement 20,000 times, PCG64 seed 523121. At cap 80 the entropy exact output kept 9.11 fewer rows on average than REINFORCE, with an exploratory 95% percentile interval of 6.42 to 11.92 fewer. In the entropy arm alone the change from cap 12 to 80 altered 14 histories and 10 exact sets. Its mean size change was −0.53 rows, with an interval from −1.39 to +0.11. The exploratory intervals describe sensitivity to simulated profiles on this one catalog, with no adjustment for multiple comparisons. They do not measure variability across cities or users in practice.

## Read the records

- [Per-case measurements](measured/cases.csv) and [group summaries](measured/summary.csv) separate fitted point sets, empirical unions and checked membership. A history digest addresses its proof file in [proofs](measured/proofs). Point estimates, weights, answers and per-round diagnostics are in the compressed JSON files under [fixed](measured/fixed) and [adaptive](measured/adaptive).
- [Pairs](measured/pairs.csv) and [paired alpha](measured/paired_alpha.csv) keep truth families separate. For each output, compute evaluated alpha only when both methods retain every true target. The worst positive gap among returned nonmembers then determines the value. Blank entries denote ineligible comparisons because a target was missed. The absolute tie tolerance is 1e−12.
- [Profile sensitivity](measured/sensitivity.csv) reports left minus right differences in F1 and size, percentile limits, and leave-one-block-out means. Profile-level counts for “both” compare averages within a weight block.
- The point stage timer includes the template interview, feature processing, optimization, pair selection and point scoring, excluding simulated response wait, summary generation, proof search and data I/O. The empirical stage follows the earlier wrapper and includes its incremental union calculation. The separate verification stage starts with a prepared catalog and range mask, excludes independent proof replay, and reports the one recorded solve for the corresponding history. Fixed-history timers measure fitting only. Never sum a repeated measurement over output types or interpret history reuse as independent timing trials. All timings are descriptive.
