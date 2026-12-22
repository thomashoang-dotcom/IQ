# Fixed index cells versus checked ceilings

Does it help to choose the region after finding a certificate? The primary experiment compares ordinary dominance, a balanced k-d tree and IQ on the five distinct simulated 2024 NYC histories from the original matched study. The 2023 transfer pilot is separate. Both use one response for the power interval [0.5, 1.5], 14 frozen binary comparisons, no volunteered judgments, a 1.05 multiplier and four fixed normalized benefit coordinates. All searches require only observables. True scores are used for evaluation after proof replay.

## Run

Keep the surrounding experiment tree intact. Run these commands from this directory using the project's Linux CPU environment. The first command needs no optimization or training. Each fresh run needs a new destination. Workers are pinned to available CPU IDs and use one numerical thread each.

~~~bash
python -B run.py --verify
python -B run.py --run --smoke --out /tmp/iq-tree-preflight --workers 1
python -B run.py --run --out /tmp/iq-tree-full --workers 3
python -B run.py --verify --out /tmp/iq-tree-full
~~~

The smoke test uses one history per catalog and one trial for each configuration. The full run rotates arm order over three trials. Setup and each measured run are repeated locally, so timings differ between hosts. Verification checks the stored digest of each generating program, all proof ledgers, attempted operations and derived tables. It cannot certify how long a machine took to execute a command.

## Protocol

All arms start from the same exact range survivors. In each of two passes the first rival set consists of a single maximin row and the second contains the whole skyline. Every proposed exclusion uses the same LP grid, quantization and continuous interval checks from the NYC verifier. Real rows are visited in decreasing order of mean benefit, using the reverse of the stable ascending order. The three methods use the same compatible-profile search and power refinement. A live row is tested at most once per pass.

- **Dominance** uses an excluded real row to delete all rows below or equal to it coordinatewise.
- **Tree** builds the index from the range mask before looking at choices. The split uses the widest coordinate, first axis on ties, then the median of the stable increasing order. The main leaf limit is eight rows. Each pass visits the high child first. It skips nodes with no active rows. A witnessed descendant rules out pruning the whole node, so the search descends without charging a futile LP. For other nodes, including leaves, the verifier tests the four coordinate maxima of the original node. A failed corner test descends to the children. A successful test removes all rows below the corner across the entire catalog, including rows outside that subtree. The surviving real rows are pooled and processed in the same high-first order as the dominance arm. The corner is only a test candidate. It cannot become a rival, an interview option or a witness. The tree keeps its original bounds even if some rows are removed.
- **IQ** chooses an actual pivot and raises each coordinate as far as the archived search proposes and its continuous check permits. The original real row is the fallback. Each successful proof removes every row below its checked ceilings.

Node probes are separate from real-row attempts. Each attempt has one grid LP, although the LP sizes differ by pass. A failed exclusion may lead to a witness. An open row has neither at that point. Failed attempts do not alter the mask. The pre-refinement counts exclude the later power-box and witness work, which is included in elapsed time.

## Recorded results

The following totals weight each distinct history once. Times are sums of within-history medians in seconds. The last column adds separately timed setup per history and is a first-use estimate. It is not an observed cold end-to-end measurement.

| Catalog and rule | Histories | Row attempts | Node attempts | Failed nodes | Cached | With setup, estimated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 dominance | 5 | 1,396 | 0 | 0 | 7.593 | 23.194 |
| 2024 tree | 5 | 535 | 972 | 747 | 7.461 | 23.228 |
| 2024 IQ | 5 | 570 | 0 | 0 | 4.936 | 20.537 |
| 2023 dominance | 31 | 1,951 | 0 | 0 | 11.187 | 15.276 |
| 2023 tree | 31 | 1,825 | 570 | 538 | 12.222 | 16.318 |
| 2023 IQ | 31 | 1,679 | 0 | 0 | 11.353 | 15.442 |

Every configuration matched the archived exact IDs and had zero unresolved rows. In 2024 the tree tested 35 fewer real rows than IQ but paid for 972 node attempts, including 307 at leaves. IQ had the smallest median time on all five histories. The transfer pilot covered all 36 archived entropy sessions from NYC 2023, 31 distinct histories on a single 128-row catalog. IQ was faster than the tree on 24 histories and faster than dominance on 11. Here ordinary dominance had the smallest total time. These small fixed-catalog studies cannot establish a universal wall-time advantage.

After the primary experiment, a separate tree-only sensitivity run tested leaf limits of 2, 32 and 128 on the same five 2024 histories. The respective node and row attempt counts were 1,748 and 275, 471 and 761, and 227 and 892. Cached median sums were 7.913, 6.228 and 5.952 seconds. This is a separate timing batch. Comparing the extra index sizes with the primary controls is descriptive.

### Time and storage

Three pinned workers each prepared the catalog and index once. All arms for a given history used the same worker. The cached timer begins before processing the answers and includes LP proposals, continuous admission, mask updates, witness checks and refinement. The completion routine reports its internal core time. The separate relaxed-mixture diagnostic, file I/O, interview, independent proof replay, process startup and the outer completion bookkeeping are excluded. Cold estimates add catalog preprocessing, range classification and skyline cover preparation, plus the specific tree build only for the indexed arm. They do not include file reads or interpreter startup. Component medians need not sum to the median of the total.

The main 2024 index over 5,426 range survivors has 2,047 nodes. Across three workers its median construction time was 26.5 ms. Its Python objects and owned array buffers occupy an estimated 1,374,364 bytes using recursive object sizing without double counting. The 2023 index over 63 survivors has 15 nodes and uses 7,700 bytes. The largest observed primary worker high-water marks were 131,396 KiB for 2024 and 70,144 KiB for 2023. The same worker runs multiple methods with the index resident. Peak RSS is a process high-water mark, not per-arm incremental memory.

## Replay and files

1. The primary run is in [measured](measured/), the leaf sweep in [sensitivity](measured/sensitivity/) and the independent 2023 pilot in [pilot](measured/pilot/). The environment and per-worker preparation records include source hashes and timing boundaries. The summary files distinguish internal probes, leaf-corner probes, pooled row tests, accepted cuts and failures. The trials files also include raw timings, execution order and proof digests. The totals files aggregate the summaries.
2. Each compressed proof record stores both successful and failed attempts in order. Later repetitions must match the first ledger digest. The replay rebuilds the tree with independent Python sorting, checks the full topology digest and every visited corner, validates all exclusion inequalities by interval arithmetic, checks witness profiles, reproduces masks and validates the final refinements and IDs. It replays outcomes of failed LP attempts as no state change, without rerunning the optimizer. The 2023 pilot uses the archived 128-row catalog specialization in a separate process so it cannot affect 2024 verification.
3. The quality and paired slack files use all six 2024 simulated buyers and all 36 2023 entropy profiles, retaining shared histories for evaluation only. Every arm returns identical IDs, so each family's jointly covered slack is common to every method. Each pair is a tie within 1e-12. A missed target leaves slack undefined. These are certified results, distinct from fitted predictions.
4. The benchmark imports the frozen NYC implementations in [v14/nyc](../../v14/nyc/), [cert23](../../cert23/) and the data in [transfer](../../transfer/). No precomputed answer is used to guide pruning. The checker compares with the archived output only after replay.

## Why one ceiling can still beat this particular index

The construction uses two benefits. Put c = 21/20, t = 1/c², r = 1/(100m), δ = r/(100m), and yᵢ = .92 + ir for i = 1,…,m. Add A = (1, 0), B = (1−δ, .4), uᵢ = (t + r/8, yᵢ − r/2) and xᵢ = (t − ri/(4m), yᵢ). The reply is A at least as good as B. Every cloud row passes the range test on the second coordinate alone. All rows except xᵢ have a common strict witness at unit weight on the first coordinate and power 1/2. In particular B's first coordinate exceeds t.

For the corner z = (t − r/(4m), 1), put all rival mass on A and set the answer multiplier to 5. The first coordinate's residual is at least c²r/(8m) − 7.5δ > 0 using 1 − √(1−s) ≥ s/2 and 1 − (1−δ)^p ≤ 1.5δ. The second is at least 5(.4)^1.5 − c > 0. Thus a single checked ceiling covers all xᵢ.

The cloud's horizontal spread is at most 3r/8 and consecutive vertical positions differ by r/2. Nodes with an anchor and any cloud row have still larger vertical spread. Every split is vertical in the sense of sorting by the second coordinate. Every nonsingleton node therefore contains a witnessed row. Its fixed corner cannot be excluded. The xᵢ are mutually incomparable, so a successful singleton or real-row pivot covers at most one. This establishes the separation only for fixed widest-spread cells plus ordinary real-row dominance. It does not cover regrouping active descendants, extending a successful row bound, or arbitrary indexes. It concerns existence of a certificate, not guaranteed discovery by the grid LP.

[construction.py](construction.py) checks the inequalities with rational arithmetic at nine m values through 1,024 and five leaf limits. It checks the actual splitter against the exact tree. The [45 checks](measured/construction.csv) are regression tests accompanying the argument.
