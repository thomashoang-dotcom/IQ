# IQ experimental companion · v14

**IQ: Interactive Inference Loop Engineering Query for Multi-Dimensional Preference Learning**

The public-facing manuscript and LaTeX sources are separate. This private working package contains normalized data, simulated interviews, the frozen learner, new implementation code, timed runs, proof objects, checks and earlier case tables. It does not include a license to redistribute all underlying source data. Check the input licenses and author details before making any release public.

## Start here

Use a Linux CPU environment with Python 3.12 and the versions in requirements.txt. Use assertions. For the paper figure run python plot.py verification.pdf from this directory. The self-contained notebook distributed separately embeds this same ZIP. Its default mode repeats one NYC discovery, and its verify mode checks all new proof families. The full mode also reruns policy comparisons and timings. Wall-clock values depend on the machine. For an audit without timing new experiments, use the commands below. Each parenthesized line starts at this directory.

    (cd nyc && python -B proof/verify.py && python -B check.py && python -B finish_check.py && python -B paired_check.py && python -B evaluate.py --output recomputed)
    (cd batch && python -B test_rejection.py && python -B report.py results && python -B review_downstream.py results)
    (cd skip && python -B verify.py)
    (cd boxes && python -B boxes.py --output rerun)
    (cd acquisition && python -B certify.py measured --check && python -B report.py measured)
    (cd archive && python -B verify.py && python -B proofs/six/verify_partition.py && python -B proofs/nyc/verify_nyc.py)

The folders include study-specific instructions. SHA256SUMS covers the supplied files before reruns. Inspect the input and environment records before comparing any changed numerical outputs. The proof procedures are specialized to the documented ranges, tolerances and input formats. An incomplete search never justifies discarding a row.

## Map from paper to evidence

| Manuscript | Location | Unit of observation |
|---|---|---|
| §§2–3, 7.1 and 7.2 | nyc/proof, nyc/results, nyc/metrics, nyc/finish, nyc/paired | One development transcript and six paired cases, from five other transcripts |
| §7.3 | batch/results | 54 structured rental interviews on 27 matrices plus one controlled case. The timed nearest-neighbor task uses six of the rental sessions |
| §7.4 | archive/proofs/six, boxes/results, skip/results | Exact 500-row partition, manufactured grids, three neutral catalogs and nine large nonneutral histories |
| §§7.5–7.7 | archive/provenance_gpu, archive/provenance_nyc, archive/provenance_serial | Earlier archived protocols with distinct scopes. No archived GPU or Qwen timings were regenerated in this revision |
| §7.8 | acquisition/measured | 18 rental and six 500-attribute interviews. Each adaptive policy obtains its own replies |
| Figure 2 | plot.py | Median NYC checkpoints and aggregated rental prefix counts |

The original result ZIPs and original GPU notebooks are not duplicated. Their exact file digests and provenance appear in archive/source_files.csv. The historical CPU v4 study is kept outside these comparisons. Existing numerical outputs labeled certified_outer in archived source schemas are numerical estimates. Their names do not imply that they passed the new independent proof checks. Empirical unions and point fits have no coverage guarantee. Evaluated additive slack is conditional on joint coverage and the specified utility scale. Do not interpret profile reuse as independent replication.

The five new modules and their recorded results require no language-model download and no cloud credentials. The archived case tables retain outcomes when another method is stronger, histories that failed to finish and cases where evaluation is undefined. The separate mathematical proof logs do not measure the original online response time.
