# Archived comparisons

From this directory run `python3 verify.py` with Python 3.10 or newer. It checks the bundled measurements, including the serial inequality ablation by dataset and utility family, without downloads or model execution. These tables describe simulated judgments. The later proof-search experiments have separate records.

## Where to look

| Source in `sources.json` | Tables in `data/` | Scope and checks |
|---|---|---|
| L4 | `grid_iq.csv`, `grid_iod.csv` | Nine unique nonlinear IQ interviews with four or five volunteered judgments each. Reuse each IQ row for four off-grid IOD requests of 0, 5, 15 and 30 adaptive replies. IOD used 502, 1,002 or 5,002 initial answers. Of 36 runs, 18 completed and 18 reached the time limit. IQ was faster in six completed comparisons and no initialization-only comparisons. Its outer sets covered all targets by returning every row. Its empirical sets missed 586 targets across six cases. |
| ICDE | Same grid tables with `source=ICDE`, plus `icde_items.csv` and `icde_sets.csv` | T4 repeated the nonlinear grid. IQ was faster in four of 18 completed comparisons. Linear single-item hits were 3/6 for IQ and 5/6 for AA. EA hit twice on native 4D features with one training failure, and twice in three 20D cases grouped into four features. On nonlinear stress cases the counts were 9/9 for IQ and 6/9 each for AA and EA. Both linear methods used four grouped features and bounded candidates. Only IQ received volunteered judgments. |
| Serial | `serial_pairs.csv` | Original Colab CPU epoch 00001. In 153 cases with 33 recurring profiles, full point-set coverage for IQ, AMPLe and both was 29, 58 and 26 at 15 charged turns, or 29, 52 and 24 at 14 binary comparisons each. Mean warm time to the point set was 105.122 and 1.036 seconds at equal turns. IQ improved size over the range envelope on 93/99 eligible cases. Imputation precluded certification on 54 cases. |
| NYC | `nyc_interviews.csv`, `nyc_sets.csv`, `nyc_pairs.csv` | Six 17,167-row cases, five methods, one shared concurrent host. IQ, EA, AA and AMPLe all selected row index 1157, the actual optimum. EA met its linear regret test with zero replies. AA asked 11–15. IOD returned an outer set after six initial and nine adaptive answers. The original bounded IQ set had 5,722–5,737 rows. Later exact verification uses a different computation. No paired runtime passed the run's timing eligibility test. |
| ABC | `abc_pairs.csv.gz`, `cuts_15.csv`, `abc_language.csv` | Separate serial CPU study. A compares prefixes. B compares full, shared and unit powers with AMPLe. The paired tables include 153 serial, six NYC and 90 additional stress cases. C has 153 neutral serial pairs, six neutral NYC pairs and one volunteered control. The 82.42 to 0.75 second result uses only the first group and ends at point output. The corresponding means including empirical output, eligible verification and summaries are 139.02 and 57.32 seconds. |

## Reading a row

- Use a single source, case, output and budget view. Match grid rows on `source` and `source_new_run_id`. The T4 nonlinear ICDE tables reuse the T4 grid. The last L4 export reused saved timings. Keep online timing separate from projection, offline training and model setup. The ICDE notebook has no saved outputs. Its run evidence is the ZIP.
- IQ spends one response on the power interval and at most fourteen on comparisons. IOD is the paper-derived finite-grid `IOD_offgrid_paper_extension`. Its point and ranked outputs are diagnostic adapters. EA and AA natively recommend one item. A hit has relative regret at most 1/21. EA's failed fit has blank hit and regret. The linear guarantee does not extend to nonlinear truth.
- AMPLe is the linear catalog adapter to vol-mo. The 14-comparison endpoint is a prefix of the 15-comparison run. In the Serial table, the top-1 columns occur on the Top-10 records. Point and empirical sets use separate output rules. A Top-10 list cannot cover more than ten targets.
- A target satisfies `1.05 × utility ≥ optimum` with the benchmark tolerance. Paired α appears only when both sets cover every target. Blanks on misses, unavailable outputs or untimed stages are never zeroes. The cut comparison uses a 1e−12 absolute tolerance for lower, tied and higher α on unrounded jointly covered pairs. Every row of `cuts_15.csv` is checked against its corresponding group in `abc_pairs.csv.gz`.
- At 15 turns the ABC filter removed more rows than `cuts_removed` in 91/99 serial cases. That control drops preference inequalities but retains a fitted guide and candidate mask that depend on answers. It differs from the unlearned range envelope. Prefix rows, model contrasts and controls can reuse one trajectory. ABC used the supplied NYC policy checkpoint and audited historical outputs separately.

## Provenance and reproduction

`sources.json` pins all five notebook and result pairs and the historical comparison note. The note covers L4, ICDE and Serial only. `data/columns.csv` maps input ZIP members, field names, original row counts and SHA-256 values to each table. The original files are private and are unnecessary for the included checks. With the ten originals in INPUTS, use an empty output directory.

```sh
python3 extract.py INPUTS REBUILT
python3 verify.py REBUILT
```

The checker hashes the decompressed CSV content for the gzip file. It tests archived decisions and arithmetic. It does not rerun policies, reconstruct private catalogs or independently certify mathematical proofs.
