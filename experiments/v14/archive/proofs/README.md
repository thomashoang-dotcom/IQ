# Proof audit on fixed IQ interviews

The four checks below answer a question about the recorded interviews. Could a compatible utility keep a particular row within the multiplicative tolerance of the best item? The proof objects are mathematical arguments checked after the runs. They did not participate in question selection or the online filter. They supply no new timing, recommendation, coverage or evaluated-alpha measurements.

Use Python 3 with assertions enabled and NumPy. The checks passed with Python 3.12.16 and NumPy 2.3.5 on x86-64. No notebook, optimizer, GPU or network access is needed for the standalone commands. Start in this folder and choose an empty cache directory outside it with about 1.6 GB available.

```sh
python l4/materialize_local.py /tmp/iq-proof-cache
python l4/verify_l4.py /tmp/iq-proof-cache
python cones/verify_cones.py
python six/verify_partition.py
python nyc/verify_nyc.py
```

An exception or a digest mismatch invalidates the corresponding check. The L4 and cone checkers print the exact fractions saved in their respective `verified.csv` files. The six-attribute checker verifies a complete row partition and the NYC checker verifies strict signs. Rows are indexed from zero. All four checks use tolerance 1/20 and power range [1/2, 3/2].

| Folder | Inputs | What the proof establishes |
| --- | --- | --- |
| l4 | Nine original nonlinear L4 sessions, each with supplied judgments, one range response and fourteen choices | In each session a single compatible utility makes every row qualify. No row can be removed under uniform coverage of all compatible users. |
| cones | Three distinct 128-by-500 input matrices reused across 21 neutral serial sessions | Each matrix admits a strictly positive solution of the score matrix equation in the paper at unit powers. The checks also validate the recorded acyclic comparisons. The conclusion about arbitrary rankings and cutoffs uses the paper's theorem. |
| six | One neutral 500-by-6 serial session, seed 73137 | The recorded filter kept 499 rows. The exact possible count drops from 481 to 398. No fixed rival can establish 24 of the feedback-dependent exclusions. All 500 rows are classified in six/partition.csv. |
| nyc | Five simulated profiles with the same interview at seed 84031 | Checked dyadic-power enclosures give at least 42 possible rows and at most six necessary rows. |

## Optional source checks

These checks compare the included observations to the author's original exports. Keep one `IOD_New_System_Complete_Updated_v4*.ipynb` notebook and one `iod_complete_updated_v4_results*.zip` in a folder called RECORDS. Replace SERIAL.zip with the path to the serial IQ–AMPLe run archive, preserving quotation marks around paths with spaces. Reusing the cache from above verifies the same arrays and replaces the cached transcript copies with records decoded from the L4 archive.

```sh
python l4/read_counters.py RECORDS /tmp/iq-operator.csv
python l4/restore_inputs.py RECORDS /tmp/iq-proof-cache
python l4/verify_l4.py /tmp/iq-proof-cache
python cones/verify_cones.py "SERIAL.zip"
python six/verify_partition.py "SERIAL.zip"
python six/check_chords.py "SERIAL.zip"
python nyc/verify_nyc.py "SERIAL.zip"
```

The operator CSV should match `l4/l4_operator.csv`. The serial checkers use the visible feature matrix and IQ records in the original ZIP. Their standalone proofs concern the supplied observations. Matching those observations to the author's run requires the optional archives.

| Original source | SHA-256 |
| --- | --- |
| IOD_New_System_Complete_Updated_v4(4).ipynb | d335627ed546c25f2c7b59df81e8c82ed94e14dd6116140f4ae4d879ffa9d149 |
| iod_complete_updated_v4_results.zip | 404f8f8731f2812955e00c04dab6c7577d7de355f5337e922b603c741f56884e |
| IQ_AMPLe_Three_Experiments_Colab (1)(1).ipynb | 86266c794af0a56d1bab7c0fe5a12a951c825a2f3a1840bc40e59a23ba612532 |
| iq_ample_v1_full_all_results (1).zip | 9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3 |

Duplicate upload suffixes can differ. File content identifies the run. The L4 counters and serial masks come from their respective recorded protocols. This audit makes no timing comparison between protocols.
