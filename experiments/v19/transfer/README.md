# Run the full four-feature search on your catalog

This directory exposes the shared proof search outside the stored experimental fixtures. The public [bounded interface](../interface/README.md) does a different job. It limits row proposals and processes corrections separately. Here, search can refine up to 3,000 power boxes per unresolved row and branch. A result remains an outer set until every survivor has a witness.

Run these commands in this directory using the Linux environment in the root README. The first call writes a proof file to a new path, the second checks it without optimization, and the third uses separate exclusion proofs for comparison.

~~~bash
python -B solve.py example.json --write-proof /tmp/iq-demo.gz
python -B solve.py example.json --replay /tmp/iq-demo.gz
python -B solve.py example.json --separate
~~~

## Contract

Supply one JSON object following [example.json](example.json). Use an n by 4 array X of finite binary64 benefits between zero and one. Each row is a distinct zero-based ID. Each entry of answers is an ordered pair of IDs giving a weak winner and loser. The solver requires different unordered pairs, fixed features, one trusted [0.5,1.5] range, epsilon 0.05, neutral opening, and two to fourteen signed choices. Set trusted to true only when the interval and features are trustworthy. A caller must count abstentions and clarification turns before passing signed choices. This command accepts binary-only transcripts, with no separate uncharged evidence.

Choose an explicit trust setting. Untrusted inputs or insufficient comparisons retain all rows. Unsupported schemas fail validation. Strict choices, separate tie declarations, different tolerances and per-feature bounds are outside this command. The first study in the paper uses a cached mask. This public implementation starts with every row, so its times can differ. It uses the same one-error redundancy tests and proof transfer. Run each request in a separate process. Instrumentation and replay use process-global solver state.

The returned retained list is the conservative answer. A witnessed row has one verified compatible buyer in some correction. Only exact status permits describing the list as the complete possible set. A conflict fallback signals that the assumed budget could not explain the answers. If a verification error interrupts the program, discard the attempt and retain all candidates. Treat proof files as experimental records from known sources.

## Independent rental study

See [the design](PLAN.md) and run the following here.

~~~bash
python -B study.py --verify
python -B study.py --run --out /tmp/iq-rentals
~~~

[Summary](measured/summary.csv) sums the per-history median of two fresh trials in opposite orders on one logical CPU per concurrent worker. Preparation covers in-memory catalog construction, skyline and checker setup. Search includes contradiction probes, branch screening, the LPs, immediate proof validation, masks and refinement. Combined times use the sum of those stages within each trial. Histories, evaluation scores, storage and independent replay are separate. An initial concurrent pilot was interrupted to isolate workers from other timing jobs. All reported repetitions restarted on CPUs 0 through 2. No pilot measurements enter the results.

[Timing](measured/times.csv) records every trial. [Cases](measured/buyers.csv) gives one entry per buyer and plan. [Paired slack](measured/paired_alpha.csv) compares full, jointly covered outputs by city and utility family. [Proofs](measured/) include every omission test and final classification. All five distinct clean histories resolved. This study uses four-dimensional projections of two 1,000-row catalog fixtures. Its pairs differ from the six-attribute [report study](../delivery/README.md). This experiment tests transfer on more histories and matrices. It provides no evidence about human response behavior.
