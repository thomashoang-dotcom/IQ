# Which corrections generate work?

Read the [fixed design](PLAN.md). Run from this directory with the repository environment and Python assertions.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq20-branches
~~~

The first three rows of [the summary](measured/summary.csv) restrict admissible errors to the first one, two or four nonredundant answers. The unrestricted row uses all surviving positions from [the four-feature rental study](../../v19/transfer/measured/) and its original first trial proof files. This is a work comparison on a fixed, representable input using that study’s engine. It makes no comparison of execution time. Column viable counts branch occurrences. Each history contributes one result per condition, including the four-position history which already reaches the unrestricted answer at four. Restricting a position changes the guarantee.

[Per-history counts](measured/pairs.csv) report sizes and candidate LPs. [Checked proof multiplicities](measured/frequency.csv) group ceilings by the number of positive comparison multipliers. Each proof can cover many rows. [Work](measured/work.csv) counts transfers of individual row-branch decisions. The two plans share witnesses and return identical IDs within each restricted query. Only one transfers exclusion proofs.
