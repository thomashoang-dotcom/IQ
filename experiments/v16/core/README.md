# Proof interface and regression

Use `python -B run.py --verify` here to replay the bundled independent range masks. Use `python -B run.py --run --out /tmp/iq16-core` to regenerate the range proposals in a new directory. The test includes the exact threshold, one step on either side, the all-zero catalog, a simulated solver failure, strict comparisons, equalities, near answers and abstentions. An inconclusive proposal leaves the row eligible. The parser counts one range response and at most 14 subsequent turns.

The range table compares the new masks with the archived decisions on 28 matrices. The order table gives equal weight to each distinct matrix and history at the 36-LP checkpoint. It reuses measured v15 orders. New experimental timings in other directories apply to the respective checked implementations used there.
