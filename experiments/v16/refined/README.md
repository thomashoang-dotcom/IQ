# Full refinement after a last-answer reversal

Use `python -B run.py --verify` to recheck the stored proof branches and recompute all tables. Use `python -B run.py --run --out /tmp/iq16-refined --workers 3` for a fresh CPU search. A restarted search can reuse saved branches on the same configuration.

This study uses the 36 original NYC 2023 entropy sessions and 24 fixed profiles recorded in the neighboring robust study. The pair sequence is fixed. We reverse the last reply and then process that observed history and each of its 14 possible single corrections. The last correction recovers the clean history. Content hashes identify identical histories. Each distinct history is solved once. Branch times are summed when estimating the search cost of a union. They exclude shared range preparation and replay.

The cases table reports coverage, witnessed rows and unresolved rows. A union is exact only when every surviving row has a checked witness in some branch. An exact union under uncertainty can include rows outside a particular buyer's target. The paired alpha file separates truth families and only scores jointly covered cases. The experiment does not estimate behavior under adaptive reinterviewing.
