# A fixed interview with at most one wrong answer

The design and seeds are in plan.json. The intervention reverses one recorded answer on fixed pairs. Margin selection uses simulator scores. This is a stress test and makes no assumption about the frequency of human errors. The observed constraints may be infeasible. Every branch retains a conservative outer set.

Use these commands here for offline verification of the primary and multiplier-capped studies.

    python -B run.py --verify
    python -B cap.py measured verify 1

A fresh primary run generates profiles and writes proof records. The second command uses the same profiles and caps comparison multipliers at 64 on the new cohort. Use the same output directory for both commands.

    python -B run.py --run --out /tmp/iq16-error --workers 2
    python -B cap.py /tmp/iq16-error run 1

Each cost table counts distinct observed histories once. Case records keep the buyer and intervention labels, including duplicate histories. Timings include the observed pass and omit acquisition, range preparation, scoring and offline replay. Skipping an already covered candidate may change other exclusions. The two safe unions can differ. Read the per-case paired comparisons only where both methods cover the simulated target.
