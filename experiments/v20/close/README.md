# Sensitivity to the type of mistake

Run these commands here with the project Python environment. The first checks all the stored certificates. The second proposes new multipliers and checks them while regenerating the two sets of proofs.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq20-close
~~~

This implements the supplied referee's close-choice diagnostic with new per-session output and proof checks. It is a sensitivity test. Ordinary search trusts all replies. The default protected answer allows one wrong binary reply of any size. All tested histories have fourteen signs, one range [0.5,1.5], no volunteered evidence and a 0.05 tolerance.

For a chosen item a and rejected item b, the additional assumption requires 21 U(a) ≥ 20 U(b) even on the wrong answer. In one branch replace the ordinary difference by 1.05 U(a) − U(b). Every other comparison is unchanged. The mixture proof of Section 3 applies to this linear combination of power features. A proof relaxing every comparison is valid for every branch. A branch proof also covers another omission whose multiplier vanishes because the original relaxed inequality becomes stronger. A candidate is removed only when every branch is covered. Search begins with the verified unrestricted protected IDs. Only the difference from the ordinary exact answer needs new tests. Retained rows need not have witnesses under the additional assumption.

The [cases](measured/cases.csv) and [summary](measured/summary.csv) distinguish first-close reversals, third-turn close reversals and third-turn separated reversals. The third-turn controls exclude 27 ordinary fallbacks. The first-close sample includes the [alternative buyers](../../v19/robust/README.md) selected after seeing outcomes. Their counts cannot estimate error rates. A deliberately separated error violates the additional assumption. This explains the lost targets. The two compressed ledgers record the integer-checked exclusions. No timings are compared.
