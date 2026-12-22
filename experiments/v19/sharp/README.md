# One close error after a full interview

This extends the supplied three-home diagnostic to fourteen comparisons of disjoint pairs. All homes are nondominated. Weights proportional to (2,1) with both powers one generate the truthful interview. Reversing only the first pair gives a transcript that another profile explains strictly, with weights proportional to (1,48−6δ) and powers (3/2,1). For that second profile the exact protected set has precision 1/n. For the first profile the ordinary exact set has zero recall.

The experiment uses exact rational coordinates, integer square roots and 192 fractional bits for outward bounds on the alternate scores. It tests all chosen gaps for 29 and 1,002 homes. The additional 13 pairs use 26 distinct interior points at t = i / (8(m−2)), m = n−1 and i from 1 to 26. The first pair uses t = 0 and 1. Run the following here.

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq-full-interview
~~~

These are analytic controls under the exact target definition. No evaluation tolerance is used. The bounded float-input program may retain unresolved rows. The result applies to the specified interviews. It does not force arbitrary adaptive policies to pose these questions. The first and second buyers each supply one range answer and fourteen comparisons. The selected comparisons would give identical recorded replies if the first buyer reversed the first answer and the second answered truthfully.
