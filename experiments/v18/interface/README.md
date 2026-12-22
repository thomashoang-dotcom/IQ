# Public filter, exact membership and protection

IQ asks once for an interval of powers and can use up to 14 comparison turns. The response types and trusted inputs determine which proofs the service can use. The public filter returns a **conservative list**, which can be much longer than the exact possible set. The full search below is a separate experiment on prepared catalogs.

## Run one interview

From this directory, with the repository dependencies installed, run the following commands.

~~~bash
python -B compare.py --index 3 --selector entropy --condition clean
python -B compare.py --index 19 --selector entropy --condition flip
python -B compare.py --index 0 --selector random --condition abstain
~~~

[compare.py](compare.py) accepts a profile index from 0 to 35, one of the three selectors (entropy, reinforce or random) and a v17 condition (clean, flip or abstain). Indices 3, 13 and 25 reproduce the three truthful nonlinear entropy histories in which the previous public check failed to confirm consistency. The script reads the recorded questions and answers, then computes and checks the following lists.

| Output | Meaning and measured cost |
|---|---|
| Archived fitted point IDs | The estimated buyer's qualifying homes. These are displayed from a saved record. A point estimate can miss targets. |
| v17 and v18 bounded filters | Each recomputes a prior mask, checks consistency and tests at most twelve selected rows. Times include range construction. Every removal needs a proof. Remaining rows can be unresolved. |
| Full search, observed | One branch trusts the signed replies. Its measured search starts with the prior mask cached. A proved conflict restores that mask. |
| Full search, protected | A separate search takes the union over all single omissions of signed replies. A valid proof transfers only when its support survives. The script prints any extra refinement time separately. |

The full solver [checks the search ledger](../../v17/branches/audit17.py) and runs [additional checks](../../v17/adaptive/close.py) on any rows left undecided. An exact result has a witness for every retained ID and no fallback. The script reports remaining uncertainty if the solver cannot complete on a particular runtime. It accepts only the archived NYC 2023 weak-choice experiment. The larger catalog study has a [separate driver](../scale/). To regenerate the v17 interviews and both full searches for all buyers, run the following with a fresh destination.

~~~bash
python -B ../../v17/adaptive/run.py --run --out /tmp/iq-adaptive-repeat
~~~

## Use the v18 public interface

The following example runs in a new Python process with this directory on the import path. The first ID wins a weak or strict comparison. IDs are zero-based. The tolerance is 0.05. Each row contains fixed numerical benefits between zero and one. Only pass **trusted=True** if the features and the buyer's range have both been confirmed.

~~~python
import numpy as np
from public_iq import filter_catalog
from protected_iq import protect_catalog

X = np.array([[1., 0.], [0., 1.], [.25, 0.], [0., 9/64], [1., 1.]])
answers = [(0, 1, "weak"), (3, 2, "weak")]
mask, record = filter_catalog(X, answers, trusted=True, interval=(.5, 1.5))
assert record["retained"] == [4]
assert record["turns"] == 3
assert record["reason"] == "nonlinear"
again, _ = filter_catalog(X, answers, record, trusted=True)
assert np.array_equal(mask, again)
safe, log = protect_catalog(X, answers, trusted=True)
assert log["turns"] == 3
uncertain, info = filter_catalog(X, answers, interval=None)
assert uncertain.all()
~~~

Here A, B and E survive the range check. The first choice leaves A and E. The two truthful choices imply that only E qualifies. The first requires the first weight to be at least the second. The second, even under the most favorable allowed powers, requires the first weight to be at most three times the second. Thus the first weight is at most 3/4, the second at most 1/2, and E scores one. Unit powers cannot satisfy both replies. The nonlinear feasibility check avoids restoring the previous three-row range mask.

- **Trusted inputs.** By default the filter keeps everything. Unsure, malformed and unsupported intervals also keep everything. A supported interval has binary64 endpoints and lies within [0.5, 1.5]. For a narrower range, compatibility witnesses must lie inside the reported interval. Prior and row exclusions still use the entire [0.5, 1.5] interval. This trades selectivity for safety. An incorrect but plausible report can escape a consistency test. If the buyer is uncertain, withhold trust. The filter never estimates the correct interval by inspecting hidden scores.
- **Signed feedback.** A weak answer supplies one inequality, a strict answer also needs a strictly positive gap in the compatibility check, and an explicit tie imposes both weak directions. Near responses and abstentions each use one turn and supply no inequality. A weak exclusion remains sound for a strict answer.
- **Feasibility.** [public_iq.py](public_iq.py) keeps the strict-cycle, direct monotonicity and comparison-only contradiction checks. If unit powers fail, it tries at most 80 additional power vectors drawn from 0.5, 1 and 1.5 by coordinate. At fixed powers a linear program proposes nonnegative weights. The validator rounds the weights to integer masses and proves each answer by outward bounds at 96 fractional bits. The finite grid supplies witnesses only. Exclusion proofs still cover all continuous powers. A failed search is inconclusive.
- **Fallback and replay.** Read the returned status, action and reason. In ordinary mode a proven contradiction, unconfirmed feasibility or failed exclusion search restores the conservative prior mask. This mask can retain unresolved rows. A hypothetical correction vanishes only on a proven conflict. The record includes the matrix digest, ordered replies, trust setting, interval, mode and proof ledger. Supply the record to replay the decision. A changed transcript, catalog or mode fails the check.
- **One wrong weak answer.** [protected_iq.py](protected_iq.py) computes one bounded mask per omitted signed reply and takes their union. It preserves abstentions and the original turn count. This reference helper rejects strict answers and exact ties, for which dropping an answer has different semantics. If all amendments conflict, the helper returns the prior mask and reports the exhausted error budget. The timed four-plan search and the full solver use separate implementations.

## Check the evidence

~~~bash
python -B run.py --verify
python -B run.py --run --out /tmp/iq-interface-repeat
python -B run.py --verify --out /tmp/iq-interface-repeat
~~~

Use a fresh directory for independent timing. The second command can resume individual completed interviews under an identical runtime and source identity. See the [study design](PLAN.md), [environment](measured/identity.json), [session-level decisions](measured/cases.csv), [trial timings](measured/trials.csv), [summary](measured/summary.csv), [paired slack](measured/paired_alpha.csv) and [proofs](measured/proofs/). The paired rows use jointly covered cases within selector, intervention and truth family. Each contrast has 18 eligible pairs. Missing a target leaves evaluated additive slack undefined.

The two bounded filters ran twice per session in alternating order. Median latency per session includes prior construction, consistency checks, verification and recording in memory. It excludes acquisition, offline replay, scoring and storage. The full observed reference comes from [the v17 study after follow-up](../../v17/adaptive/measured/secondary_cases.csv) with a cached prior. Its timings have a different scope. Sessions reuse profiles and questions.

| Condition, 108 sessions each | v17 undecided | v18 undecided | Proved conflicts | Mean rows v17 | Mean rows v18 | Mean rows full observed |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 3 | 0 | 0 | 51.05 | 50.65 | 23.74 |
| Abstain on question three | 3 | 0 | 0 | 50.87 | 50.45 | 24.57 |
| Reverse question three | 27 | 0 | 27 | 56.22 | 52.90 | 28.81 |

All 33 previously undecided histories counted by session received a verified nonlinear witness. The three affected clean entropy sessions now retain 44, 50 and 52 homes, versus 63 each before and 8, 8 and 16 after full search. All signed truthful conditions covered every target. With one reversal, stronger use of incorrect replies can cost coverage. The earlier bounded filter missed five targets in three sessions, the new one missed thirteen in seven, and the full observed search missed 48 in 22. On [those seven v18 bounded failures](measured/one_error_regressions.json.gz), a separate post hoc [bounded protection check](protection_checks.py) kept every target and every home in the corresponding exact protected sets. This selected check gives no independent estimate of error rates or runtime.
