"""Read-only release checks for the v18 studies. No numerical packages needed."""
import csv
import gzip
import hashlib
import json
import math
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median


ROOT = Path(__file__).resolve().parents[1] / "experiments"
BASE = ROOT / "v18"


def table(study, name):
    with (BASE / study / "measured" / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def groups(records, *fields):
    result = defaultdict(list)
    for r in records:
        result[tuple(r[f] for f in fields)].append(r)
    return result


def ids(text):
    return set(map(int, text.split()))


@lru_cache(maxsize=36)
def scores(index):
    return json.loads((ROOT / "transfer/cases" / f"i{int(index):02}.json").read_bytes())["scores"]


class V18Tests(unittest.TestCase):
    def check_slack(self, row):
        y = scores(row["index"])
        best = max(y)
        true = {i for i, s in enumerate(y) if 1.05 * s >= best - 1e-12}
        kept = ids(row["ids"])
        self.assertEqual(int(row.get("size", row.get("rows"))), len(kept))
        self.assertEqual(ids(row["missed_ids"]), true - kept)
        self.assertEqual(int(row["misses"]), len(true - kept))
        self.assertEqual(int(row["full"]), int(true <= kept))
        if true <= kept:
            self.assertAlmostEqual(float(row["alpha"]),
                                   max([0.] + [best - 1.05*y[i] for i in kept - true]), 12)
        else:
            self.assertEqual(row["alpha"], "")

    def test_large_catalog_deadlines_and_lp_accounting(self):
        times = table("scale", "times")
        trials = groups(times, "city", "condition", "arm", "limit")
        self.assertEqual(len(times), 48*4)
        for row in times:
            self.assertEqual(int(row["all_lp"]), sum(int(row[k + "_lp"]) for k in
                             ("row", "screen", "witness", "box")))
            self.assertEqual(int(row["unresolved"]), int(row["kept"]) - int(row["witnessed"]))
        for total in table("scale", "totals"):
            key = tuple(total[k] for k in ("city", "condition", "arm", "limit"))
            sample = trials.pop(key)
            self.assertEqual(int(total["max_kib"]), max(int(r["peak_kib"]) for r in sample))
            by_history = groups(sample, "tag")
            self.assertEqual(len(by_history), int(total["histories"]))
            for field in ("row_lp", "all_lp", "elapsed_s", "unresolved", "kept"):
                estimate = sum(median(float(r[field]) for r in g) for g in by_history.values())
                self.assertAlmostEqual(float(total[field]), estimate, 8)
        self.assertFalse(trials)
        clean = {r["arm"]:r for r in table("scale", "totals")
                 if r["city"]=="NYC" and r["condition"]=="clean" and r["limit"]=="finish"}
        self.assertEqual([float(clean[a]["row_lp"]) for a in ("omit", "omit_share")], [2646,449])
        self.assertEqual([float(clean[a]["all_lp"]) for a in ("omit", "omit_share")], [2771,574])
        self.assertEqual([float(clean[a]["kept"]) for a in ("single","omit","omit_share")], [202,434,434])

    def test_scale_membership_and_transfer(self):
        with gzip.open(BASE / "scale/measured/snapshots.gz") as stream:
            archive = json.load(stream)
        sets = {}
        for key, elements in archive["sets"].items():
            self.assertEqual(sorted(set(elements)), elements)
            self.assertEqual(key, hashlib.sha256(json.dumps(elements,separators=(",",":")).encode()).hexdigest())
            sets[key] = set(elements)
        times = groups(table("scale", "times"), "tag","condition","arm","rep")
        final = {}
        for (tag,condition,arm,rep), records in times.items():
            checkpoints = {r["limit"]:r for r in records}
            outer, seen = None, set()
            for step in ("1","5","30","finish"):
                row = checkpoints[step]
                current, known = sets[row["outer_hash"]], sets[row["witness_hash"]]
                self.assertTrue(seen <= known <= current)
                if outer is not None:
                    self.assertTrue(current <= outer)
                self.assertEqual(len(current), int(row["kept"]))
                self.assertEqual(len(known), int(row["witnessed"]))
                outer, seen = current, known
            if arm != "single" or condition == "clean":
                self.assertEqual(outer, seen)
            self.assertEqual(final.setdefault((tag,condition,arm),outer), outer)
        for (tag,condition,arm), outer in final.items():
            if arm == "omit":
                self.assertEqual(outer, final[tag,condition,"omit_share"])
        self.assertEqual(final["73141-linear","last","omit"], final["73141-linear","clean","single"])
        targets = {}
        for row in table("scale","cases"):
            kept = ids(row["retained_target_ids"])
            self.assertEqual(len(kept), int(row["targets"]))
            self.assertEqual(row["missed_ids"], "")
            self.assertEqual(kept, targets.setdefault(row["case"],kept))
            self.assertEqual(int(row["turns"]), {"range":1,"all":0}.get(row["arm"],15))
        self.assertEqual(len(targets), 8)
        for row in table("scale", "support"):
            if row["city"] == "NYC" and row["arm"]=="omit_share":
                expected = (14,59395) if row["condition"]=="clean" else (1,0)
                self.assertEqual((int(row["viable_or_undecided"]),int(row["transferred_row_branch_pairs"])),expected)

    def test_first_close_interventions(self):
        h = groups(table("close","questions"),"arm","index","condition")
        self.assertEqual(len(h),324)
        count = Counter()
        for (arm,index,condition), questions in h.items():
            base = h[arm,index,"clean"]
            first = next((int(q["question"]) for q in base if q["close"]=="1"),0)
            if first and condition=="clean":
                count[arm]+=1
            self.assertEqual([int(q["question"]) for q in questions],list(range(1,15)))
            self.assertEqual(len({tuple(sorted([q["a"],q["b"]])) for q in questions}),14)
            for j,q in enumerate(questions,1):
                if not first or j<=first:
                    self.assertEqual((q["a"],q["b"]),(base[j-1]["a"],base[j-1]["b"]))
                lo,hi = sorted(scores(index)[int(q[k])] for k in ("a","b"))
                self.assertEqual(int(q["close"]),int(1.05*lo>=hi))
                self.assertEqual(int(q["opportunity"]),int(j==first))
                expected=q["truthful"]
                if j==first and condition=="flip":
                    expected=str(-int(expected))
                if j==first and condition=="abstain":
                    expected=""
                self.assertEqual(q["recorded"],expected)
        self.assertEqual(count,{"entropy":36,"random":29,"reinforce":24})

    def test_ordinary_and_protected_costs(self):
        data = table("close","cases")
        self.assertEqual(len(data),1296)
        for row in data:
            self.check_slack(row)
            self.assertEqual(row["turns"],"15")
            if row["output"]=="protected":
                self.assertEqual((row["full"],row["exact"]),("1","1"))
            if row["protocol"]=="first":
                self.assertEqual(row["misses"],"0")
        flip = [r for r in data if r["protocol"]=="third" and r["condition"]=="flip"
                and r["output"]=="observed"]
        self.assertEqual([sum(int(r[k]) for r in flip) for k in
                          ("full","fallback","misses","lost_favorite","lost_all")],[86,27,48,10,5])
        self.assertTrue(all(r["segment"]=="separated" for r in flip if r["misses"]!="0"))
        regular=[r for r in data if r["protocol"]=="third" and r["arm"]=="entropy"
                 and r["condition"]=="flip" and r["fallback"]=="0"]
        self.assertEqual(len(regular),54)
        self.assertEqual([round(fmean(int(r["rows"]) for r in regular if r["output"]==m),2)
                          for m in ["observed","protected"]],[13.56,22.11])
        for row in table("close","edge"):
            self.assertTrue(0<Fraction(row["normalized_pair_gap"])<=Fraction(1,21))
            self.assertGreater(Fraction(row["minimum_margin"]),0)
            self.assertEqual(Fraction(row["observed_recall"]),Fraction(1,int(row["m"])+1))
            self.assertEqual(Fraction(row["protected_recall"]),1)

    def test_close_slack_denominators(self):
        paired = groups(table("close","cases"),"protocol","condition","arm","truth")
        for s in table("close","paired_alpha"):
            g=paired[s["protocol"],s["condition"],s["arm"],s["truth"]]
            eligible=groups([r for r in g if s["segment"] in ("all",r["segment"])
                             and s["status"] in ("all","fallback" if r["fallback"]=="1" else "regular")],
                            "index")
            self.assertEqual(len(eligible),int(s["eligible"]))
            pairs=[]
            for records in eligible.values():
                scores_by_method={r["output"]:r["alpha"] for r in records}
                if all(scores_by_method.values()):
                    pairs.append(tuple(float(scores_by_method[k]) for k in ("protected","observed")))
            self.assertEqual(len(pairs),int(s["joint"]))
            self.assertEqual(sum(a<b-1e-12 for a,b in pairs),int(s["protected_lower"]))
            self.assertEqual(sum(a>b+1e-12 for a,b in pairs),int(s["protected_higher"]))
            self.assertEqual(sum(abs(a-b)<=1e-12 for a,b in pairs),int(s["tied"]))
            for j,k in enumerate(("protected_alpha","observed_alpha")):
                if pairs:
                    self.assertAlmostEqual(float(s[k]),fmean(pair[j] for pair in pairs),12)
                else:
                    self.assertEqual(s[k],"")

    def test_interval_proved_losses(self):
        rows = table("interval","cases")
        control=[]
        for r in rows:
            self.assertEqual(r["turns"],"15")
            targets=ids(r["target_ids"])
            self.assertEqual(len(targets),int(r["targets"]))
            if r["guard"]=="unknown":
                self.assertEqual((r["ordinary_lb"],r["protected_lb"]),("",""))
                continue
            ordinary,protected=ids(r["ordinary_ids"]),ids(r["protected_ids"])
            self.assertTrue(protected<=ordinary<=targets)
            self.assertEqual((len(ordinary),len(protected)),(int(r["ordinary_lb"]),int(r["protected_lb"])))
            if r["inside"]=="1":
                self.assertFalse(ordinary)
            if r["buyer"]=="square_root":
                self.assertEqual((r["guard"],r["targets"]),("unit","649"))
                control.append((float(r["lower"]),len(ordinary),len(protected)))
        self.assertEqual(sorted(control),[(i/16,u,v) for i,(u,v) in enumerate(
            [(0,0),(42,11),(105,38),(165,70),(212,106),(250,131),(289,156),(318,182),(335,213)],8)])
        for r in table("interval","widen"):
            self.assertTrue(int(r["endpoint_bound"])<=int(r["with_subdivision"])<=int(r["narrow_verified"]))
            self.assertEqual(r["new_LPs_to_recheck"],"0")

    def test_filter_consistency_and_replay(self):
        data=table("interface","cases")
        for r in data:
            self.check_slack(r)
        checks=groups(data,"condition","selector","index")
        self.assertEqual(len(checks),324)
        fallback=Counter()
        for (scenario,selector,i),g in checks.items():
            answers={r["method"]:r for r in g}
            a,b,full=(answers[k] for k in ("v17","v18","full"))
            self.assertTrue(ids(full["ids"])<=ids(b["ids"])<=ids(a["ids"]))
            if a["status"]=="undecided":
                self.assertEqual((b["reason"],b["action"]),("nonlinear","apply"))
                fallback[scenario]+=1
            if scenario!="flip":
                self.assertTrue(all(r["full"]=="1" for r in g))
            if scenario=="clean" and selector=="entropy" and i in {"3","13","25"}:
                self.assertEqual((int(a["size"]),int(b["size"]),int(full["size"])),
                                 {"3":(63,44,8),"13":(63,50,8),"25":(63,52,16)}[i])
        self.assertEqual(fallback,{"clean":3,"abstain":3,"flip":27})
        misses=[r for r in data if r["method"]=="v18" and r["misses"]!="0"]
        self.assertEqual((len(misses),sum(int(r["misses"]) for r in misses)),(7,13))
        with gzip.open(BASE / "interface/measured/one_error_regressions.json.gz") as stream:
            proofs=json.load(stream)
        self.assertEqual(len(proofs["records"]),7)
        for row,log in zip(misses,proofs["records"]):
            self.assertTrue(ids(row["missed_ids"])<=set(log["retained"]))
            self.assertEqual(len(log["branches"]),14)

    def test_report_costs_and_payback(self):
        trials=groups(table("reports","trials"),"city","seed","arm","rep")
        pairs=table("reports","sequences")
        self.assertEqual(len(pairs),3*3*6*6)
        for r in pairs:
            pair=trials.pop((r["city"],r["seed"],r["arm"],r["rep"]))
            self.assertEqual({q["stage"] for q in pair},{"first","narrow"})
            for q in pair:
                self.assertEqual((q["coverage"],q["misses"]),("1","0"))
                self.assertAlmostEqual(float(q["total_ms"]),float(r[q["stage"]]),8)
                if q["stage"]=="narrow":
                    self.assertEqual(q["rows"],r["rows"])
            self.assertAlmostEqual(float(r["combined"]),sum(float(q["total_ms"]) for q in pair),8)
        self.assertFalse(trials)
        summary={}
        for r in table("reports","summary"):
            g=groups([q for q in pairs if (r["city"],r["arm"])==(q["city"],q["arm"])],"seed")
            for key in ("rows","first","narrow","combined","both_with_fit"):
                estimate=sum(median(float(x[key]) for x in rows) for rows in g.values())
                self.assertAlmostEqual(float(r[key]),estimate,8)
            summary[r["city"],r["arm"]]=r
        self.assertEqual(float(summary["London","verify+screen"]["rows"]),9966)
        for r in table("reports","payback"):
            a,b=(summary[r["city"],r[k]] for k in ("left","right"))
            initial=float(a["first"])-float(b["first"])
            saving=float(b["narrow"])-float(a["narrow"])
            self.assertAlmostEqual(initial,float(r["first_premium_ms"]))
            self.assertAlmostEqual(saving,float(r["later_saving_ms"]))
            self.assertEqual(r["hypothetical_returns"],str(math.ceil(initial/saving)) if saving>0 else "")


if __name__=="__main__":
    unittest.main()
