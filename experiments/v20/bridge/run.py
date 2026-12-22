"""Run the one-visit study or replay its serialized reports and proof ledgers."""
import argparse
import importlib.util
import gzip
import json
import statistics as st
from pathlib import Path

from measure_bridge import ARMS, CITIES, D, E, generate, kernel, m, np, report, solve, sources, study

spec = importlib.util.spec_from_file_location("public20", E/"v20/solver/solve.py")
public = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public)

def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def ordinary_ids(data,proof):
    x,h = solve.validate(data)
    with kernel.use_enclosures():
        m.v.check.ROWS = range(len(x))
        cx = m.finish_check.Checker(x,proof["cover"])
        closed,found = solve.audit.replay(x,set(range(len(x))),m.v.bounds(x),cx,[h],proof)
    t = len(proof["ops"])
    ids = np.flatnonzero(closed>t).tolist()
    assert ids==np.flatnonzero(found<=t).tolist()==proof["outer"]==proof["seen"]
    return ids

def verify_ids(data,X,r,cache):
    arm,p = r["arm"],r["proof"]
    if arm=="all":
        assert p=={}
        return list(range(len(X)))
    if arm=="screen":
        expected,rivals = report.old.screen(X,.5)
        assert rivals==p["ids"] and len(set(rivals))==16
        # Independent integer implementation of the 16 witness inequalities.
        low = (X*(1<<20)).astype(np.int64)
        mask = np.ones(len(X),bool)
        for j in rivals:
            mask[np.all(441*(low+1) < 400*low[j],axis=1)] = False
        assert np.array_equal(mask,expected)
        return np.flatnonzero(mask).tolist()
    assert p["arm"]==arm and p["input_sha"]==solve.digest(data)
    stamp = [event[0] for event in p["ops"]]
    assert 0<=p["screen"]<=p["first"]<=p["seconds"]<=r["filter"]/1e9
    assert stamp==sorted(stamp) and all(p["screen"]<=t<=p["seconds"] for t in stamp)
    # Replay once per identical mathematical ledger. Only timing fields are dropped.
    key = solve.digest({**{k:v for k,v in p.items() if k not in
        ("screen","first","seconds","prep_s","search_s","environment","ops")},
        "ops":[event[1:] for event in p["ops"]]})
    if key not in cache:
        if arm=="single":
            cache[key] = ordinary_ids(data,p)
        else:
            check = public.replay(data,p)
            assert check["status"]=="exact" and not check["unresolved"]
            cache[key] = check["retained"]
    return cache[key]

def score(city,history,group,arm,ids):
    rows = []
    S = set(ids)
    for seed,truth,y in group:
        gap = y.max()-1.05*y
        T = set(np.flatnonzero(gap<=1e-12).tolist())
        misses = len(T-S)
        alpha = None if misses else max([0.]+[float(gap[i]) for i in S-T])
        rows.append(dict(city=city,history=history,seed=seed,truth=truth,arm=arm,
            turns=15,range_turns=1,comparisons=14,volunteered=0,
            targets=len(T),target_ids=" ".join(map(str,sorted(T))),rows=len(S),fraction=len(S)/len(y),
            recall=len(T&S)/len(T),precision=len(T&S)/len(S),misses=misses,full=int(not misses),
            alpha=alpha,alpha_reason="missed targets" if misses else ""))
    return rows

def paired(buyers):
    for city in CITIES:
        for truth in ("linear","nonlinear"):
            for plan in ("single","omit","screen","all"):
                def lookup(arm):
                    return {(r["history"],r["seed"]):r for r in buyers if
                            (r["city"],r["truth"],r["arm"])==(city,truth,arm)}
                A,B = lookup(plan),lookup("omit_share")
                assert A.keys()==B.keys() and len(A)==2
                keys = [k for k in A if A[k]["full"] and B[k]["full"]]
                diffs = [B[k]["alpha"]-A[k]["alpha"] for k in keys]
                def avg(table):
                    return st.mean(table[k]["alpha"] for k in keys) if keys else None
                yield dict(city=city,truth=truth,other=plan,eligible=len(A),joint=len(keys),
                           other_alpha=avg(A),protected_alpha=avg(B),
                           protected_lower=sum(t< -1e-12 for t in diffs),
                           tied=sum(abs(t)<=1e-12 for t in diffs),
                           protected_higher=sum(t>1e-12 for t in diffs))

def check_history(out,city,key,data,group):
    tag = key[:10]
    X = np.array(data["X"])
    h = [dict(i=a,j=b,answer=1) for a,b in data["answers"]]
    assert len(h)==14 and data["trusted"] and data["interval"]==[.5,1.5]
    archived = read(E/"v19/transfer/measured"/f"{city}-{tag}-0-omit_share.gz")
    assert archived["input_sha"]==solve.digest(data) and archived["outer"]==archived["seen"]
    trials,byarm,cache = [],{},{}
    ref_fit = None
    for rep in range(len(ARMS)):
        batch = read(out/f"{city}-{tag}-{rep}.gz")
        assert batch["input_sha"]==solve.digest(data) and batch["rep"]==rep
        assert tuple(r["arm"] for r in batch["batch"])==ARMS[rep:]+ARMS[:rep]
        for pos,r in enumerate(batch["batch"]):
            arm,fit,p = r["arm"],r["fit"],r["proof"]
            assert fit["turns"]==15 and fit["volunteered"]==0 and fit["history"]==h
            assert fit["learner_seed"]==19 and (fit["lower"],fit["upper"])==(.5,1.5)
            assert min(fit["weights"])>=0 and abs(sum(fit["weights"])-1)<1e-10
            assert all(.5<=p<=1.5 for p in fit["powers"])
            label = {k:v for k,v in fit.items() if k!="fit_ms"}
            if ref_fit is None:
                ref_fit = label
                ref,_ = report.reference(X,fit,True)
            assert label==ref_fit
            assert r["fit_ns"]+r["select_render_ns"]==r["full_ns"]
            assert 0<fit["fit_ms"]<=r["fit_ns"]/1e6
            assert 0<r["total"]==sum(r[k] for k in report.PHASES)<=r["select_render_ns"]
            assert all(r[k]>=0 for k in report.PHASES)
            ids = verify_ids(data,X,r,cache)
            assert ids==r["ids"]==byarm.setdefault(arm,ids)
            mask = np.zeros(len(X),bool)
            mask[ids]=True
            assert r["mask"]==report.hashmask(mask) and r["rows"]==len(ids)
            payload = b"".join(ref[i] for i in ids)
            assert (len(payload),report.sha(payload))==(r["size"],r["payload"])
            counts = [sum(a>0 for a in op[-1]) for op in p.get("ops",[]) if op[3]=="cut"]
            trials.append(dict(city=city,history=tag,rep=rep,position=pos,arm=arm,
                status="exact" if arm in ("omit","omit_share","single") else "superset",
                rows=len(ids),payload_bytes=r["size"],payload_sha256=r["payload"],
                converged=int(fit["converged"]),row_lp=p.get("tests",0),
                viable=sum(q is None for q in p.get("conflict",[])),ceilings=len(counts),
                answer_uses=sum(counts),max_support=max(counts,default=0),
                transferred=p.get("transferred",0),fit_ms=r["fit_ns"]/1e6,
                selection_ms=r["filter"]/1e6,render_ms=(r["total"]-r["filter"])/1e6,
                select_render_ms=r["select_render_ns"]/1e6,full_ms=r["full_ns"]/1e6))
    assert byarm["omit_share"]==byarm["omit"]==archived["outer"]
    assert set(byarm["single"])<=set(byarm["omit"])<=set(byarm["screen"])<=set(byarm["all"])
    buyers = [r for a in ARMS for r in score(city,tag,group,a,byarm[a])]
    assert all(r["full"] for r in buyers)
    return trials,buyers

FIELDS = ("rows","payload_bytes","row_lp","viable","ceilings","answer_uses","max_support",
          "transferred","fit_ms","selection_ms","render_ms","select_render_ms","full_ms")

def audit_fixtures(data):
    """The ordinary constructor uses the v19 grid only on these fixed inputs."""
    values = {v for row in data["X"] for v in row}
    assert max(v.as_integer_ratio()[1] for v in values)<=2**96
    for x in values:
        for (lo,hi),(a,b) in zip(m.g.power_bounds(x),kernel.power_bounds(x)):
            assert lo==a<=b<=hi<=lo+1

def report_tables(out,save=False):
    identity = json.loads((out/"identity.json").read_bytes())
    assert identity["sources"]==sources() and identity["plans"]==list(ARMS)
    assert len(identity["environment"]["affinity"])==identity["environment"]["threads"]==1
    trials,buyers,histories,summary,thresholds = [],[],[],[],[]
    for city in CITIES:
        jobs = study.make(city)
        for key,(data,group) in jobs.items():
            audit_fixtures(data)
            times,scores = check_history(out,city,key,data,group)
            trials.extend(times)
            buyers.extend(scores)
            for arm in ARMS:
                seq = [r for r in times if r["arm"]==arm]
                assert sorted(r["position"] for r in seq)==list(range(len(ARMS)))
                assert len({r["payload_sha256"] for r in seq})==1
                med = {k:st.median(r[k] for r in seq) for k in FIELDS}
                histories.append(dict(city=city,history=key[:10],arm=arm,**med))
        for arm in ARMS:
            medians = [r for r in histories if (r["city"],r["arm"])==(city,arm)]
            totals = {k:sum(r[k] for r in medians) for k in FIELDS if k!="max_support"}
            row = dict(city=city,arm=arm,histories=len(medians),repetitions=len(ARMS),**totals)
            print(city,arm,totals["rows"],"reports,",round(totals["select_render_ms"],2),
                  "ms selection + reporting,",round(totals["full_ms"],2),"ms including fit")
            summary.append(row)
        totals = {r["arm"]:r for r in summary if r["city"]==city}
        shared = totals["omit_share"]
        avoided = totals["screen"]["rows"]-shared["rows"]
        cost = shared["select_render_ms"]-totals["screen"]["select_render_ms"]
        assert avoided>0
        thresholds.append(dict(city=city,screen_extra_reports=avoided,
            shared_increment_ms=cost,ms_per_avoided=cost/avoided,
            full_savings_fraction=1-shared["full_ms"]/totals["omit"]["full_ms"]))
    assert len(trials)==125 and len(buyers)==40
    groups = list(paired(buyers))
    for name,rows in (("trials",trials),("buyers",buyers),("histories",histories),
                      ("summary",summary),("thresholds",thresholds),("paired_alpha",groups)):
        study.save(out,name,rows,save)
    print("Checked all 125 payloads against full reports, both protected ID sets, ordinary proofs and 8 buyers.")

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run",action="store_true")
    g.add_argument("--verify",action="store_true")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    if args.run:
        if not args.out:
            p.error("Provide --out for a new run.")
        if args.out.resolve().is_relative_to(D):
            p.error("Use a separate directory outside the supplied study.")
        generate(args.out)
    report_tables(args.out or D/"measured",args.run)
