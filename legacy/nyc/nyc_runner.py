"""Run independent, identity-checked NYC sessions and keep paired evidence."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import threading
import shutil
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

import numpy as np

METHODS = ("IQ", "IOD", "EA", "AA", "AMPLe")
PUBLIC_RANGE = (0.5, 1.5)


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def encoded(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".write-", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_bytes(path, encoded(data) + b"\n")


def read_json(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def writer_lock(path):
    """Kernel releases a POSIX advisory lock on disconnect or process exit."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another notebook is writing to {path.parent}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def array_id(x):
    arr = np.ascontiguousarray(x, dtype="<f8")
    h = hashlib.sha256(arr.tobytes())
    h.update(encoded(arr.shape))
    return h.hexdigest()


def environment():
    packages = {}
    for name in ("numpy","scipy","pandas","matplotlib","torch","swiglpk","cvxpy","qpsolvers","osqp","clarabel","scs","highspy","networkx","igraph","leidenalg","transformers","bitsandbytes","accelerate","threadpoolctl"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((ln.split(":",1)[1].strip() for ln in info.read_text().splitlines() if ln.startswith("model name")),cpu)
    gpu = None
    if shutil.which("nvidia-smi"):
        import subprocess
        p=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],capture_output=True,text=True,timeout=10)
        gpu=p.stdout.strip() if p.returncode==0 else None
    return {"python":platform.python_version(),"platform":platform.system(),"architecture":platform.machine(),
            "cpu":cpu,"gpu":gpu,"packages":packages,"workers":1,"numeric_threads":1}


def preset(name):
    if name not in {"smoke", "pilot", "scale", "full"}:
        raise ValueError("Choose smoke, pilot, scale or full")
    smoke = name=="smoke"
    return {"protocol":"nyc-five-v1","preset":name,"sizes":([32] if smoke else [500] if name=="pilot" else [17167] if name=="full" else [500,5000,10000,15000]),
            "catalog_seed":202412,"profiles":([73137] if smoke else [73137,73139,73141]),"families":["linear","nonlinear"],
            "learner_seed":91273,"epsilon":0.05,"power_range":list(PUBLIC_RANGE),"max_turns":15,
            "iod_adaptive_questions":9,"episodes":(3 if smoke else 256),"train_turn_cap":(10 if smoke else 60),
            "train_seconds":(35 if smoke else 180),"online_seconds":60,"max_candidates":(24 if smoke else 192),
            "ample_sampling":"smoke" if smoke else "reference","iq_backend":"template",
            "opening":"neutral","holdout_count":128}


def catalog_for(n, catalog_seed, holdout_count):
    if n==17167:
        from nyc_full_catalog import full_catalog_for
        return full_catalog_for(catalog_seed=catalog_seed, holdout_count=holdout_count)
    from nyc_data import load_catalog
    # Reserve the tail of one full permutation so held-out sales are disjoint
    # from every nested catalog in the experiment.
    X, ids, names = load_catalog(None, seed=int(catalog_seed))
    ids = [str(x) for x in ids]
    if not 10 <= n <= len(ids)-holdout_count:
        raise ValueError(f"Choose a size from 10 to {len(ids)-holdout_count} inclusive")
    X = np.asarray(X, dtype=np.float64)
    if X.shape!=(len(ids),4) or not np.isfinite(X).all() or np.min(X)<0 or np.max(X)>1 or len(set(ids))!=len(ids):
        raise ValueError("NYC catalog failed the frozen feature/row-ID check")
    X.setflags(write=False)
    return X[:n], ids[:n], list(names), X[-holdout_count:], ids[-holdout_count:]


def profile(seed, family, d):
    # Same weights at both curvatures, profile RNGs independent of learner RNGs.
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),68297]))
    w=rng.dirichlet(np.ones(d))
    varied=rng.uniform(*PUBLIC_RANGE,size=d)
    if family not in {"linear","nonlinear"}:
        raise ValueError("Unknown utility family")
    return w, np.ones(d) if family=="linear" else varied


def utility(x,w,p):
    return np.power(x,p) @ w


def make_respondent(method,scores,weights,ids,range_response,max_turns,journal_path):
    """The adapter receives only a callable answer channel and authorized responses."""
    ledger=[]
    journal_path=Path(journal_path)
    def write(events):
        if len(ledger)+len(events)>max_turns:
            raise RuntimeError(f"{method} attempted to exceed its {max_turns}-turn budget")
        ledger.extend(plain(events))
        atomic_json(journal_path,ledger)
    # A process can stop between writing the simulator receipt and committing
    # the native learner journal. Read a previous answer only for the same case.
    prior_answers={}
    if method=="IQ":
        for earlier in journal_path.parent.parent.glob("attempt-*/answers.json"):
            if earlier==journal_path:continue
            for row in read_json(earlier):
                if row.get("type")=="pair":
                    prior_answers[(row["id_a"],row["id_b"])]=row["answer"]
    def pair(i,j):
        if isinstance(i,(bool,np.bool_)) or isinstance(j,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or not isinstance(j,(int,np.integer)):
            raise ValueError("A pair must contain two integer catalog positions")
        i,j=int(i),int(j)
        if i==j or not(0<=i<len(ids) and 0<=j<len(ids)):
            raise ValueError("Invalid catalog comparison")
        cached=prior_answers.get((ids[i],ids[j]))
        if cached is None:
            delta=float(scores[i]-scores[j])
            answer="tie" if delta==0.0 else "A" if delta>0 else "B"
        else:
            answer=cached
        write([{"turn":len(ledger)+1,"type":"pair","i":i,"j":j,"id_a":ids[i],"id_b":ids[j],"answer":answer,"origin":"recovered_receipt" if cached is not None else "simulator"}])
        return answer
    if method=="IQ":
        write([{"turn":1,"type":"range","answer":list(range_response)}])
    if method=="IOD":
        def initialize_iod():
            if ledger: raise RuntimeError("IOD initialization must occur exactly once before comparisons")
            from utility_compare.continuous_iod import simulate_iod_initial_feedback
            out=simulate_iod_initial_feedback(weights,range_response)
            order=out["mass_order"]
            events=[{"turn":1,"type":"range","answer":list(out["power_range"])},
                    {"turn":2,"type":"swing_calibration","reference":int(out["reference"])}]
            for j in range(len(order)):
                events.append({"turn":len(events)+1,"type":"attribute_swing","attribute":j,
                               "rank":order.index(j)+1,"reference":out["reference"],
                               "answer":[out["ratio_lower"][j],out["ratio_upper"][j]]})
            if len(events)!=out["questions_total"]:raise ValueError("IOD initial count mismatch")
            write(events)
            return out
        pair.initialize_iod=initialize_iod
    return pair,ledger


def validate_submission(result,ids,method=None,key14=False):
    if not isinstance(result,dict): raise TypeError("An adapter must return a result dictionary")
    status=result.get("status")
    if not isinstance(status,str) or not status:raise ValueError("Method status is required")
    complete=status in {"ok","completed","success"}
    required={"IQ":{"point_set","top10","empirical_set","certified_outer","range_envelope","return_all","no_feedback_outer"},
              "IOD":{"certified_outer"},"AMPLe":{"point_set","top10","empirical_set"},"EA":{"top10"},"AA":{"top10"}}
    outputs=result.get("outputs",{})
    if method in required and set(outputs)-required[method]:
        raise ValueError("Unexpected output scope for "+method)
    if "return_all" in outputs and set(outputs["return_all"])!=set(range(len(ids))):
        raise ValueError("Return-all control is incomplete")
    for name in ("charged_turns","comparisons","clarifications","ties","range_responses","initialization_questions"):
        value=result.get(name)
        if value is not None and (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0):
            raise ValueError("Invalid count: "+name)
    if complete and method in required:
        if not required[method].issubset(result.get("outputs",{})):raise ValueError(f"Missing required {method} output")
        if method!="IOD" and result.get("recommendation") is None:raise ValueError(f"No {method} recommendation")
    for k,v in result.get("timing",{}).items():
        if isinstance(v,(float,int,np.number)) and (not np.isfinite(v) or v<0):raise ValueError("Invalid endpoint time: "+k)
    for field,items in result.get("outputs",{}).items():
        if items is None:
            if complete:raise ValueError("Missing completed set")
            continue
        if field=="top10" and len(items)!=min(10,len(ids)):raise ValueError("Top-10 adapter returned an invalid list length")
        if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or not 0<=int(v)<len(ids) for v in items):
            raise ValueError(f"Invalid row IDs in {field}")
        if len(set(items))!=len(items):raise ValueError(f"Duplicate row in {field}")
    rec=result.get("recommendation")
    if rec is not None and (isinstance(rec,(bool,np.bool_)) or not isinstance(rec,(int,np.integer)) or not 0<=int(rec)<len(ids)):
        raise ValueError("Invalid native recommendation")
    if "scores" in result and result["scores"] is not None:
        arr=np.asarray(result["scores"],dtype=float)
        if arr.shape!=(len(ids),) or not np.isfinite(arr).all():raise ValueError("Fitted score vector is invalid")
    if result.get("checkpoint14") is not None:validate_submission(result["checkpoint14"],ids,method,True)


def accounting(ledger):
    pairs=sum(x["type"]=="pair" for x in ledger)
    return {"charged_turns":len(ledger),"comparisons":pairs,"adaptive_comparisons":pairs,"clarifications":0,"initialization_turns":len(ledger)-pairs,
            "range_responses":sum(x["type"]=="range" for x in ledger),
            "ties":sum(x.get("answer")=="tie" for x in ledger),"abstentions":0,"volunteered_judgments":0}


def call_adapter(method,X,ids,ask,config,workdir):
    if method=="IQ":
        from nyc_iq import run_iq
        return run_iq(X,ids,ask,config,workdir)
    if method=="IOD":
        from nyc_iod import run_iod
        return run_iod(X,ids,ask,config,workdir)
    if method=="AMPLe":
        from nyc_ample import run_ample
        return run_ample(X,ids,ask,config,workdir)
    from nyc_icde import run_icde
    return run_icde(method,X,ids,ask,config,workdir)


def run_method(path,method,X,ids,oracle,w,cfg,case_identity,root,retry,*,invocation=None):
    path.mkdir(parents=True,exist_ok=True)
    pointer=path/"current.json"
    if pointer.exists():
        commit=read_json(pointer)
        saved=path/commit["file"]
        if commit["identity"]!=case_identity or file_sha(saved)!=commit["sha256"]:
            raise ValueError(f"Invalid saved result in {path}")
        result=read_json(saved)
        if result.get("method")!=method or result.get("case_identity")!=case_identity:raise ValueError("Method identity mismatch")
        validate_submission(result,ids,method)
        if not retry or result.get("status","ok") in {"ok","completed","success"}:
            return result,True
    attempt=path/("attempt-"+uuid.uuid4().hex[:12])
    attempt.mkdir()
    atomic_json(attempt/"started.json", {"identity":case_identity,"method":method,"started_utc":datetime.now(timezone.utc).isoformat()})
    ask,ledger=make_respondent(method,oracle,w,ids,cfg["power_range"],cfg["max_turns"],attempt/"answers.json")
    public={k:v for k,v in cfg.items() if k not in {"families","profiles","catalog_seed","sizes","holdout_count"}}
    public.update(seed=cfg["learner_seed"],cache_dir=str(root/"offline_policies"/method))
    started_utc=_utc()
    start=time.perf_counter()
    try:
        if method=="IQ":
            public["iq_progress_path"]=str(path/"native_progress.json")
            public["iq_progress_identity"]={"case_identity":case_identity,"method":"IQ"}
            public.setdefault("iq_model_dir",str(Path(os.getenv("IQ_NYC_MODEL_CACHE",str(root.parent/"model-cache")))/"Qwen3-8B"))
        result=call_adapter(method,X,ids,ask,public,attempt)
        if method=="IQ" and result.get("transcript"):
            # The native durable trace includes answers restored after a disconnection.
            # Verify it against independent simulation and this invocation's suffix.
            full=[ledger[0]]
            for e in result["transcript"][1:]:
                i,j=int(e["i"]),int(e["j"])
                diff=oracle[i]-oracle[j]
                answer="A" if diff>0 else "B" if diff<0 else "tie"
                if answer!=e["answer"]:raise ValueError("Restored IQ answer disagrees with the simulated user")
                full.append({"turn":len(full)+1,"type":"pair","i":i,"j":j,"id_a":ids[i],"id_b":ids[j],"answer":answer})
            keys=lambda events:[(x["i"],x["j"],x["answer"]) for x in events]
            heard=keys(ledger[1:])
            if len(full)>15 or (heard and keys(full[1:])[-len(heard):]!=heard):
                raise ValueError("The simulator and IQ journal disagree")
            ledger[:]=full
            atomic_json(attempt/"answers.json",ledger)
        validate_submission(result,ids,method)
        if result.get("charged_turns") is not None and result["charged_turns"]!=len(ledger):
            raise ValueError(f"{method} reported a different charge count than the durable ledger")
        trace=[(int(t["i"]),int(t["j"]),t["answer"]) for t in result.get("transcript",[]) if "i" in t and "j" in t]
        heard=[(e["i"],e["j"],e["answer"]) for e in ledger if e["type"]=="pair"]
        if result.get("status") in {"ok","completed","success"} and trace!=heard:
            raise ValueError(f"{method} transcript disagrees with the respondent")
        if method=="AMPLe" and result.get("checkpoint14",{}).get("transcript")!=result.get("transcript",[])[:14]:
            raise ValueError("AMPLe checkpoints do not share the same answer prefix")
        if method=="IOD" and "method" in result:
            result["implementation_name"]=result["method"]

        if result.get("status") in {"ok","completed","success"}:
            if method=="IOD" and not any(x["type"]=="swing_calibration" for x in ledger):raise ValueError("IOD did not initialize")
            if method=="AMPLe" and (len(ledger)!=15 or not result.get("checkpoint14")):raise ValueError("Incomplete AMPLe reference trajectory")
    except Exception as ex:
        result={"status":"failed","outputs":{},"recommendation":None,"transcript":[],"timing":{},
                "diagnostics":{"exception":type(ex).__name__,"message":str(ex),"traceback":traceback.format_exc()}}
    result.setdefault("timing",{})["method_wall_s"]=time.perf_counter()-start
    if method=="AMPLe":
        for item in (result,result.get("checkpoint14",{})):
            if item.get("timing",{}).get("point_output_seconds") is not None:
                item.setdefault("timing_scopes",{}).update(online_point_s="warm_to_point_set_wait_excluded",online_top10_s="warm_to_top10_wait_excluded")
    if method=="IOD" and result.get("timing",{}).get("online_seconds") is not None:
        result.setdefault("timing_scopes",{})["online_outer_s"]="warm_to_outer_set_wait_excluded"
    if invocation is not None:
        mode=cfg["execution_mode"]
        recovery=result.get("diagnostics",{}).get("recovery",{})
        result["execution"]={"invocation_id":invocation,"mode":mode,"process_id":os.getpid(),
                             "started_utc":started_utc,"ended_utc":_utc(),
                             "elapsed_wall_s":result["timing"]["method_wall_s"],
                             "measurement_origin":"resumed_native" if recovery.get("origin")=="resumed" else "fresh",
                             "resource_scope":"shared concurrent host" if mode=="parallel" else "one active method process"}
        # Distinct concurrent lanes have different, overlapping resource contention.
        # Keep stage times and endpoint names while preventing serial matched-speed claims.
        if mode=="parallel":
            for measurement in (result,result.get("checkpoint14",{})):
                for field,scope in list(measurement.get("timing_scopes",{}).items()):
                    measurement["timing_scopes"][field]=f"{scope} [concurrent {method} process]"
    result["answer_ledger"]=ledger
    result["charges"]=accounting(ledger)
    if result.get("checkpoint14"):
        result["checkpoint14"]["charges"]=accounting(ledger[:14])
        result["checkpoint14"]["answer_ledger"]=ledger[:14]
    result.update(method=method,case_identity=case_identity)
    obj=attempt/"result.json"
    atomic_json(obj,result)
    atomic_json(pointer,{"file":obj.relative_to(path).as_posix(),"sha256":file_sha(obj),"identity":case_identity})
    return plain(result),False


def heldout_measurements(iq,Xtest,w,p):
    fit=iq.get("fit_parameters",{})
    if fit.get("weights") is None or fit.get("powers") is None:return None
    target=utility(Xtest,w,p)
    rows=[]
    for stage,wh,ph in (("prior",np.ones_like(w)/len(w),np.ones_like(p)),("final",np.array(fit["weights"]),np.array(fit["powers"]))):
        pred=utility(Xtest,wh,ph)
        e=pred-target
        rows.append({"stage":stage,"heldout_n":len(e),"utility_rmse":float(np.sqrt(np.mean(e**2))),
                     "pair_gap_rmse":float(np.sqrt(np.mean((e[::2]-e[1::2])**2))),
                     "weight_l1":float(np.abs(wh-w).sum()),"power_rmse":float(np.sqrt(np.mean((ph-p)**2)))})
    return rows


def evaluate_saved(run_dir):
    with writer_lock(Path(run_dir)/"run.lock"):
        return _evaluate_saved(run_dir)


def _evaluate_saved(run_dir):
    from nyc_metrics import score_case,report
    import pandas as pd
    run_dir=Path(run_dir)
    manifest=read_json(run_dir/"manifest.json")
    scored=[]
    learning=[]
    receipts=[]
    summary_path=run_dir/"latest_invocation.json"
    invocation=read_json(summary_path) if summary_path.exists() else {}
    origins={}
    if invocation:
        event_file=run_dir/"invocations"/invocation["id"]/"events.jsonl"
        if event_file.exists():
            for line in event_file.read_text().splitlines():
                e=json.loads(line)
                if e["event"]=="session_finished":
                    origins[e["case_id"],e["method"]]=e["origin"]
    for cid in manifest["planned_cases"]:
        folder=run_dir/"cases"/cid
        header=folder/"case.json"
        if not header.exists():
            if (folder/"evaluation.json").exists():raise ValueError("Missing case identity receipt in this run. Use the notebook version that created it.")
            continue
        frozen=read_json(header);meta=frozen["case"]
        if meta["run_id"]!=manifest["run_id"] or meta["case_id"]!=cid:raise ValueError("Evaluation identity mismatch")
        ref=read_json(folder/"oracle.json")
        if digest(ref)!=frozen["oracle_digest"]:raise ValueError("Oracle integrity check failed")
        result={}
        for method in METHODS:
            ml=folder/method;ptr=ml/"current.json"
            if not ptr.exists():continue
            current=read_json(ptr);obj=ml/current["file"]
            if current["identity"]!=frozen["case_identity"] or file_sha(obj)!=current["sha256"]:
                raise ValueError("Saved result failed its identity/checksum verification")
            result[method]=read_json(obj)
            if result[method].get("method")!=method or result[method].get("case_identity")!=current["identity"]:
                raise ValueError("Method result is filed under a different method or case")
            obj_result=result[method];execution=obj_result.get("execution",{});dia=obj_result.get("diagnostics",{})
            receipts.append({"case_id":cid,"method":method,"status":obj_result.get("status"),"charged_turns":obj_result["charges"]["charged_turns"],
                             "execution_mode":execution.get("mode"),"process_id":execution.get("process_id"),
                             "started_utc":execution.get("started_utc"),"ended_utc":execution.get("ended_utc"),
                             "elapsed_wall_s":execution.get("elapsed_wall_s"),"measurement_origin":execution.get("measurement_origin"),
                             "invocation_origin":origins.get((cid,method)),
                             "iq_backend":dia.get("variant") if method=="IQ" else None,
                             "wording_mode":dia.get("wording_mode") if method=="IQ" else None,
                             "model_generation_calls":dia.get("model_usage",{}).get("generation_calls") if method=="IQ" else None})
        scored.append(score_case(meta,ref["scores"],result,manifest["config"]["epsilon"]))
        catalog=read_json(run_dir/"catalogs"/f'n{meta["n"]}.json')
        if digest([meta,frozen["oracle_digest"],catalog["ids"]])!=frozen["case_identity"] or array_id(catalog["X"])!=meta["catalog_hash"]:
            raise ValueError("Frozen catalog failed its identity check")
        if array_id(catalog["holdout_X"])!=meta["holdout_hash"] or digest(catalog["holdout_ids"])!=meta["holdout_ids_hash"]:
            raise ValueError("Held-out measurement data changed")
        probe=heldout_measurements(result.get("IQ",{}),np.asarray(catalog["holdout_X"]),np.asarray(ref["weights"]),np.asarray(ref["powers"]))
        if "schedule" in manifest:
            hashes={m:read_json(folder/m/"current.json")["sha256"] for m in result}
            atomic_json(folder/"evaluation.json",{"case":meta,"run_id":manifest["run_id"],"case_id":cid,
                        "case_identity":frozen["case_identity"],"oracle_digest":frozen["oracle_digest"],"method_sha256":hashes,"learning":probe})
        for row in probe or []:
            learning.append({"case_id":cid,"family":meta["family"],"n":meta["n"],"holdout_source":meta.get("holdout_source"),**row})
    out=run_dir/"report"
    out.mkdir(exist_ok=True)
    if scored:report(scored,out)
    pd.DataFrame(learning).to_csv(out/"heldout_learning.csv",index=False)
    pd.DataFrame(receipts).to_csv(out/"case_status.csv",index=False)
    atomic_json(out/"execution_summary.json",{"run_id":manifest["run_id"],"planned_cases":len(manifest["planned_cases"]),
                "evaluated_cases":len(scored),"planned_method_results":len(manifest["planned_cases"])*len(manifest["methods"]),
                "recorded_method_results":len(receipts),"statuses":dict(Counter(r["status"] for r in receipts)),
                **({"invocation":invocation} if invocation else {})})
    return read_json(out/"execution_summary.json")


def export_run(root):
    root=Path(root)
    with writer_lock(root/"run.lock"):
        return _export_locked(root)


def _export_locked(root):
    output=root.parent/(root.name+"-results.zip")
    with tempfile.NamedTemporaryFile(dir=root.parent,suffix=".zip",delete=False) as tmp:
        target=Path(tmp.name)
    try:
        with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for obj in sorted(root.rglob("*")):
                rel=obj.relative_to(root)
                if obj.is_file() and obj.name!="run.lock" and not obj.name.startswith(".write-"):
                    z.write(obj,rel.as_posix())
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:raise ValueError("Result archive verification failed")
        os.replace(target,output)
    finally:target.unlink(missing_ok=True)
    return output


def open_saved(path,base):
    """Open an existing result directory or restore a results ZIP into a fresh directory."""
    from pathlib import PurePosixPath
    path=Path(path).expanduser().resolve()
    if path.is_dir() and (path/"manifest.json").is_file():
        return path
    if not path.is_file():raise FileNotFoundError("Choose an existing result directory or exported ZIP")
    target=Path(base)/"restored"/file_sha(path)
    if (target/"manifest.json").is_file():return target
    target.parent.mkdir(parents=True,exist_ok=True)
    with writer_lock(target.parent/(target.name+".lock")):
        if (target/"manifest.json").is_file():return target
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            candidate=Path(scratch)/"run";candidate.mkdir()
            with zipfile.ZipFile(path) as z:
                reported=set()
                for item in z.infolist():
                    rel=PurePosixPath(item.filename)
                    if (rel.is_absolute() or ".." in rel.parts or "\\" in item.filename
                            or item.filename in reported or ((item.external_attr>>16)&0o170000)==0o120000):
                        raise ValueError("Unexpected member in result archive")
                    reported.add(item.filename)
                    if item.is_dir():continue
                    dst=candidate.joinpath(*rel.parts);dst.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(item) as src,dst.open("wb") as out:shutil.copyfileobj(src,out)
            if not (candidate/"manifest.json").exists():raise ValueError("Choose a NYC experiment results ZIP")
            os.replace(candidate,target)
    return target


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _schedule_config(cfg,mode,workers):
    cfg=dict(cfg)
    mode=mode or cfg.get("execution_mode","parallel")
    requested=cfg.get("max_workers",2) if workers is None else workers
    if mode not in ("serial","parallel") or type(requested) is not int or not 1<=requested<=len(METHODS):
        raise ValueError("Choose serial or parallel execution and 1–5 worker processes")
    if mode=="parallel" and requested==1: mode="serial"
    cfg.update(execution_mode=mode,max_workers=1 if mode=="serial" else requested)
    if cfg["epsilon"]!=0.05 or tuple(cfg["power_range"])!=PUBLIC_RANGE or cfg["max_turns"]!=15:
        raise ValueError("This protocol uses epsilon=.05, range [.5,1.5] and at most 15 charged turns")
    for field in ("families","profiles","sizes"):
        if not cfg[field] or len(set(cfg[field]))!=len(cfg[field]):
            raise ValueError(f"Missing or duplicated {field}")
    if set(cfg["families"])-{"linear","nonlinear"}: raise ValueError("Unknown utility family")
    if cfg["holdout_count"]%2 or cfg["holdout_count"]<2: raise ValueError("Use a positive, even held-out count")
    return cfg


def _freeze_cases(root,manifest):
    """Only the coordinating process constructs catalogs, oracle vectors, and evaluation identities."""
    cfg=manifest["config"]
    for n in cfg["sizes"]:
        X,ids,names,H,hids=catalog_for(n,cfg["catalog_seed"],cfg["holdout_count"])
        X=np.asarray(X,dtype=float);H=np.asarray(H,dtype=float);ids=list(map(str,ids));hids=list(map(str,hids))
        if X.shape!=(n,4) or H.shape!=(cfg["holdout_count"],4) or set(ids)&set(hids):
            raise ValueError("Catalog and held-out dimensions or disjointness disagree")
        if (len(set(ids))!=n or len(set(hids))!=len(H) or not np.isfinite(X).all() or not np.isfinite(H).all()
                or np.any((X<0)|(X>1)) or np.any((H<0)|(H>1))):
            raise ValueError("Invalid feature normalization or property IDs")
        X_hash=array_id(X)
        catalog={"n":n,"ids":ids,"features":list(names),"X":X,"X_hash":X_hash,"holdout_ids":hids,"holdout_X":H}
        def freeze(path,value):
            if path.exists():
                if digest(read_json(path))!=digest(value):raise ValueError(f"Frozen inputs differ at {path}")
            else:atomic_json(path,value)
        freeze(root/"catalogs"/f"n{n}.json",catalog)
        for seed in cfg["profiles"]:
            for family in cfg["families"]:
                cid=f"nyc24-n{n}-p{seed}-{family}";folder=root/"cases"/cid
                w,p=profile(seed,family,4)
                ref={"weights":w,"powers":p,"scores":utility(X,w,p)}
                src="NYC DOF 2023, BBL-disjoint, 2024 feature transform" if n==17167 else "disjoint tail of 2024 catalog ordering"
                meta={"case_id":cid,"run_id":manifest["run_id"],"dataset":manifest["dataset"],"n":n,"d":4,
                      "family":family,"truth":family,"seed":seed,"profile_id":str(seed),"catalog_seed":cfg["catalog_seed"],
                      "catalog_hash":X_hash,"holdout_hash":array_id(H),"holdout_ids_hash":digest(hids),"holdout_source":src,
                      "opening":"neutral","input_mode":"structured","iq_backend":cfg["iq_backend"],"preset":cfg["preset"]}
                ref_hash=digest(ref)
                freeze(folder/"oracle.json",ref)
                freeze(folder/"case.json",{"case":meta,"case_identity":digest([meta,ref_hash,ids]),"oracle_digest":ref_hash})


def _event(message):
    print("NYC_EVENT "+json.dumps(message,separators=(",",":")),flush=True)


def _worker(root,method,invocation,retry,parent_pid):
    # Workers are exec'd Python interpreters. No scientific runtime state, open file locks or CUDA contexts are forked.
    if sys.platform.startswith("linux"):
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(1,signal.SIGTERM,0,0,0)!=0: raise OSError(ctypes.get_errno(),"prctl")
    if os.getppid()!=parent_pid: raise RuntimeError("The launching process exited")
    from threadpoolctl import threadpool_limits
    manifest=read_json(root/"manifest.json");cfg=manifest["config"]
    with writer_lock(root/"workers"/(method+".lock")),threadpool_limits(limits=1):
        old_n=None
        for cid in manifest["planned_cases"]:
            folder=root/"cases"/cid;frozen=read_json(folder/"case.json");meta=frozen["case"]
            if not meta["n"]==old_n:
                raw=read_json(root/"catalogs"/f'n{meta["n"]}.json');X=np.asarray(raw["X"]);ids=raw["ids"]
                if array_id(X)!=raw["X_hash"] or meta["catalog_hash"]!=raw["X_hash"]:raise ValueError("Worker catalog checksum")
                X.setflags(write=False);old_n=meta["n"]
            ref=read_json(folder/"oracle.json");ref_hash=digest(ref)
            if (ref_hash!=frozen["oracle_digest"] or digest([meta,ref_hash,ids])!=frozen["case_identity"]
                    or meta["case_id"]!=cid or meta["run_id"]!=manifest["run_id"]):
                raise ValueError("Worker received a different catalog/user case")
            path=folder/method
            start=time.monotonic(); stamp=_utc()
            _event({"event":"session_started","method":method,"case_id":cid,"pid":os.getpid(),"utc":stamp})
            obj,reused=run_method(path,method,X,ids,np.asarray(ref["scores"]),np.asarray(ref["weights"]),cfg,
                                  frozen["case_identity"],root,retry,invocation=invocation)
            ex=obj.get("execution",{});end=_utc()
            _event({"event":"session_finished","method":method,"case_id":cid,"pid":os.getpid(),"utc":end,
                    "status":obj["status"],"origin":"reused" if reused else "fresh",
                    "started_utc":stamp if reused else ex["started_utc"],"ended_utc":end if reused else ex["ended_utc"],
                    "elapsed_wall_s":time.monotonic()-start if reused else ex["elapsed_wall_s"],
                    "charges":obj["charges"]["charged_turns"],"receipt_sha256":read_json(path/"current.json")["sha256"]})
            del obj


def _pipe_messages(proc,method,messages):
    try:
        for line in proc.stdout:
            messages.put((method,line.rstrip("\n")))
    finally:
        proc.stdout.close()
        messages.put((method,None))


def _stop_workers(active):
    for p in active.values():
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    for p in active.values():
        try:p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()


def _peak(events):
    endpoints=[]
    for e in events:
        if e["event"]=="session_finished" and e["origin"]=="fresh":
            endpoints.extend([(datetime.fromisoformat(e["started_utc"]),1),(datetime.fromisoformat(e["ended_utc"]),-1)])
    current=maximum=0
    for _,delta in sorted(endpoints):
        current+=delta;maximum=max(current,maximum)
    return maximum


def _run_workers(root,methods,cfg,retry):
    """Stream child stdout into the notebook; only this process writes the combined event log."""
    invocation=uuid.uuid4().hex
    directory=root/"invocations"/invocation;directory.mkdir(parents=True)
    capacity=cfg["max_workers"];mode=cfg["execution_mode"]
    info={"id":invocation,"mode":mode,"max_workers":capacity,"outcome":"running","started_utc":_utc(),
          "methods":list(methods),"elapsed_scope":"Worker dispatch through exit, excluding preparation and post-run reporting."}
    atomic_json(root/"latest_invocation.json",info)
    events=[];errors={};active={};logs={};readers=[];current_case={}
    pending=list(methods);messages=queue.Queue();start=time.monotonic();last=start
    out=(directory/"events.jsonl").open("a",buffering=1)
    def record(e):
        events.append(e);out.write(json.dumps(e,sort_keys=True)+"\n");out.flush()
    try:
        while pending or active:
            while pending and len(active)<capacity:
                method=pending.pop(0)
                command=[sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(root),method,invocation,
                         "1" if retry else "0",str(os.getpid())]
                env=os.environ.copy()
                for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
                    env[key]="1"
                if method!="IQ" or cfg.get("iq_backend")!="qwen-gpu":env["CUDA_VISIBLE_DEVICES"]=""
                proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",
                                      env=env,start_new_session=True,stdin=subprocess.DEVNULL)
                active[method]=proc;logs[method]=(directory/(method+".log")).open("a",buffering=1)
                thread=threading.Thread(target=_pipe_messages,args=(proc,method,messages),daemon=True);thread.start();readers.append(thread)
                record({"event":"worker_launched","method":method,"pid":proc.pid,"utc":_utc()})
                print(f"[{method}] launched process {proc.pid}",flush=True)
            try:method,line=messages.get(timeout=1)
            except queue.Empty:method,line=None,None
            if method is not None and line is None:
                proc=active.pop(method);code=proc.wait();logs.pop(method).close();current_case.pop(method,None)
                record({"event":"worker_exited","method":method,"pid":proc.pid,"exit_code":code,"utc":_utc()})
                if code:errors[method]=code
                print(f"[{method}] worker exited {code}",flush=True)
            elif method is not None:
                logs[method].write(line+"\n")
                if line.startswith("NYC_EVENT "):
                    e=json.loads(line[len("NYC_EVENT "):])
                    if e["method"]!=method or e["pid"]!=active[method].pid:raise ValueError("Worker event identity mismatch")
                    record(e)
                    if e["event"]=="session_started":
                        current_case[method]=e["case_id"]
                        print(f"[{method}] started {e['case_id']}",flush=True)
                    elif e["event"]=="session_finished":
                        current_case.pop(method,None)
                        print(f"[{method}] {e['case_id']}  {e['status']} | {e['origin']} | {e['charges']} turns | {e['elapsed_wall_s']:.2f}s",flush=True)
                elif line.strip():
                    print(f"[{method}] {line}",flush=True)
            now=time.monotonic()
            if now-last>=12 and active:
                progress=[]
                for name,proc in active.items():
                    cid=current_case.get(name)
                    if cid:
                        path=root/"cases"/cid/name
                        receipts=sorted(path.glob("attempt-*/answers.json"),key=lambda p:p.stat().st_mtime)
                        turns=len(read_json(receipts[-1])) if receipts else 0
                        progress.append(f"{name} {cid} ({turns} turns)")
                    else:progress.append(f"{name} initializing")
                print(f"[progress {now-start:.0f}s] "+"; ".join(progress),flush=True);last=now
        info["outcome"]="worker_failure" if errors else "completed"
    except BaseException:
        info["outcome"]="interrupted"
        raise
    finally:
        _stop_workers(active)
        for t in readers:t.join(timeout=1)
        for log in logs.values():log.close()
        out.close()
        ended=[e for e in events if e["event"]=="session_finished"]
        n_fresh=sum(e["origin"]=="fresh" for e in ended)
        info.update(ended_utc=_utc(),elapsed_wall_s=time.monotonic()-start,worker_exit_errors=errors,
                    measured_intervals=n_fresh,peak_active_methods=_peak(events),
                    fresh_method_results=n_fresh,reused_method_results=len(ended)-n_fresh,
                    statuses=dict(Counter(e["status"] for e in ended)))
        if info["outcome"]=="completed" and any(e["status"] not in {"ok","success","completed","completed_outer"} for e in ended):
            info["outcome"]="completed_with_partial_or_failed_results"
        print(f"[invocation] {info['outcome']} | fresh {n_fresh}, reused {len(ended)-n_fresh}, statuses {info['statuses']}",flush=True)
        atomic_json(directory/"summary.json",info)
        atomic_json(root/"latest_invocation.json",info)
    return info


def run(cfg,base,code_id,methods=None,retry=False,*,resume_path=None,execution_mode=None,max_workers=None):
    """Launch a fresh measured run. Resume only when the caller explicitly names an existing run."""
    from threadpoolctl import threadpool_limits
    saved_root=open_saved(resume_path,base).resolve() if resume_path is not None else None
    saved_manifest=read_json(saved_root/"manifest.json") if saved_root is not None else None
    planned=tuple(saved_manifest["methods"]) if saved_manifest else METHODS
    methods=tuple(planned if methods is None else methods)
    if not methods or set(methods)-set(planned) or len(methods)!=len(set(methods)):raise ValueError("Invalid method selection for this plan")
    cfg=_schedule_config(cfg,execution_mode,max_workers);env=environment()
    env.update(workers=cfg["max_workers"],numeric_threads=1)
    sched={"mode":cfg["execution_mode"],"max_workers":cfg["max_workers"],"numeric_threads_per_worker":1,
           "process_start":"independent Python interpreter","method_session_order":"serial within each method",
           "timing_scope":"shared concurrent host" if cfg["execution_mode"]=="parallel" else "one active method process"}
    plan=[f"nyc24-n{n}-p{s}-{f}" for n in cfg["sizes"] for s in cfg["profiles"] for f in cfg["families"]]
    info={"config":cfg,"software":code_id,"environment":env}
    if resume_path is None:
        identity={**info,"launch_id":uuid.uuid4().hex,"requested_methods":list(methods)}
        rid=digest(identity)[:20]
        root=(Path(base).expanduser().resolve()/f"nyc-{cfg['preset']}-{rid}");root.mkdir(parents=True,exist_ok=False)
        manifest={**identity,"run_id":rid,"planned_cases":plan,"methods":list(methods),"dataset":"NYC DOF 2024",
                  "hardware_scope":sched["timing_scope"],"schedule":sched,
                  "native_outputs":{"IOD":"off-grid outer set","EA":"single item","AA":"single item","AMPLe":"catalog score adapter",
                                    "IQ":"point, empirical, conditional outer"}}
    else:
        root=saved_root;manifest=saved_manifest
        if not manifest.get("launch_id") or manifest.get("schedule")!=sched or manifest["planned_cases"]!=plan:
            raise ValueError("Explicit resume requires the same live run plan and scheduling mode")
        if any(plain(v)!=manifest.get(k) for k,v in info.items()) or digest({**info,"launch_id":manifest["launch_id"],"requested_methods":list(planned)})[:20]!=manifest["run_id"]:
            raise ValueError("Explicit resume input differs from the saved config, code or execution environment")
    print(f"Run directory: {root}\n{sched['mode']} schedule, up to {sched['max_workers']} independent method processes; {len(plan)} cases",flush=True)
    with writer_lock(root/"run.lock"),threadpool_limits(limits=1):
        if resume_path is None:atomic_json(root/"manifest.json",manifest)
        _freeze_cases(root,manifest)
        try:
            info=_run_workers(root,methods,cfg,retry)
        finally:
            # A partial run can be inspected even if its coordinator was interrupted.
            _evaluate_saved(root)
        if info["worker_exit_errors"]:
            raise RuntimeError(f"Worker process failure(s) {info['worker_exit_errors']}. Inspect logs and resume from {root}")
    return root


if __name__=="__main__":
    if len(sys.argv)!=7 or sys.argv[1]!="--worker":
        raise SystemExit("Import run() from nyc_runner in the Colab notebook.")
    _worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]=="1",int(sys.argv[6]))
