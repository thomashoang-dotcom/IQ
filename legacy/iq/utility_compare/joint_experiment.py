"""Joint unknown-weight/unknown-power experiments with an elicited range.

The main learner never receives hidden user parameters or numerical baseline
inputs. It sees parsed paragraph facts, literal preference text, one charged
global-range answer, and at most fourteen subsequent pair responses.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict,is_dataclass
import hashlib,json,os
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
from contextlib import contextmanager
import multiprocessing
from pathlib import Path
import shutil,subprocess,sys,time,traceback
import numpy as np

from .joint_data import JointCatalog,prepare_joint_case,make_joint_truth,simulate_range_answer,preference_paragraph,score_values
from .joint_learner import JointUtilityLearner
from .joint_policy import ensure_joint_policy,JointQuestionPolicy,propose_joint_pairs,joint_question_features,verify_evaluation_seed
from .joint_language import parse_power_range,parse_user_preferences,apply_user_preferences,JointGraphContext
from .joint_evaluation import empirical_joint_membership,evaluate_joint_result
from .joint_certified_membership import certified_joint_membership
from .language import build_question

VERSION="joint-continuous-elicited-range-v4"
NEW_METHOD="ContextJointUtility_estimated"
IOD_METHOD="IOD_offgrid_paper_extension"


class PrimaryCoverageError(RuntimeError):
    """The declared primary outer answer failed its independent coverage check."""


def validate_certification_options(seconds,candidates,anchors):
    if isinstance(seconds,(bool,np.bool_)) or not np.isfinite(seconds) or seconds<0:
        raise ValueError("New-system certification seconds must be finite and nonnegative")
    for value,name,minimum in ((candidates,"candidates",0),(anchors,"anchors",1)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<minimum:
            raise ValueError(f"New-system certification {name} must be an integer >= {minimum}")


def primary_quality_failed(row):
    return row.get("status")=="quality_failure" or row.get("coverage_valid") is False


def evaluate_new_memberships(result,catalog,truth,epsilon):
    """Evaluate primary and empirical answers separately; never repair either."""
    metric=evaluate_joint_result(result,catalog,truth,epsilon)
    empirical={"method":NEW_METHOD,"selected":result["empirical_selected"],"power_range":result["power_range"],
        "membership_scope":result["empirical_membership_scope"],"membership_certified":False,"exact_membership":False}
    empirical_metric=evaluate_joint_result(empirical,catalog,truth,epsilon)
    keys=("formal_alpha","bounded_spill","alpha_defined","coverage_valid","precision","recall",
        "false_negative","false_positive","true_positive","fn","set_size","returned_fraction","membership_scope")
    metric.update({"empirical_"+key:empirical_metric.get(key) for key in keys})
    if result.get("certified_envelope_selected") is not None:
        envelope={"method":NEW_METHOD,"selected":result["certified_envelope_selected"],"power_range":result["power_range"],
            "membership_scope":"certified_range_simplex_envelope_ignoring_feedback","membership_certified":True,"exact_membership":False}
        envelope_metric=evaluate_joint_result(envelope,catalog,truth,epsilon)
        metric.update({"envelope_"+key:envelope_metric.get(key) for key in
            ("formal_alpha","precision","recall","set_size","coverage_valid")})
    for key in ("returns_all","certificate_fallback_reason","certificate_uses_feedback","certificate_excluded_count",
            "certificate_candidates_checked","certificate_unresolved_count","certificate_time_exhausted",
            "certificate_assumptions","certification_seconds","empirical_classification_seconds","classification_seconds"):
        metric[key]=result.get(key)
    for name,mask in (("return_all",np.ones(catalog.n,dtype=bool)),):
        control=evaluate_joint_result({"selected":mask,"power_range":result["power_range"],"membership_certified":True},catalog,truth,epsilon)
        metric.update({name+"_"+key:control.get(key) for key in ("formal_alpha","recall","precision","set_size")})
    if result.get("initial_weights") is not None:
        scores=score_values(catalog.X_numeric,result["initial_weights"],result["initial_powers"])
        mask=(1.+epsilon)*scores>=scores.max()-1e-12
        control=evaluate_joint_result({"selected":mask,"power_range":result["power_range"],"membership_certified":False},catalog,truth,epsilon)
        metric.update({"prior_membership_"+key:control.get(key) for key in ("formal_alpha","coverage_valid","recall","precision","set_size")})
    return metric


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,Path):return str(value)
    if is_dataclass(value):return plain(asdict(value))
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(x) for x in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(plain(value),indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def array_sha256(values):
    digest=hashlib.sha256()
    for start in range(0,len(values),128):
        digest.update(np.ascontiguousarray(values[start:start+128]).tobytes())
    return digest.hexdigest()


def save_npz(path,**values):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**values)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


RECOVERY_FILES=("evaluation_truth.npz","new_state.json","new_estimates.npz","power_range_answer.json",
    "initial_preferences.json","data_manifest.json","query_history.json")


def write_recovery_manifest(case,checkpoint,fingerprint):
    case=Path(case)
    save_json(case/"new_recovery_manifest.json",{"fingerprint":fingerprint,
        "files":{name:file_sha256(case/name) for name in RECOVERY_FILES},
        "policy_checkpoint_sha256":file_sha256(checkpoint),
        "catalog_numeric_sha256":json.loads((case/"data_manifest.json").read_text())["numeric_sha256"],
        "complete":True})


_PREPARED_LOCAL_MODELS=set()


def prepare_case_model(args):
    """Allocate CUDA only immediately before an uncached new-system run."""
    if args.backend=="template":return
    key=str(args.model)
    if key in _PREPARED_LOCAL_MODELS:return
    from .local_llm import _load_model,generate_text,stats,provenance
    before=time.perf_counter()
    _load_model(args.model);generate_text("Reply with OK.",model_name=args.model,max_new_tokens=8)
    _PREPARED_LOCAL_MODELS.add(key)
    save_json(args.output/"model_provenance.json",{"model":provenance(),"prepared_stats":stats(),"shared_model_instance":True})
    path=args.output/"preparation_timing.json"
    timing=json.loads(path.read_text()) if path.is_file() else {}
    timing.update(model_load_and_warmup_seconds=time.perf_counter()-before,excluded_from_system_run_seconds=True,
        model_loaded_lazily_for_new_run=True)
    save_json(path,timing)


def immutable_model_manifest_sha256(manifest):
    """A fresh download of the same pinned snapshot has the same identity."""
    identity={"model_id":manifest.get("model_id"),"revision":manifest.get("revision"),
        "files":{name:{key:metadata[key] for key in ("bytes","sha256") if key in metadata}
            for name,metadata in manifest.get("files",{}).items()}}
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",", ":")).encode()).hexdigest()


def case_seeds(n,d,seed):
    """Independent reproducible catalog/user streams qualified by full case size."""
    streams=np.random.SeedSequence([int(seed),int(n),int(d),20261117]).spawn(2)
    return {name:int(stream.generate_state(1)[0]) for name,stream in zip(("catalog_seed","user_seed"),streams)}


def source_digest():
    digest=hashlib.sha256()
    directory=Path(__file__).parent
    helper_names={"__init__.py","__main__.py","cli.py","continuous_iod.py","local_llm.py","gemini.py",
                  "language.py","scale_context.py","iod_adapter.py","iod_lp.py","runtime_health.py"}
    active=list(directory.glob("*.py"))
    for path in sorted(active):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def run_joint_system(catalog,range_answer_text,initial_text,initial_schema,compare,*,
                     checkpoint,questions=15,seed=42,epsilon=.05,backend="template",
                     model_name=None,particles=8,fit_steps=80,ensemble_steps=12,ensemble_workers=1,
                     progress_path=None,progress_identity=None,new_certify_seconds=15.,
                     new_certify_candidates=64,new_certify_anchors=4,wording_mode="grounded",feedback_mode="truthful"):
    """Observable-only online algorithm. All unknown powers remain learnable."""
    if isinstance(questions,bool) or not isinstance(questions,int) or not 1<=questions<=15:
        raise ValueError("Total question cap must be 1..15 and includes the initial range question")
    validate_certification_options(new_certify_seconds,new_certify_candidates,new_certify_anchors)
    if wording_mode not in {"grounded","model"}:raise ValueError("wording_mode must be grounded or model")
    if feedback_mode not in {"truthful","untrusted"}:raise ValueError("feedback_mode must be truthful or untrusted")
    stage_times={"preference_parsing_seconds":0.,"fitting_seconds":0.,"graph_seconds":0.,"acquisition_seconds":0.,"wording_seconds":0.,"summary_seconds":0.}
    started=time.perf_counter()
    observed_range=parse_power_range(range_answer_text)
    saved=None
    if progress_path is not None:
        if not isinstance(progress_identity,dict) or not progress_identity:
            raise ValueError("An immutable source/catalog/model/policy identity is required for resumable interactions")
        from .joint_progress import load_joint_progress,restore_learner_state,save_joint_progress
        saved=load_joint_progress(progress_path,identity=progress_identity,pair_resolver=lambda i,j:(catalog.X[i],catalog.X[j]))
    policy=JointQuestionPolicy(checkpoint,seed=seed)
    rng=np.random.default_rng(seed+17001)
    if saved is None:
        learner=JointUtilityLearner(catalog.d,observed_range,seed=seed,ensemble_size=particles,
            fit_steps=fit_steps,ensemble_steps=ensemble_steps,ensemble_workers=ensemble_workers)
        initial_weights=learner.weights.copy();initial_powers=learner.powers.copy()
        stage_start=time.perf_counter()
        parsed=parse_user_preferences(initial_text,initial_schema,backend=backend,model_name=model_name)
        stage_times["preference_parsing_seconds"]+=time.perf_counter()-stage_start
        evidence_counts=apply_user_preferences(learner,parsed,catalog.names)
        stage_start=time.perf_counter();learner.fit()
        stage_times["fitting_seconds"]+=time.perf_counter()-stage_start
        history=[];asked=set();elapsed_before=0.;pending=None
    else:
        learner=restore_learner_state(saved["learner"],ensemble_workers=ensemble_workers)
        if learner.d!=catalog.d or tuple(learner.power_range)!=tuple(observed_range):
            raise ValueError("Resumed learner shape/range differs from the observed query")
        initial_weights=np.asarray(saved["initial_weights"],dtype=float)
        initial_powers=np.asarray(saved["initial_powers"],dtype=float)
        parsed=saved["parsed_preferences"];evidence_counts=saved["applied_preferences"]
        history=saved["history"];asked={tuple(pair) for pair in saved["asked"]}
        elapsed_before=float(saved["interaction_seconds"]);pending=saved["pending"]
        policy.rng.bit_generator.state=saved["policy_rng"]
        rng.bit_generator.state=saved["acquisition_rng"]
    stage_start=time.perf_counter()
    context=JointGraphContext(catalog,seed=seed,initial_preferences=parsed)
    stage_times["graph_seconds"]+=time.perf_counter()-stage_start
    checkpoint_io_before=float(saved.get("checkpoint_io_seconds",0.)) if saved is not None else 0.
    checkpoint_io_session=0.
    def persist(pending_value):
        nonlocal checkpoint_io_session
        if progress_path is not None:
            io_start=time.perf_counter()
            try:
                save_joint_progress(progress_path,identity=progress_identity,learner=learner,
                    policy_rng=policy.rng,acquisition_rng=rng,history=history,asked=asked,
                    parsed_preferences=parsed,applied_preferences=evidence_counts,
                    initial_weights=initial_weights,initial_powers=initial_powers,
                    interaction_seconds=elapsed_before+time.perf_counter()-started,pending=pending_value,
                    checkpoint_io_seconds=checkpoint_io_before+checkpoint_io_session)
            finally:checkpoint_io_session+=time.perf_counter()-io_start
    persist(pending)
    for turn in range(len(history),questions-1):
        if pending is None:
            stage_start=time.perf_counter()
            pairs,acquisition=propose_joint_pairs(catalog,learner,asked,rng,return_scores=True)
            if not pairs:break
            features=joint_question_features(catalog,learner,pairs,(questions-1-turn)/15.,point_scores=acquisition)
            index,_,probability=policy.choose(features)
            i,j=map(int,pairs[index])
            packet=context.packet(learner,history,(i,j),questions-1-turn)
            stage_times["acquisition_seconds"]+=time.perf_counter()-stage_start
            stage_start=time.perf_counter()
            wording_backend=backend if wording_mode=="model" else "template"
            question=build_question(packet,i,j,catalog,backend=wording_backend,model_name=model_name,
                                    strict=wording_backend!="template",allow_wording_fallback=True)
            stage_times["wording_seconds"]+=time.perf_counter()-stage_start
            record={"round":turn+1,"question_number":turn+2,"pair":[i,j],
                "wording":question["wording"],"backend":question["backend"],
                "wording_fallback_used":question.get("wording_fallback_used",False),
                "wording_attempts":question.get("wording_attempts",[]),"wording_error":question.get("error"),
                "rl_pair":[i,j],"rl_probability":float(probability[index]),"context":packet,
                "acquisition_scope":acquisition.get("scope","bounded_catalog_pool")}
            pending={"pair":[i,j],"record":record}
            persist(pending)
        i,j=map(int,pending["pair"])
        if "choice" not in pending:
            reply=compare(i,j)
            choice=reply.get("choice") if isinstance(reply,dict) else reply
            if isinstance(choice,(bool,np.bool_)) or choice not in (-1,0,1):
                raise ValueError("The comparison channel must return a choice in {-1,0,1}")
            pending["choice"]=int(choice)
            persist(pending)
        choice=int(pending["choice"])
        try:
            stage_start=time.perf_counter()
            learner.observe(catalog.X[i],catalog.X[j],choice)
            stage_times["fitting_seconds"]+=time.perf_counter()-stage_start
        except BaseException:
            if progress_path is not None:
                # The answered snapshot precedes fitting. Recover that exact
                # valid state even if an interrupt cut through optimizer mutation.
                recovery=load_joint_progress(progress_path,identity=progress_identity,pair_resolver=lambda i,j:(catalog.X[i],catalog.X[j]))
                learner=restore_learner_state(recovery["learner"],ensemble_workers=ensemble_workers)
                persist(pending)
            raise
        record=dict(pending["record"]);record.update(choice=choice,fit=learner.last_fit)
        asked.add(tuple(sorted((i,j))));history.append(record)
        pending=None;persist(None)
    interaction_seconds=elapsed_before+time.perf_counter()-started
    membership=empirical_joint_membership(catalog.X,learner,epsilon)
    certification_started=time.perf_counter()
    try:
        certificate=certified_joint_membership(catalog.X,observed_range,epsilon,history if feedback_mode=="truthful" else [],
            empirical_selected=membership["selected"],point_scores=membership["point_scores"],
            parsed_preferences=parsed if feedback_mode=="truthful" else None,attribute_names=catalog.names,
            time_limit_seconds=new_certify_seconds,max_lp_candidates=new_certify_candidates,anchor_count=new_certify_anchors)
    except TimeoutError as exc:
        # Time exhaustion cannot justify excluding an unresolved candidate.
        # The already computed broader range envelope remains a valid outer set.
        certificate={"selected":membership["certified_envelope_selected"],"seconds":time.perf_counter()-certification_started,
            "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"exact_membership":False,
            "uses_feedback":False,"time_exhausted":True,"certificate_fallback_reason":f"TimeoutError: {exc}",
            "certificate_assumptions":"Normalized benefit data, simplex weights, and true powers within the elicited positive range; unresolved candidates retained"}
    if not certificate.get("membership_certified",False):
        raise ValueError("The primary classifier did not return a declared membership certificate")
    selected=np.asarray(certificate["selected"])
    if selected.dtype.kind!="b" or selected.shape!=(catalog.n,):raise ValueError("Certified primary membership must be a Boolean catalog mask")
    certificate_details={key:value for key,value in certificate.items() if key!="selected"}
    summary="Fitted separate weights and continuous powers inside the user-elicited interval. The primary answer retains every unresolved candidate under the declared continuous range and observed comparisons; the empirical ensemble set is separate."
    summary_backend="deterministic_numeric_summary"
    summary_error=None
    if backend!="template":
        from .local_llm import generate_text,LocalOutputValidationError
        stage_start=time.perf_counter()
        try:
            summary=generate_text("Summarize these measured outputs in at most two sentences. Do not infer a guarantee or claim exact parameter recovery. "
                f"Total questions: {1+len(history)}, including one global power-range question. "
                f"Primary outer set: {int(np.sum(selected))} items. "
                "Weights and individual continuous powers were numerically fitted. The primary continuous-range answer uses observed comparisons and retains unresolved candidates. "
                "Coverage assumes the declared utility model, truthful comparisons and elicited range; it does not establish exact parameter recovery or superior selectivity.",
                model_name=model_name,max_new_tokens=120)
            summary_backend="frozen_local_model"
        except LocalOutputValidationError as exc:
            summary_error=f"{type(exc).__name__}: {exc}"
            summary_backend="deterministic_after_invalid_model_content"
        stage_times["summary_seconds"]+=time.perf_counter()-stage_start
    progress_stats={}
    if progress_path is not None:
        from .joint_progress import progress_statistics
        progress_stats=progress_statistics(progress_path,identity=progress_identity)
    return {"stage_times":stage_times,"stage_times_scope":"current_session_only; interaction/system totals accumulate prior durable active time",
        "checkpoint_statistics":progress_stats,"wording_mode":wording_mode,"feedback_mode":feedback_mode,
        "method":NEW_METHOD,"status":"ok","completed":True,
        "stopping_reason":"question_cap" if len(history)==questions-1 else "no_unasked_pair",
        "questions_total":1+len(history),"range_questions":1,"adaptive_questions":len(history),
        "requested_questions_total":questions,"power_range":observed_range,
        "range_question":{"question":"Which positive lower and upper bounds describe your expected attribute powers?",
                          "answer":range_answer_text,"cost":1},
        "weights_estimate":learner.weights.copy(),"powers_estimate":learner.powers.copy(),
        "initial_weights":initial_weights,"initial_powers":initial_powers,
        "selected":selected,"point_scores":membership["point_scores"],
        "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"exact_membership":False,
        "empirical_selected":membership["selected"],"empirical_membership_scope":membership["membership_scope"],
        "empirical_membership_certified":False,"certificate":certificate_details,
        "returns_all":bool(np.all(selected)),
        "certificate_fallback_reason":certificate.get("certificate_fallback_reason",certificate.get("fallback_reason")),
        "certificate_uses_feedback":bool(certificate.get("uses_feedback",False)),
        "certificate_excluded_count":int(len(selected)-np.sum(selected)),
        "certificate_candidates_checked":certificate.get("candidates_checked",certificate.get("lp_candidates_checked")),
        "certificate_unresolved_count":certificate.get("unresolved_count"),
        "certificate_time_exhausted":bool(certificate.get("time_exhausted",False)),
        "certificate_assumptions":certificate.get("certificate_assumptions",certificate.get("assumptions")),
        "certified_envelope_selected":membership.get("certified_envelope_selected"),
        "envelope_scope":membership.get("envelope",{}).get("membership_scope","range_simplex_outer"),
        "parsed_preferences":parsed,"applied_preferences":evidence_counts,"graph":context.graph_metadata,
        "trace":history,"fit":learner.last_fit,
        "wording_fallback_count":sum(bool(h["wording_fallback_used"]) for h in history),
        "wording_fallback_rate":sum(bool(h["wording_fallback_used"]) for h in history)/max(1,len(history)),
        "interaction_seconds":interaction_seconds,
        "empirical_classification_seconds":membership["seconds"],"certification_seconds":certificate["seconds"],
        "classification_seconds":membership["seconds"]+certificate["seconds"],
        "system_body_seconds":elapsed_before+time.perf_counter()-started,
        "checkpoint_io_seconds":checkpoint_io_before+checkpoint_io_session,
        "timing_semantics":"Accumulated active time includes recovery/checkpoint I/O; disconnected wall time is excluded. Checkpoint I/O is also reported separately.",
        "resumed_interaction":saved is not None,"interaction_checkpoint":str(progress_path) if progress_path is not None else None,
        "summary":summary,"summary_backend":summary_backend,"summary_error":summary_error,
        "policy_provenance":{"model_family":policy.metadata.get("model_family"),
                             "training_config":policy.metadata.get("training_config"),
                             "target_d":catalog.d,"dimension_transfer":True,"dimension_transfer_validation_status":"not_established_by_training"}}


def worker(job_path):
    job=json.loads(Path(job_path).read_text());started=time.perf_counter()
    resource=None;previous_limit=None
    try:
        import resource
        previous_limit=resource.getrlimit(resource.RLIMIT_AS)
        maximum=int(job["memory_gib"]*1024**3)
        if previous_limit[1]!=resource.RLIM_INFINITY:maximum=min(maximum,previous_limit[1])
        # Retain the hard limit so an allocation failure cannot also prevent
        # the small diagnostic/result checkpoint from being serialized.
        resource.setrlimit(resource.RLIMIT_AS,(maximum,previous_limit[1]))
        from .continuous_iod import run_offgrid_iod
        X=np.load(job["X_path"],mmap_mode="r",allow_pickle=False)
        oracle_scores=np.load(job["oracle_scores_path"],mmap_mode="r",allow_pickle=False)
        def compare(i,j):return 1 if oracle_scores[i]>=oracle_scores[j] else -1
        result=run_offgrid_iod(X,job["initial_feedback"],compare,job["power_range"],
            adaptive_questions=job["adaptive_questions"],epsilon=job["epsilon"],seed=job["seed"],
            grid_size=job["grid_size"],pair_pool_size=job["pair_pool_size"],
            time_limit_seconds=job["timeout"],membership_lp_candidates=job["membership_lp_candidates"],
            membership_lp_seconds=job["membership_seconds"],feature_path=job["feature_path"])
        for key in ("A_ub","b_ub","region","polytope"):result.pop(key,None)
        resource.setrlimit(resource.RLIMIT_AS,previous_limit)
        save_json(job["worker_output"],result)
    except Exception as exc:
        if resource is not None and previous_limit is not None:
            try:resource.setrlimit(resource.RLIMIT_AS,previous_limit)
            except (OSError,ValueError):pass
        save_json(job["worker_output"],{"method":IOD_METHOD,"status":"resource_limited" if isinstance(exc,MemoryError) else "failed",
            "completed":False,"selected":None,"system_run_seconds":None,"questions_total":None,
            "error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc(),
            "failed_attempt_seconds":time.perf_counter()-started})


def launch_iod(catalog,feedback,power_range,scores_path,case,args,seed):
    job={"X_path":str(catalog.directory/"X_numeric.npy"),"oracle_scores_path":str(scores_path),
        "initial_feedback":feedback,"power_range":power_range,"seed":seed,"epsilon":args.epsilon,
        "adaptive_questions":args.iod_adaptive_questions,"grid_size":args.iod_grid_size,
        "pair_pool_size":args.iod_pair_pool,"timeout":args.iod_timeout,"memory_gib":args.iod_memory_gib,
        "membership_lp_candidates":args.iod_membership_lp_candidates,"membership_seconds":args.iod_membership_seconds,
        "feature_path":str(catalog.directory/"Phi_iod_grid.npy"),"worker_output":str(case/"iod_worker_result.json")}
    job_path=case/"iod_job.json";save_json(job_path,job)
    Path(job["worker_output"]).unlink(missing_ok=True)
    env=os.environ.copy()
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):env[name]="1"
    with (case/"iod_worker.log").open("w",encoding="utf-8") as log:
        try:
            result=subprocess.run([sys.executable,"-u","-m","utility_compare.joint_experiment","--iod-worker",str(job_path)],
                stdout=log,stderr=subprocess.STDOUT,env=env,timeout=args.iod_timeout+args.iod_membership_seconds+90,check=False)
        except subprocess.TimeoutExpired:
            return {"method":IOD_METHOD,"status":"timed_out","completed":False,"selected":None,
                    "questions_total":None,"system_run_seconds":None,"error":"Worker watchdog expired; no complete measurement"}
    if not Path(job["worker_output"]).is_file():
        return {"method":IOD_METHOD,"status":"resource_limited","completed":False,"selected":None,
                "questions_total":None,"system_run_seconds":None,"error":f"Worker exited {result.returncode}; see log"}
    return json.loads(Path(job["worker_output"]).read_text())


def write_aggregate(output,rows,seeds):
    import pandas as pd
    from .joint_charts import write_joint_summaries
    path=Path(output)/"joint_results.csv";temp=path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(path)
    write_joint_summaries(path,output,expected_seeds=seeds)


THREAD_VARIABLES=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")


def detected_available_memory_gib():
    """Read host and container headroom without adding an optional dependency."""
    candidates=[]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):candidates.append(int(line.split()[1])*1024)
    except (OSError,ValueError):pass
    for maximum,current in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),
                            ("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit=int(Path(maximum).read_text());used=int(Path(current).read_text())
            if 0<limit<2**60:candidates.append(max(0,limit-used))
        except (OSError,ValueError):pass
    return min(candidates)/1024**3 if candidates else None


def available_cpu_count():
    try:count=len(os.sched_getaffinity(0))
    except (AttributeError,OSError):count=os.cpu_count() or 1
    try:
        quota,period=Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota!="max":count=min(count,max(1,int(quota)//int(period)))
    except (OSError,ValueError):pass
    return count


def resolve_execution(args,case_count):
    """Cap case concurrency by CPU and conservative per-case RAM estimates.

    The estimate includes two mapped raw matrices, numerical scratch and the
    isolated IOD worker's configured address-space allowance. It is a planning
    bound, not a guarantee that a single case fits in the remaining memory.
    """
    if args.workers<0 or args.threads_per_worker<1 or args.ensemble_workers<1:
        raise ValueError("--workers must be >=0 and numerical/ensemble thread counts must be >=1")
    if args.parallel_memory_gib is not None and (not np.isfinite(args.parallel_memory_gib) or args.parallel_memory_gib<=0):
        raise ValueError("--parallel-memory-gib must be finite and positive")
    if args.backend!="template" and args.workers>1:
        raise ValueError("The local Hugging Face model uses one shared GPU instance. Use --workers 1 with --ensemble-workers for parallel fitting, or --backend template for concurrent CPU cases.")
    cpus=available_cpu_count()
    threads=min(args.threads_per_worker,cpus)
    ensemble_workers=max(1,min(args.ensemble_workers,args.particles,cpus//threads))
    inner_threads=threads*ensemble_workers
    cpu_workers=max(1,cpus//inner_threads)
    detected=detected_available_memory_gib()
    budget=detected*.75 if detected is not None else None
    if args.parallel_memory_gib is not None:budget=min(budget,args.parallel_memory_gib) if budget is not None else args.parallel_memory_gib
    estimate=.5+max(args.tuples)*max(args.attributes)*24/1024**3+max(args.attributes)*args.particles*1024/1024**3
    if not args.no_iod:estimate+=args.iod_memory_gib
    # Unknown memory headroom makes auto conservative rather than unbounded.
    memory_workers=max(1,int(budget//estimate)) if budget is not None else 1
    requested=args.workers or min(cpu_workers,memory_workers)
    workers=max(1,min(requested,cpu_workers,memory_workers,max(1,case_count)))
    if args.backend!="template":workers=1
    return {"requested_workers":args.workers,"workers":workers,"parallel_backend":args.parallel_backend,
        "requested_threads_per_worker":args.threads_per_worker,"threads_per_worker":threads,
        "requested_ensemble_workers":args.ensemble_workers,"ensemble_workers":ensemble_workers,
        "available_cpus":cpus,"detected_available_memory_gib":detected,
        "memory_budget_gib":budget,"estimated_case_memory_gib":estimate,
        "cpu_worker_limit":cpu_workers,"memory_worker_limit":memory_workers,
        "local_model_policy":"one shared model, serial cases" if args.backend!="template" else "CPU-only independent cases",
        "seed_policy":"existing independent case seed; scheduling does not alter data or utility parameters",
        "runtime_note":"Per-case timings measure concurrent active wall time; suite wall time is reported separately."}


@contextmanager
def numerical_threads(count):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
    else:
        with threadpool_limits(limits=count):yield


@contextmanager
def worker_environment(count):
    previous={name:os.environ.get(name) for name in THREAD_VARIABLES}
    try:
        for name in THREAD_VARIABLES:os.environ[name]=str(count)
        yield
    finally:
        for name,value in previous.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name]=value


def initialize_case_worker(count):
    for name in THREAD_VARIABLES:os.environ[name]=str(count)
    # Keep the controller alive for this worker's complete lifetime.
    global _case_thread_controller
    try:
        from threadpoolctl import threadpool_limits
        _case_thread_controller=threadpool_limits(limits=count)
    except ImportError:_case_thread_controller=None


def run_one_case(job):
    """Run one independently seeded case; never mutate aggregate files.

    A metrics.json marker is written only after all case exports succeed. Errors
    preserve diagnostic inputs and propagate to the parent instead of counting
    as measured successes.
    """
    args,checkpoint,fingerprint,trial_index,seed,d,n=job
    case=args.output/f"case_n{n}_d{d}_seed{seed}";case.mkdir(parents=True,exist_ok=True)
    work=args.work_dir/f"n{n}_d{d}_seed{seed}"
    streams=case_seeds(n,d,seed)
    from .joint_progress import has_joint_progress
    continuing=bool(args.resume and has_joint_progress(case/"new_progress.json"))
    if work.exists() and not continuing:shutil.rmtree(work)
    print(f"Trial {trial_index}/{len(args.seeds)}: n={n},d={d},seed={seed}; fresh numeric/paragraph catalog",flush=True)
    from .runtime_health import RuntimeHeartbeat
    with RuntimeHeartbeat(case,"preparing_catalog",metadata={"n":n,"d":d,"seed":seed}):
        metadata_path=work/"joint_data.json"
        if continuing and metadata_path.is_file() and json.loads(metadata_path.read_text()).get("complete"):
            metadata=json.loads(metadata_path.read_text())
            if any(metadata.get(key)!=value for key,value in {"n":n,"d":d,"seed":streams["catalog_seed"],"distribution":args.distribution}.items()):
                raise ValueError("Existing local catalog belongs to another case")
            catalog=JointCatalog(work)
            if array_sha256(catalog.X_numeric)!=metadata["numeric_sha256"] or array_sha256(catalog.X)!=metadata["text_extracted_sha256"]:
                catalog.close();raise ValueError("Existing local catalog bytes changed")
        else:catalog=prepare_joint_case(work,n,d,seed=streams["catalog_seed"],distribution=args.distribution)
    try:
        
        truth=make_joint_truth(d,seed=streams["user_seed"],power_range=args.power_range if args.power_range_mode=="user_specified" else None)
        truth_path=case/"evaluation_truth.npz"
        if continuing and truth_path.is_file():
            with np.load(truth_path,allow_pickle=False) as saved:
                for key in ("weights","powers","power_range"):
                    if not np.array_equal(saved[key],truth[key]):raise ValueError("Resumed hidden utility differs from its recorded provenance")
        else:save_npz(truth_path,weights=truth["weights"],powers=truth["powers"],power_range=truth["power_range"])
        range_answer=simulate_range_answer(truth)
        observed_range=parse_power_range(range_answer["text"])
        initial=preference_paragraph(truth,catalog.names,style=args.preference_style)
        metadata_path=case/"data_manifest.json"
        if continuing and metadata_path.is_file():
            original_metadata=json.loads(metadata_path.read_text())
            if original_metadata["numeric_sha256"]!=catalog.metadata["numeric_sha256"]:
                raise ValueError("Resumed catalog differs from its recorded provenance")
        else:
            original_metadata=catalog.metadata
            save_json(metadata_path,original_metadata)
        save_json(case/"initial_preferences.json",initial)
        save_json(case/"power_range_answer.json",range_answer)
        oracle_scores=score_values(catalog.X_numeric,truth["weights"],truth["powers"])
        scores_path=work/"oracle_scores.npy";np.save(scores_path,oracle_scores)
        def compare(i,j):return 1 if oracle_scores[i]>=oracle_scores[j] else -1
        print(f"Running joint learner: 1 range + at most {args.questions-1} comparisons",flush=True)
        with RuntimeHeartbeat(case,"preparing_local_model",metadata={"backend":args.backend}):prepare_case_model(args)
        before=None
        if args.backend!="template":
            from .local_llm import stats
            before=stats()
        model_identity={"requested":str(args.model),"backend":args.backend,
            "load_4bit":os.environ.get("UTILITY_LOCAL_LOAD_4BIT","1"),
            "max_input_tokens":os.environ.get("UTILITY_LOCAL_MAX_INPUT_TOKENS","4096")}
        if args.backend!="template":
            from .local_llm import provenance
            observed_model=provenance()
            model_identity.update({key:observed_model.get(key) for key in ("model_id","model_revision","quantization","compute_dtype")})
            manifest_path=Path(args.model)/"utility_model_manifest.json"
            if manifest_path.is_file():
                model_identity["manifest_sha256"]=immutable_model_manifest_sha256(json.loads(manifest_path.read_text()))
        progress_identity={"source_fingerprint":fingerprint,"source_sha256":source_digest(),
            "catalog_sha256":original_metadata["numeric_sha256"],"paragraph_sha256":original_metadata["catalog_sha256"],
            "shape":[n,d],"policy_sha256":file_sha256(checkpoint),"model":model_identity,
            "questions":args.questions,"seed":seed,"epsilon":args.epsilon,"particles":args.particles,
            "fit_steps":args.fit_steps,"ensemble_steps":args.ensemble_steps,
            "range_answer_sha256":hashlib.sha256(range_answer["text"].encode()).hexdigest(),
            "preference_text_sha256":hashlib.sha256(initial["text"].encode()).hexdigest(),
            "measurement_identity":getattr(args,"measurement_identity",None),"wording_mode":getattr(args,"wording_mode","grounded"),"feedback_mode":getattr(args,"feedback_mode","truthful"),"case_streams":streams}
        with RuntimeHeartbeat(case,"running_joint_questions",metadata={"progress_file":"new_progress.json"}):
            new=run_joint_system(catalog,range_answer["text"],initial["text"],initial["schema"],compare,
                checkpoint=checkpoint,questions=args.questions,seed=seed,epsilon=args.epsilon,backend=args.backend,
                model_name=args.model,particles=args.particles,fit_steps=args.fit_steps,ensemble_steps=args.ensemble_steps,
                ensemble_workers=args.ensemble_workers,progress_path=case/"new_progress.json",progress_identity=progress_identity,
                new_certify_seconds=args.new_certify_seconds,new_certify_candidates=args.new_certify_candidates,
                new_certify_anchors=args.new_certify_anchors,wording_mode=getattr(args,"wording_mode","grounded"),feedback_mode=getattr(args,"feedback_mode","truthful"))
        new["system_run_seconds"]=original_metadata["input_seconds"]+new["system_body_seconds"]
        if args.backend!="template":save_json(case/"model_inference_stats.json",{"before":before,"after":stats()})
        new["case_streams"]=streams
        new["measurement_executed"]=True
        new["measurement_was_resumed"]=continuing
        new_metric=evaluate_new_memberships(new,catalog,truth,args.epsilon)
        quality_failure=not bool(new_metric.get("coverage_valid"))
        new["quality_gate"]={"status":"failed" if quality_failure else "passed",
            "coverage_valid":new_metric.get("coverage_valid"),"false_negative":new_metric.get("false_negative"),
            "scope":"independent evaluator only; no hidden-truth membership repair"}
        if quality_failure:
            new.update(status="quality_failure",completed=False,
                error="Primary continuous-range outer answer missed a true near-optimal member in independent evaluation; stopping without hidden-truth repair.")
            save_json(case/"quality_failure.json",{"error":new["error"],"false_negative":new_metric.get("false_negative"),
                "coverage_valid":new_metric.get("coverage_valid"),"membership_scope":new.get("membership_scope")})
        results=[new]
        if not args.no_iod and not quality_failure:
            from .continuous_iod import simulate_iod_initial_feedback
            feedback=simulate_iod_initial_feedback(truth["weights"],observed_range)
            save_json(case/"iod_initial_feedback.json",feedback)
            print(f"Running IOD paper off-grid extension: {d+2} init + up to {args.iod_adaptive_questions} comparisons",flush=True)
            results.append(launch_iod(catalog,feedback,observed_range,scores_path,case,args,seed))
        case_rows=[]
        for result in results:
            is_new=result is new
            metric=new_metric if is_new else evaluate_joint_result(result,catalog,truth,args.epsilon)
            total=result.get("questions_total")
            adaptive=result.get("adaptive_questions",result.get("pairwise_questions"))
            row={"n":n,"d":d,"seed":seed,"method":result["method"],"status":result["status"],
                "dataset_family":catalog.metadata.get("generator",{}).get("selected_family"),
                "completed":result.get("completed",False),"expected_runs":len(args.seeds),"trial_index":trial_index,
                "source_fingerprint":fingerprint,"questions_total":total,"range_questions":1 if total is not None else None,
                "adaptive_questions":adaptive,"initialization_questions":1 if is_new else d+2,
                "system_run_seconds":result.get("system_run_seconds"),"epsilon":args.epsilon,
                "checkpoint_io_seconds":result.get("checkpoint_io_seconds"),
                "power_lower":observed_range[0],"power_upper":observed_range[1],
                "iod_grid_size":result.get("grid_size"),"iod_approximation_eta":result.get("eta"),"iod_outer_expansion":result.get("c_eta"),
                "wording_fallback_count":result.get("wording_fallback_count"),**metric}
            # Baseline has d additional vocabulary/swing initialization
            # prompts; its adaptive count is not total-minus-one.
            if not is_new:row["adaptive_questions"]=max(0,total-(d+2)) if total is not None else None
            from .joint_outcomes import row_outcomes
            row.update(case_streams=streams,resumed_interaction=new.get("resumed_interaction",False),wording_mode=new.get("wording_mode"),
                optimizer_converged=new.get("fit",{}).get("point",{}).get("converged"),measurement_executed=True,
                text_status="controlled_numeric_extraction_only",
                initial_context_question_cost=0,initial_context_protocol=initial.get("protocol"),
                initial_context_evidence_count=len(initial.get("evidence",[])),measurement_was_resumed=continuing)
            row=row_outcomes(row)
            case_rows.append(row)
            save_json(case/("new_state.json" if is_new else "iod_state.json"),result)
            print(f"  {row['method']}: {row['status']},Q={total},alpha={row.get('formal_alpha')}, "
                  f"wL1={row.get('weight_l1')},powerMAE={row.get('power_mae')},seconds={row['system_run_seconds']}",flush=True)
        save_npz(case/"new_estimates.npz",weights=new["weights_estimate"],powers=new["powers_estimate"],
            selected=new["selected"],empirical_selected=new["empirical_selected"],
            certified_envelope_selected=new["certified_envelope_selected"])
        save_json(case/"query_history.json",[new["range_question"],*new["trace"]])
        save_json(case/"initial_preferences.json",initial)
        save_json(case/"power_range_answer.json",range_answer)
        save_json(case/"data_manifest.json",original_metadata)
        save_json(case/"execution.json",getattr(args,"case_execution",{"workers":1,"parallel_backend":"serial","threads_per_worker":1,"ensemble_workers":args.ensemble_workers}))
        save_json(case/"timing.json",{"data":catalog.metadata,"system_body_seconds":new["system_body_seconds"],
            "system_run_seconds":new["system_run_seconds"],"includes":"paragraph parsing, graph, all language inference/repairs, joint fitting, acquisition and classification",
            "checkpoint_io_seconds":new.get("checkpoint_io_seconds"),"timing_semantics":new.get("timing_semantics"),
            "excludes":"disconnected wall time, data generation/serialization, offline RL training, model download/loading/warmup, evaluation, export and charting"})
        shutil.copy2(work/"sample_paragraphs.json",case/"sample_paragraphs.json")
        ids={int(i) for result in results for entry in result.get("trace",[]) for i in entry.get("pair",[entry.get("a"),entry.get("b")]) if i is not None}
        with (case/"queried_catalog.jsonl").open("w",encoding="utf-8") as stream:
            for i in sorted(ids):stream.write(json.dumps({"item_id":f"T{i}","paragraph":catalog.read_paragraph(i)})+"\n")
        write_recovery_manifest(case,checkpoint,fingerprint)
        save_json(case/"metrics.json",{"fingerprint":fingerprint,"rows":case_rows})
        if quality_failure:raise PrimaryCoverageError(new["error"])
        
    except Exception as exc:
        save_json(case/"case_failure.json",{"error":f"{type(exc).__name__}: {exc}",
            "traceback":traceback.format_exc(),"n":n,"d":d,"seed":seed})
        raise
    finally:
        catalog.close()
    if not args.keep_data and work.exists():shutil.rmtree(work)
    (case/"case_failure.json").unlink(missing_ok=True)
    return case_rows


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attributes",nargs="+",type=int,default=[500,1000,5000])
    p.add_argument("--tuples",nargs="+",type=int,default=[5000,10000,15000])
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    p.add_argument("--questions",type=int,default=15);p.add_argument("--epsilon",type=float,default=.05)
    p.add_argument("--backend",choices=["huggingface","template"],default="huggingface")
    p.add_argument("--feedback-mode",choices=["truthful","untrusted"],default="truthful",help="Untrusted mode learns soft feedback but ignores all answer/text preference cuts in the coverage proof; remains conditional on the range/model/data")
    p.add_argument("--wording-mode",choices=["grounded","model"],default="grounded",help="Grounded numeric wording avoids one model call per comparison; model mode preserves prior wording calls")
    p.add_argument("--model",default="/content/utility_models/Qwen3-8B")
    p.add_argument("--output",type=Path,default=Path("results_joint_single_run"))
    p.add_argument("--work-dir",type=Path,default=Path("joint_work"))
    p.add_argument("--power-range-mode",choices=["elicited_random","user_specified"],default="user_specified")
    p.add_argument("--power-range",nargs=2,type=float,default=[.5,1.5])
    p.add_argument("--distribution",choices=["mixed","independent","correlated_clusters","anti_correlated","mixture"],default="mixed")
    p.add_argument("--preference-style",choices=["ordinal_curvature","ordinal","vague"],default="ordinal_curvature")
    p.add_argument("--train-episodes",type=int,default=48);p.add_argument("--train-d",type=int,default=12)
    p.add_argument("--train-seed",type=int,default=2026);p.add_argument("--particles",type=int,default=8)
    p.add_argument("--fit-steps",type=int,default=80);p.add_argument("--ensemble-steps",type=int,default=12)
    p.add_argument("--ensemble-workers",type=int,default=1,help="Parallel independent ensemble fits per case; no extra language-model copies")
    p.add_argument("--new-certify-seconds",type=float,default=15.,help="Bounded continuous membership certification time; unresolved candidates are retained")
    p.add_argument("--new-certify-candidates",type=int,default=64,help="Maximum candidates submitted to certificate LPs")
    p.add_argument("--new-certify-anchors",type=int,default=4,help="Maximum witness anchors for continuous membership certificates")
    p.add_argument("--iod-grid-size",type=int,default=5);p.add_argument("--iod-pair-pool",type=int,default=8)
    p.add_argument("--iod-adaptive-questions",type=int,default=15);p.add_argument("--iod-timeout",type=float,default=120)
    p.add_argument("--iod-memory-gib",type=float,default=8)
    p.add_argument("--iod-membership-lp-candidates",type=int,default=32);p.add_argument("--iod-membership-seconds",type=float,default=15)
    p.add_argument("--workers",type=int,default=1,help="Concurrent independent CPU cases; 0 selects a resource-bounded automatic count")
    p.add_argument("--parallel-backend",choices=["process","thread"],default="process",
        help="Processes accelerate CPU work; threads share memory but may be limited by Python's GIL")
    p.add_argument("--threads-per-worker",type=int,default=1,help="Maximum numerical threads per case; avoids nested oversubscription")
    p.add_argument("--parallel-memory-gib",type=float,default=None,help="Optional total RAM budget for concurrent cases; never exceeds detected available RAM")
    p.add_argument("--resume",action="store_true");p.add_argument("--keep-data",action="store_true");p.add_argument("--no-iod",action="store_true")
    return p


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if len(argv)==2 and argv[0]=="--iod-worker":worker(argv[1]);return 0
    args=parser().parse_args(argv)
    for name in ("attributes","tuples","seeds"):
        values=getattr(args,name)
        if len(values)!=len(set(values)):raise ValueError(f"--{name} must contain distinct trial units")
    if (min(args.attributes)<2 or min(args.tuples)<2 or min(args.seeds)<0 or not 1<=args.questions<=15
            or not np.isfinite(args.epsilon) or args.epsilon<0 or args.train_episodes<1 or args.train_d<2
            or args.particles<1 or args.fit_steps<1 or args.ensemble_steps<1 or args.iod_grid_size<2
            or args.iod_pair_pool<2 or args.iod_adaptive_questions<0 or args.iod_timeout<=0
            or args.iod_memory_gib<=0 or args.iod_membership_lp_candidates<0 or args.iod_membership_seconds<0):
        raise ValueError("Invalid joint experiment configuration")
    validate_certification_options(args.new_certify_seconds,args.new_certify_candidates,args.new_certify_anchors)
    identity_execution=resolve_execution(args,len(args.seeds)*len(args.attributes)*len(args.tuples))
    parse_power_range(f"{args.power_range[0]} to {args.power_range[1]}")
    args.output=args.output.resolve();args.work_dir=args.work_dir.resolve()
    args.output.mkdir(parents=True,exist_ok=True);args.work_dir.mkdir(parents=True,exist_ok=True)
    from .measurement_identity import build_measurement_identity,identity_digest,validate_identity
    previous_path=args.output/"configuration.json"
    previous_identity=json.loads(previous_path.read_text()).get("configuration",{}).get("measurement_identity") if previous_path.is_file() else None
    args.measurement_identity=build_measurement_identity(args,source_sha256=source_digest(),effective_parallel=identity_execution,recorded_identity=previous_identity)
    args.measurement_identity_sha256=identity_digest(args.measurement_identity)
    if previous_identity is not None:validate_identity(args.measurement_identity,previous_identity)
    config={key:plain(value) for key,value in vars(args).items() if key not in {"resume","output","work_dir","keep_data","workers","parallel_backend","threads_per_worker","parallel_memory_gib","ensemble_workers"}}
    config.update(version=VERSION,source_sha256=source_digest(),utility_family="sum_i w_i*x_i**m_i; simplex weights; user-elicited continuous power range")
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config_path=args.output/"configuration.json"
    if config_path.exists():
        if json.loads(config_path.read_text()).get("fingerprint")!=fingerprint:raise ValueError("Configuration/source changed; use a fresh joint-results directory")
        if not args.resume:raise ValueError("Output exists; use --resume or a fresh output directory")
    save_json(config_path,{"fingerprint":fingerprint,"configuration":config})
    start=time.perf_counter()
    checkpoint=ensure_joint_policy(args.output/f"joint_reinforce_d{args.train_d}_e{args.train_episodes}_s{args.train_seed}.json",
        episodes=args.train_episodes,training_seed=args.train_seed,train_d=args.train_d,horizon=14,epsilon=args.epsilon)
    policy_payload=json.loads(Path(checkpoint).read_text())
    for seed in args.seeds:
        verify_evaluation_seed(seed,policy_payload["training_config"])
        for n in args.tuples:
            for d in args.attributes:
                streams=case_seeds(n,d,seed)
                verify_evaluation_seed(streams["catalog_seed"],policy_payload["training_config"],user_seed=streams["user_seed"])
    save_json(args.output/"policy_provenance.json",{"checkpoint":str(checkpoint),"sha256":hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "algorithm":"REINFORCE","training_config":policy_payload["training_config"],"transfer":"small-dimension training; raw-dimension online estimation"})
    rl_seconds=time.perf_counter()-start;model_start=time.perf_counter()
    # Model preparation is lazy inside each uncached case; cached execution never allocates CUDA.
    save_json(args.output/"preparation_timing.json",{"offline_rl_prepare_seconds":rl_seconds,
        "model_load_and_warmup_seconds":time.perf_counter()-model_start,"excluded_from_system_run_seconds":True})
    save_json(args.output/"repetition_plan.json",{"seeds":args.seeds,"runs_per_size":len(args.seeds),
        "paired_cases":len(args.seeds)*len(args.attributes)*len(args.tuples),"range_question_cost":1,"new_question_cap":args.questions,
        "new_adaptive_cap":args.questions-1,"trial_unit":"fresh synthetic catalog, unknown weights/powers, observed global range"})
    suite_start=time.perf_counter()
    jobs=[];ordered_rows={};order=0
    for trial_index,seed in enumerate(args.seeds,start=1):
        for d in args.attributes:
            for n in args.tuples:
                case=args.output/f"case_n{n}_d{d}_seed{seed}"
                work=args.work_dir/f"n{n}_d{d}_seed{seed}"
                if args.resume and (case/"metrics.json").is_file():
                    saved=json.loads((case/"metrics.json").read_text())
                    if saved.get("fingerprint")!=fingerprint:raise ValueError("Saved joint case fingerprint mismatch")
                    if any(primary_quality_failed(row) for row in saved["rows"] if row.get("method")==NEW_METHOD):
                        raise PrimaryCoverageError("Cached primary membership failed independent coverage evaluation; inspect quality_failure.json")
                    ordered_rows[order]=saved["rows"]
                    if not args.keep_data and work.exists():shutil.rmtree(work)
                    print(f"Resumed complete n={n},d={d},seed={seed}",flush=True)
                else:
                    jobs.append((order,(args,checkpoint,fingerprint,trial_index,seed,d,n)))
                order+=1
    execution=resolve_execution(args,len(jobs))
    args.ensemble_workers=execution["ensemble_workers"]
    args.case_execution={key:execution[key] for key in ("workers","parallel_backend","threads_per_worker","ensemble_workers","runtime_note")}
    args.case_execution["thread_limit_scope"]="Numerical limits are process-global; thread mode shares one limit. Process mode isolates each case."
    save_json(args.output/"execution.json",execution)
    print(f"Execution: {execution['workers']} {execution['parallel_backend']} case worker(s), "
          f"up to {execution['threads_per_worker']} numerical threads per worker",flush=True)
    def accept(index,case_rows):
        ordered_rows[index]=case_rows
        rows=[row for key in sorted(ordered_rows) for row in ordered_rows[key]]
        write_aggregate(args.output,rows,args.seeds)
    with numerical_threads(execution["threads_per_worker"]):
        if execution["workers"]<=1:
            for index,job in jobs:accept(index,run_one_case(job))
        else:
            executor_type=ProcessPoolExecutor if args.parallel_backend=="process" else ThreadPoolExecutor
            options={"max_workers":execution["workers"]}
            if args.parallel_backend=="process":
                options.update(mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize_case_worker,initargs=(execution["threads_per_worker"],))
            with worker_environment(execution["threads_per_worker"]),executor_type(**options) as executor:
                futures={executor.submit(run_one_case,job):index for index,job in jobs}
                try:
                    for future in as_completed(futures):accept(futures[future],future.result())
                except BaseException:
                    for future in futures:future.cancel()
                    raise
    rows=[row for key in sorted(ordered_rows) for row in ordered_rows[key]]
    execution.update(suite_wall_seconds=time.perf_counter()-suite_start,
        cases_resumed=order-len(jobs),cases_executed=len(jobs))
    save_json(args.output/"execution.json",execution)
    write_aggregate(args.output,rows,args.seeds)
    from .joint_charts import plot_joint_results
    chart_paths=plot_joint_results(args.output/"joint_results.csv",args.output/"charts")
    print(f"Saved {len(rows)} method rows and {len(chart_paths)} charts to {args.output}",flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
