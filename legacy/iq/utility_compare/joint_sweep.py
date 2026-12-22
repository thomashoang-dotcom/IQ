"""Paired IOD adaptive-question sweeps with one fixed 15-question joint run.

For each (n,d,seed), every budget sees the same fresh catalog and hidden utility.
The new system runs once; its measured row is reused across budget comparisons.
IOD budgets count adaptive comparisons in addition to d+2 initialization prompts.
"""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from . import joint_experiment as engine
from .joint_data import JointCatalog,prepare_joint_case
from .joint_language import parse_power_range
from .continuous_iod import simulate_iod_initial_feedback
from .measurement_identity import build_measurement_identity,identity_digest,validate_identity

VERSION="joint-paired-budget-sweep-v4.1"


def parser():
    p=engine.parser()
    p.description=__doc__
    p.set_defaults(seeds=[42],output=Path("results_iod_single_run"),work_dir=Path("work_single_run"))
    p.add_argument("--iod-question-budgets",nargs="+",type=int,default=[0,5,15,30],
        help="IOD adaptive comparisons; actual total also includes d+2 initialization prompts")
    p.add_argument("--plot-partial",action="store_true",help="Render charts after partial sessions; by default defer figures until all cases finish")
    p.add_argument("--max-cases-per-session",type=int,default=0,
        help="Finish at most this many pending cases, then exit cleanly for runtime recycling; 0 runs all")
    return p


def validate(args):
    for name in ("attributes","tuples","seeds","iod_question_budgets"):
        values=getattr(args,name)
        if len(values)!=len(set(values)):raise ValueError(f"--{name.replace('_','-')} must contain distinct values")
    if args.max_cases_per_session<0:raise ValueError("--max-cases-per-session must be >=0")
    if args.questions!=15:raise ValueError("The paired sweep fixes the new system at exactly 15 total questions")
    if args.no_iod:raise ValueError("The paired sweep compares both systems; remove --no-iod")
    if min(args.tuples)<6:raise ValueError("Use at least 6 tuples so 14 distinct pair comparisons are available")
    if (min(args.attributes)<2 or min(args.seeds)<0 or min(args.iod_question_budgets)<0
            or not np.isfinite(args.epsilon) or args.epsilon<0 or args.train_episodes<1 or args.train_d<2
            or args.particles<1 or args.fit_steps<1 or args.ensemble_steps<1 or args.iod_grid_size<2
            or args.iod_pair_pool<2 or args.iod_membership_lp_candidates<0):
        raise ValueError("Invalid paired question-budget sweep configuration")
    for key in ("iod_timeout","iod_memory_gib","iod_membership_seconds"):
        value=getattr(args,key)
        if not np.isfinite(value) or value<0 or (key!="iod_membership_seconds" and value==0):
            raise ValueError(key+" must be finite and positive (membership seconds may be zero)")
    parse_power_range(f"{args.power_range[0]} to {args.power_range[1]}")
    engine.validate_certification_options(args.new_certify_seconds,args.new_certify_candidates,args.new_certify_anchors)
    engine.resolve_execution(args,len(args.seeds)*len(args.attributes)*len(args.tuples))


def _load_cache(path,fingerprint):
    if not path.is_file():return None
    record=json.loads(path.read_text())
    if record.get("fingerprint")!=fingerprint:raise ValueError(f"Cached sweep fingerprint mismatch: {path.name}")
    return record


def validate_new_cache(case,fingerprint,output):
    """Trust a completed run only with its data, truth and policy checksums."""
    case=Path(case);record=_load_cache(case/"metrics.json",fingerprint)
    if record is None:return None
    manifest=_load_cache(case/"new_recovery_manifest.json",fingerprint)
    if manifest is None or not manifest.get("complete"):
        raise ValueError("Completed new-system cache lacks its verified recovery manifest")
    if set(manifest.get("files",{}))!=set(engine.RECOVERY_FILES):raise ValueError("Incomplete new-system recovery manifest")
    for name,digest in manifest["files"].items():
        if not (case/name).is_file() or engine.file_sha256(case/name)!=digest:
            raise ValueError(f"Cached new-system artifact changed or is missing: {name}")
    provenance_path=Path(output)/"policy_provenance.json"
    if not provenance_path.is_file():raise ValueError("Cached new-system policy provenance is missing")
    provenance=json.loads(provenance_path.read_text())
    if provenance.get("sha256")!=manifest["policy_checkpoint_sha256"]:
        raise ValueError("Cached new-system policy checkpoint provenance changed")
    checkpoint=Path(output)/Path(provenance.get("checkpoint","")).name
    if checkpoint.is_file() and engine.file_sha256(checkpoint)!=manifest["policy_checkpoint_sha256"]:
        raise ValueError("Cached policy checkpoint bytes changed")
    data=json.loads((case/"data_manifest.json").read_text())
    if data["numeric_sha256"]!=manifest["catalog_numeric_sha256"]:
        raise ValueError("Cached catalog provenance changed")
    return record


def validate_baseline_cache(destination,fingerprint,case):
    record=_load_cache(Path(destination)/"metrics.json",fingerprint)
    if record is None:return None
    path=Path(destination)/"shared_input_provenance.json"
    if not path.is_file():raise ValueError("Cached baseline input provenance is missing")
    provenance=json.loads(path.read_text())
    data=json.loads((Path(case)/"data_manifest.json").read_text())
    if (provenance.get("numeric_sha256")!=data["numeric_sha256"] or
            provenance.get("evaluation_truth_sha256")!=engine.file_sha256(Path(case)/"evaluation_truth.npz")):
        raise ValueError("Cached baseline truth/catalog provenance changed")
    return record


def case_inventory(args,fingerprint):
    """Read durable stage markers without allocating a policy or CUDA model."""
    entries=[];order=0
    for trial_index,seed in enumerate(args.seeds,start=1):
        for d in args.attributes:
            for n in args.tuples:
                case=args.output/f"case_n{n}_d{d}_seed{seed}"
                new=validate_new_cache(case,fingerprint,args.output) if args.resume or (case/"metrics.json").is_file() else None
                baselines={}
                if new is not None:
                    for budget in args.iod_question_budgets:
                        old=validate_baseline_cache(case/f"iod_budget_{budget}",fingerprint,case)
                        if old is not None:baselines[str(budget)]=old["row"]
                quality_failure=new is not None and engine.primary_quality_failed(new["rows"][0])
                complete=new is not None and not quality_failure and len(baselines)==len(args.iod_question_budgets)
                record=None if new is None else {"fingerprint":fingerprint,"source_new_run_id":case.name,
                    "measurement_identity_sha256":getattr(args,"measurement_identity_sha256",None),
                    "new_row":new["rows"][0],"baseline_rows":baselines,"new_run_executed":False,"baseline_runs_executed":0}
                entries.append({"index":order,"trial_index":trial_index,"seed":seed,"d":d,"n":n,
                    "case_id":case.name,"complete":complete,"needs_new":new is None,"record":record,
                    "quality_failure":quality_failure})
                order+=1
    return entries


def save_session_progress(args,entries,*,status="running",selected=0,error=None):
    complete=sum(entry["complete"] for entry in entries)
    pending=[entry for entry in entries if not entry["complete"]]
    value={"status":status,"all_done":not pending,"total_cases":len(entries),"completed_cases":complete,
        "remaining_cases":len(pending),"remaining_case_ids":[entry["case_id"] for entry in pending],
        "completed_new_runs":sum(not entry["needs_new"] for entry in entries),
        "pending_new_runs":sum(entry["needs_new"] for entry in entries),
        "completed_iod_runs":sum(len(entry["record"]["baseline_rows"]) for entry in entries if entry["record"] is not None),
        "pending_iod_runs":sum(len(args.iod_question_budgets)-(len(entry["record"]["baseline_rows"]) if entry["record"] else 0) for entry in entries),
        "max_cases_per_session":args.max_cases_per_session,"selected_cases_this_session":selected,
        "quality_failure_cases":[entry["case_id"] for entry in entries if entry.get("quality_failure")],
        "resume_instruction":"Rerun the same configuration with --resume; completed new-system interactions and baseline budgets are retained.",
        "error":error}
    engine.save_json(args.output/"session_progress.json",value)
    return value


def _baseline_row(result,catalog,truth,args,fingerprint,trial_index,seed,d,n,budget):
    metric=engine.evaluate_joint_result(result,catalog,truth,args.epsilon)
    total=result.get("questions_total")
    return {"n":n,"d":d,"seed":seed,"method":result["method"],"status":result["status"],
        "dataset_family":catalog.metadata.get("generator",{}).get("selected_family"),
        "completed":result.get("completed",False),"expected_runs":len(args.seeds),"trial_index":trial_index,
        "source_fingerprint":fingerprint,"measurement_identity_sha256":getattr(args,"measurement_identity_sha256",None),
        "measurement_executed":True,"measurement_reused":False,
        "questions_total":total,"range_questions":1 if total is not None else None,
        "adaptive_questions":max(0,total-(d+2)) if total is not None else None,"initialization_questions":d+2,
        "system_run_seconds":result.get("system_run_seconds"),"epsilon":args.epsilon,
        "power_lower":float(truth["power_range"][0]),"power_upper":float(truth["power_range"][1]),
        "iod_grid_size":result.get("grid_size"),"iod_approximation_eta":result.get("eta"),
        "iod_outer_expansion":result.get("c_eta"),"iod_adaptive_budget":budget,
        "iod_requested_total_questions":d+2+budget,**metric}


def run_sweep_case(job):
    """One online new-system run, then all baseline budgets on identical inputs."""
    args,checkpoint,fingerprint,trial_index,seed,d,n=job
    case=args.output/f"case_n{n}_d{d}_seed{seed}"
    work=args.work_dir/f"n{n}_d{d}_seed{seed}"
    case.mkdir(parents=True,exist_ok=True)
    catalog=None
    try:
        cached_new=validate_new_cache(case,fingerprint,args.output) if args.resume else None
        new_executed=cached_new is None
        if new_executed:
            new_args=copy.copy(args)
            new_args.no_iod=True
            new_args.keep_data=True
            new_rows=engine.run_one_case((new_args,checkpoint,fingerprint,trial_index,seed,d,n))
        else:
            new_rows=cached_new["rows"]
        if len(new_rows)!=1 or new_rows[0].get("method")!=engine.NEW_METHOD:
            raise ValueError("Expected exactly one cached new-system measurement per case")
        new_row=new_rows[0]
        if engine.primary_quality_failed(new_row):
            raise engine.PrimaryCoverageError("Cached primary membership failed independent coverage evaluation; no baseline or paper-success claim will be produced")
        if new_row.get("questions_total")!=15:
            raise RuntimeError("The new system did not complete its fixed 15 total questions")
        with np.load(case/"evaluation_truth.npz",allow_pickle=False) as stored:
            truth={key:stored[key].copy() for key in ("weights","powers","power_range")}
        answer=json.loads((case/"power_range_answer.json").read_text())
        observed_range=parse_power_range(answer["text"])
        if not np.array_equal(observed_range,truth["power_range"]):
            raise ValueError("Cached observed power range differs from evaluator truth")
        # A partial resume can rebuild deterministic catalog bytes without
        # repeating the cached new-system interaction or multiplying its time.
        metadata=work/"joint_data.json"
        if metadata.is_file() and json.loads(metadata.read_text()).get("complete"):
            catalog=JointCatalog(work)
        else:
            if work.exists():shutil.rmtree(work)
            catalog=prepare_joint_case(work,n,d,seed=engine.case_seeds(n,d,seed)["catalog_seed"],distribution=args.distribution)
        original=json.loads((case/"data_manifest.json").read_text())
        if catalog.metadata["numeric_sha256"]!=original["numeric_sha256"]:
            raise ValueError("Rebuilt sweep catalog differs from the original new-system inputs")
        if not new_executed and (engine.array_sha256(catalog.X_numeric)!=original["numeric_sha256"] or
                engine.array_sha256(catalog.X)!=original["text_extracted_sha256"]):
            raise ValueError("Resumed catalog bytes differ from the recorded new-system inputs")
        scores_path=work/"oracle_scores.npy"
        if not new_executed or not scores_path.is_file():
            np.save(scores_path,engine.score_values(catalog.X_numeric,truth["weights"],truth["powers"]))
        feedback=simulate_iod_initial_feedback(truth["weights"],observed_range)
        engine.save_json(case/"iod_initial_feedback.json",feedback)
        baseline_rows={};baseline_runs_executed=0
        for budget in args.iod_question_budgets:
            destination=case/f"iod_budget_{budget}"
            destination.mkdir(parents=True,exist_ok=True)
            cached=validate_baseline_cache(destination,fingerprint,case) if args.resume else None
            if cached is not None:
                row=cached["row"]
                if row.get("iod_adaptive_budget")!=budget:raise ValueError("Cached IOD budget mismatch")
            else:
                baseline_args=copy.copy(args)
                baseline_args.iod_adaptive_questions=budget
                print(f"IOD n={n},d={d},seed={seed}: {budget} adaptive + {d+2} initialization prompts",flush=True)
                result=engine.launch_iod(catalog,feedback,observed_range,scores_path,destination,baseline_args,seed)
                row=_baseline_row(result,catalog,truth,args,fingerprint,trial_index,seed,d,n,budget)
                engine.save_json(destination/"iod_state.json",result)
                queried={int(i) for entry in result.get("trace",[])
                    for i in entry.get("pair",[entry.get("a"),entry.get("b")]) if i is not None}
                with (destination/"queried_catalog.jsonl").open("w",encoding="utf-8") as stream:
                    for i in sorted(queried):
                        stream.write(json.dumps({"item_id":f"T{i}","paragraph":catalog.read_paragraph(i)})+"\n")
                engine.save_json(destination/"execution.json",getattr(args,"case_execution",{}))
                engine.save_json(destination/"shared_input_provenance.json",{
                    "source_new_run_id":case.name,"numeric_sha256":catalog.metadata["numeric_sha256"],
                    "power_range":observed_range,"truth_file":"../evaluation_truth.npz",
                    "evaluation_truth_sha256":hashlib.sha256((case/"evaluation_truth.npz").read_bytes()).hexdigest(),
                    "same_catalog_and_truth_as_new_run":True,"adaptive_budget":budget,
                    "requested_total_questions":d+2+budget})
                engine.save_json(destination/"metrics.json",{"fingerprint":fingerprint,"row":row})
                baseline_runs_executed+=1
            baseline_rows[str(budget)]=row
        record={"fingerprint":fingerprint,"source_new_run_id":case.name,"new_row":new_row,
            "measurement_identity_sha256":getattr(args,"measurement_identity_sha256",None),
            "baseline_rows":baseline_rows,"new_run_executed":new_executed,
            "baseline_runs_executed":baseline_runs_executed,
            "new_runtime_reuse":"The original single measured new-system runtime is reused across budgets, never summed as separate runs."}
        engine.save_json(case/"sweep_metrics.json",record)
    except Exception as exc:
        engine.save_json(case/"sweep_failure.json",{"error":f"{type(exc).__name__}: {exc}",
            "traceback":traceback.format_exc(),"n":n,"d":d,"seed":seed})
        raise
    finally:
        if catalog is not None:catalog.close()
    if not args.keep_data and work.exists():shutil.rmtree(work)
    (case/"sweep_failure.json").unlink(missing_ok=True)
    return record


def write_outputs(output,records,seeds,budgets,*,plots=False,measurement_events=None):
    """Keep independent samples unique within every standard comparison CSV."""
    import pandas as pd
    output=Path(output)
    consolidated=[]
    for budget in budgets:
        rows=[]
        for record in records:
            new_row=dict(record["new_row"])
            baseline=record["baseline_rows"].get(str(budget))
            available=[(new_row,True)]
            if baseline is not None:available.append((dict(baseline),False))
            for row,is_new in available:
                if record.get("measurement_identity_sha256") is not None:
                    row["measurement_identity_sha256"]=record["measurement_identity_sha256"]
                if measurement_events is not None:
                    measured=(record["source_new_run_id"] in measurement_events["new_case_ids"] if is_new else
                        (record["source_new_run_id"],str(budget)) in measurement_events["baseline_ids"])
                    row.update(measurement_executed=measured,measurement_reused=not measured,
                        measurement_origin="executed_this_session" if measured else "cached_measurement")
                row.update(iod_adaptive_budget=budget,iod_requested_total_questions=row["d"]+2+budget,
                    shared_new_run=is_new,source_new_run_id=record["source_new_run_id"])
                rows.append(row);consolidated.append(row)
        if rows:
            destination=output/f"budget_{budget}";destination.mkdir(parents=True,exist_ok=True)
            engine.write_aggregate(destination,rows,seeds)
            if plots:
                from .joint_charts import plot_joint_results
                plot_joint_results(destination/"joint_results.csv",destination/"charts")
    if consolidated:
        destination=output/"all_budget_results.csv";temporary=destination.with_suffix(".csv.tmp")
        pd.DataFrame(consolidated).to_csv(temporary,index=False);temporary.replace(destination)
    if plots and consolidated:
        from .joint_sweep_charts import plot_joint_sweep,write_joint_sweep_summaries
        write_joint_sweep_summaries(output/"all_budget_results.csv",output,expected_seeds=seeds)
        plot_joint_sweep(output/"all_budget_results.csv",output/"sweep_charts")
    return consolidated


def _completed_measurements(entries):
    new_ids={entry["case_id"] for entry in entries if not entry["needs_new"]}
    baseline_ids={(entry["case_id"],str(budget)) for entry in entries if entry["record"] is not None
                  for budget in entry["record"]["baseline_rows"]}
    return new_ids,baseline_ids


def _measurement_events(entries,initial_new,initial_baselines):
    new_ids,baseline_ids=_completed_measurements(entries)
    return {"new_case_ids":new_ids-initial_new,"baseline_ids":baseline_ids-initial_baselines}


def main(argv=None):
    session_start=time.perf_counter()
    args=parser().parse_args(argv)
    validate(args)
    args.output=args.output.resolve();args.work_dir=args.work_dir.resolve()
    if args.output==args.work_dir or args.output in args.work_dir.parents or args.work_dir in args.output.parents:
        raise ValueError("Output and work directories must be separate trees")
    args.output.mkdir(parents=True,exist_ok=True);args.work_dir.mkdir(parents=True,exist_ok=True)
    planned=len(args.seeds)*len(args.attributes)*len(args.tuples)
    session_capacity=min(planned,args.max_cases_per_session) if args.max_cases_per_session else planned
    measurement_execution=engine.resolve_execution(args,session_capacity)
    config_path=args.output/"configuration.json"
    previous=json.loads(config_path.read_text()) if config_path.is_file() else None
    previous_identity=None if previous is None else previous.get("configuration",{}).get("measurement_identity")
    args.measurement_identity=build_measurement_identity(args,source_sha256=engine.source_digest(),
        effective_parallel=measurement_execution,recorded_identity=previous_identity)
    args.measurement_identity_sha256=identity_digest(args.measurement_identity)
    if previous_identity is not None:validate_identity(args.measurement_identity,previous_identity)
    excluded={"resume","output","work_dir","keep_data","workers","parallel_backend","threads_per_worker",
        "parallel_memory_gib","ensemble_workers","iod_adaptive_questions","max_cases_per_session","plot_partial"}
    config={key:engine.plain(value) for key,value in vars(args).items() if key not in excluded}
    config.update(version=VERSION,source_sha256=engine.source_digest(),new_questions_total=15,
        new_run_reused_across_budgets=True,iod_budget_semantics="adaptive comparisons plus d+2 initialization prompts")
    fingerprint=identity_digest(config)
    if config_path.is_file():
        if previous.get("fingerprint")!=fingerprint:
            raise ValueError("Sweep configuration/source changed; choose a fresh output directory")
        if not args.resume:raise ValueError("Output exists; use --resume or a fresh output directory")
    engine.save_json(config_path,{"fingerprint":fingerprint,"configuration":config})
    entries=case_inventory(args,fingerprint)
    initial_new_ids,initial_baseline_ids=_completed_measurements(entries)
    if any(entry.get("quality_failure") for entry in entries):
        error="Cached primary membership failed independent coverage evaluation; inspect the retained quality_failure.json and raw metrics"
        save_session_progress(args,entries,status="quality_failure",error=error)
        write_outputs(args.output,[entry["record"] for entry in entries if entry["record"] is not None],args.seeds,args.iod_question_budgets,
            measurement_events=_measurement_events(entries,initial_new_ids,initial_baseline_ids))
        raise engine.PrimaryCoverageError(error)
    pending=[entry for entry in entries if not entry["complete"]]
    chosen=pending[:args.max_cases_per_session] if args.max_cases_per_session else pending
    save_session_progress(args,entries,selected=len(chosen))
    existing=[entry["record"] for entry in entries if entry["record"] is not None]
    if existing:write_outputs(args.output,existing,args.seeds,args.iod_question_budgets,
        measurement_events=_measurement_events(entries,initial_new_ids,initial_baseline_ids))
    execution=engine.resolve_execution(args,len(chosen))
    args.ensemble_workers=execution["ensemble_workers"]
    args.case_execution={key:execution[key] for key in ("workers","parallel_backend","threads_per_worker","ensemble_workers","runtime_note")}
    execution.update(max_cases_per_session=args.max_cases_per_session,model_load_policy="Only immediately before a required uncached new-system interaction")
    execution.update(measurement_identity_sha256=args.measurement_identity_sha256,
        canonical_measurement_parallel=args.measurement_identity["effective_parallel"],
        identity_and_cache_inventory_seconds=time.perf_counter()-session_start)
    engine.save_json(args.output/"execution.json",execution)
    planned=len(entries)
    engine.save_json(args.output/"repetition_plan.json",{"seeds":args.seeds,"runs_per_size":len(args.seeds),
        "paired_cases":planned,"unique_new_runs":planned,"iod_runs":planned*len(args.iod_question_budgets),
        "iod_adaptive_budgets":args.iod_question_budgets,"new_question_cap":15,"range_question_cost":1,
        "new_adaptive_cap":14,"iod_initialization_questions":"d+2","new_rows_shared_across_budgets":True})
    from .runtime_health import RuntimeHeartbeat
    initial_complete=sum(entry["complete"] for entry in entries)
    initial_new=sum(not entry["needs_new"] for entry in entries)
    initial_iod=sum(len(entry["record"]["baseline_rows"]) for entry in entries if entry["record"] is not None)
    suite_start=time.perf_counter();executed_new=0;executed_iod=0;failure=None;policy_prepare_seconds=0.
    checkpoint=None
    print(f"Sweep session: {len(chosen)} selected, {len(pending)} remaining cases; {execution['workers']} case worker(s)",flush=True)
    try:
        with RuntimeHeartbeat(args.output,"preparing_session",metadata={"selected_cases":len(chosen),"pending_cases":len(pending)}) as heartbeat:
            # This scan precedes all policy/model preparation. Baseline-only
            # resumes and entirely cached suites need neither dependency loaded.
            if any(entry["needs_new"] for entry in chosen):
                heartbeat.update(stage="preparing_question_policy")
                before=time.perf_counter()
                checkpoint=engine.ensure_joint_policy(args.output/f"joint_reinforce_d{args.train_d}_e{args.train_episodes}_s{args.train_seed}.json",
                    episodes=args.train_episodes,training_seed=args.train_seed,train_d=args.train_d,horizon=14,epsilon=args.epsilon)
                payload=json.loads(Path(checkpoint).read_text())
                for seed in args.seeds:
                    engine.verify_evaluation_seed(seed,payload["training_config"])
                    for n in args.tuples:
                        for d in args.attributes:
                            streams=engine.case_seeds(n,d,seed)
                            engine.verify_evaluation_seed(streams["catalog_seed"],payload["training_config"],user_seed=streams["user_seed"])
                engine.save_json(args.output/"policy_provenance.json",{"checkpoint":str(checkpoint),
                    "sha256":engine.file_sha256(checkpoint),"algorithm":"REINFORCE",
                    "training_config":payload["training_config"],"prepared_once_for_selected_new_cases":True})
                timing_path=args.output/"preparation_timing.json"
                timing=json.loads(timing_path.read_text()) if timing_path.is_file() else {}
                policy_prepare_seconds=time.perf_counter()-before
                timing.update(offline_rl_prepare_seconds=policy_prepare_seconds,excluded_from_system_run_seconds=True)
                engine.save_json(timing_path,timing)
            jobs=[(entry["index"],(args,checkpoint,fingerprint,entry["trial_index"],entry["seed"],entry["d"],entry["n"])) for entry in chosen]
            def accept(index,record):
                nonlocal executed_new,executed_iod
                executed_new+=int(record["new_run_executed"]);executed_iod+=record["baseline_runs_executed"]
                current=case_inventory(args,fingerprint)
                save_session_progress(args,current,selected=len(chosen))
                write_outputs(args.output,[entry["record"] for entry in current if entry["record"] is not None],args.seeds,args.iod_question_budgets,
                    measurement_events=_measurement_events(current,initial_new_ids,initial_baseline_ids))
            with engine.numerical_threads(execution["threads_per_worker"]):
                if execution["workers"]<=1:
                    for index,job in jobs:
                        heartbeat.update(stage="running_case",case_id=f"case_n{job[-1]}_d{job[-2]}_seed{job[-3]}")
                        accept(index,run_sweep_case(job))
                else:
                    heartbeat.update(stage="running_parallel_cases")
                    executor_type=ProcessPoolExecutor if args.parallel_backend=="process" else ThreadPoolExecutor
                    options={"max_workers":execution["workers"]}
                    if args.parallel_backend=="process":
                        options.update(mp_context=multiprocessing.get_context("spawn"),initializer=engine.initialize_case_worker,
                            initargs=(execution["threads_per_worker"],))
                    with engine.worker_environment(execution["threads_per_worker"]),executor_type(**options) as executor:
                        futures={executor.submit(run_sweep_case,job):index for index,job in jobs}
                        try:
                            for future in as_completed(futures):accept(futures[future],future.result())
                        except BaseException:
                            for future in futures:future.cancel()
                            raise
            heartbeat.update(stage="exporting_durable_results")
    except BaseException as exc:
        failure=exc
    finally:
        export_start=time.perf_counter()
        # Completed stage files survive case exceptions, KeyboardInterrupt and
        # CUDA failures. A killed process is recovered by the same scan next run.
        entries=case_inventory(args,fingerprint)
        events=_measurement_events(entries,initial_new_ids,initial_baseline_ids)
        records=[entry["record"] for entry in entries if entry["record"] is not None]
        progress=save_session_progress(args,entries,status="failed" if failure else ("completed" if all(entry["complete"] for entry in entries) else "paused"),
            selected=len(chosen),error=None if failure is None else f"{type(failure).__name__}: {failure}")
        try:
            write_outputs(args.output,records,args.seeds,args.iod_question_budgets,plots=progress["all_done"] or args.plot_partial,
                measurement_events=events)
        except Exception as export_error:
            engine.save_json(args.output/"export_failure.json",{"error":f"{type(export_error).__name__}: {export_error}","traceback":traceback.format_exc()})
            progress["export_warning"]=f"{type(export_error).__name__}: {export_error}"
            engine.save_json(args.output/"session_progress.json",progress)
        def measured_total(rows):return sum(float(row["system_run_seconds"]) for row in rows if row.get("system_run_seconds") is not None)
        measurement_executed=bool(events["new_case_ids"] or events["baseline_ids"])
        execution.update(suite_wall_seconds=time.perf_counter()-suite_start,session_wall_seconds=time.perf_counter()-session_start,
            report_export_seconds_this_session=time.perf_counter()-export_start,
            execution_phase_wall_seconds=export_start-suite_start,offline_policy_prepare_seconds_this_session=policy_prepare_seconds,
            measurement_executed=measurement_executed,
            session_kind="cached_export" if not measurement_executed and failure is None else "measurement_session" if measurement_executed else "failed_without_completed_measurement",
            cases_selected=len(chosen),cases_executed=len(events["new_case_ids"]|{case for case,budget in events["baseline_ids"]}),cases_resumed=initial_complete,
            new_runs_executed=len(events["new_case_ids"]),
            iod_runs_executed=len(events["baseline_ids"]),unique_new_runs_in_results=len(records),
            unique_new_system_seconds=measured_total([record["new_row"] for record in records]),
            unique_iod_system_seconds=measured_total([row for record in records for row in record["baseline_rows"].values()]),
            all_done=progress["all_done"],runtime_accounting="Shared new rows are counted once per case. Retained per-system timings can be cached; session wall includes only this invocation and reporting/export is separate.")
        engine.save_json(args.output/"execution.json",execution)
    if failure is not None:raise failure
    if progress["all_done"]:print(f"All paired budget comparisons are complete: {args.output}",flush=True)
    else:print(f"Session paused cleanly with {progress['remaining_cases']} case(s) remaining; resume the same configuration.",flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
