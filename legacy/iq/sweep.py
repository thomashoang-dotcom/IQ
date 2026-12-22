"""Local launcher adapted from cells 2, 6, 8, 10, 12, 14 and 21 of the ICDE comparison notebook."""

import os,sys,subprocess,json,hashlib,base64,shutil
from pathlib import Path
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
os.environ["TOKENIZERS_PARALLELISM"]="false"

import argparse
PROJECT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Local replay of IQ and bounded IOD")
parser.add_argument("--full", action="store_true", help="Use the full GPU settings and download pinned Qwen weights")
parser.add_argument("--with-isrl", action="store_true", help="Include EA and AA using the pinned external author source")
args = parser.parse_args()
BENCHMARK_PROFILE = "full" if args.full else "smoke"
RUN_AA_EA_COMPARISONS = args.with_isrl


ATTRIBUTE_COUNTS=[500,1000,5000]
TUPLE_COUNTS=[5000,10000,15000]
SEEDS=[42]
QUESTION_CAP=15
IOD_QUESTION_BUDGETS=[0,5,15,30]
USER_POWER_RANGE=(0.5,1.5)
POWER_RANGE_MODE="user_specified"
EPSILON=0.05
DISTRIBUTION="mixed"
PREFERENCE_STYLE="ordinal_curvature"
BACKEND="huggingface"  # Keep this for the full frozen-language-model system.
MODEL_ID="Qwen/Qwen3-8B"
MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
MODEL_DOWNLOAD_DIR=Path.cwd()/"models"/"Qwen3-8B"
TRAIN_EPISODES=48  # Offline policy training, not repeated benchmark evaluation.
TRAIN_D=12
TRAIN_SEED=2026
PARTICLES=8
FIT_STEPS=80
ENSEMBLE_STEPS=12
IOD_GRID_SIZE=5
IOD_PAIR_POOL=8
IOD_TIMEOUT_SECONDS=120
IOD_MEMORY_GIB=8
IOD_MEMBERSHIP_LP_CANDIDATES=32
IOD_MEMBERSHIP_SECONDS=15
NEW_CERTIFY_SECONDS=15
NEW_CERTIFY_CANDIDATES=64
NEW_CERTIFY_ANCHORS=4
CASE_WORKERS=1
ENSEMBLE_WORKERS=min(4,max(1,(os.cpu_count() or 2)//2))
CPU_NUM_THREADS=1
MAX_CASES_PER_SESSION=1  # One size per child process; no repeated evaluation.
AUTO_CONTINUE_CHUNKS=True  # Recycle the child process, then start the next size.
RUN_TESTS=True
RUN_TEXT_PREFLIGHT=True
RUN_FRESH_PREFLIGHT=True
RUN_USER_TEXT=False  # Optional real user interaction, separate from synthetic evaluation.
PREFLIGHT_SEED=73129
FEEDBACK_MODE="truthful"  # Use "untrusted" for a conservative certificate ignoring preference cuts.
QUESTION_WORDING_MODE="grounded"  # Use "model" for one LM wording call per comparison.
ASK_FOR_POWER_RANGE=False
MODEL_CONTEXT_TOKENS=4096
MODEL_QUANTIZE_4BIT=True
KEEP_DATA=False
RESUME=True
if BENCHMARK_PROFILE not in {"full","smoke"}:
    raise ValueError("BENCHMARK_PROFILE must be full or smoke")
if BENCHMARK_PROFILE=="smoke":
    ATTRIBUTE_COUNTS=[8]
    TUPLE_COUNTS=[32]
    BACKEND="template"
    ENSEMBLE_WORKERS=1
    TRAIN_EPISODES=8
    TRAIN_D=8
    PARTICLES=4
    FIT_STEPS=30
    ENSEMBLE_STEPS=8
    NEW_CERTIFY_SECONDS=3
    IOD_TIMEOUT_SECONDS=20
    IOD_MEMBERSHIP_SECONDS=2
    RUN_TESTS=False
    RUN_FRESH_PREFLIGHT=False
    ASK_FOR_POWER_RANGE=False
IS_COLAB=False
USE_GOOGLE_DRIVE=IS_COLAB and BENCHMARK_PROFILE=="full"
LOCAL_RESULTS_DIR=Path.cwd()/("IOD_Complete_Updated_v4" if BENCHMARK_PROFILE=="full" else "IOD_Complete_Updated_v4_CPU_Smoke")
if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RESULTS_DIR=Path("/content/drive/MyDrive/IOD_Complete_Updated_v4")
else:
    RESULTS_DIR=LOCAL_RESULTS_DIR.expanduser().resolve()
WORK_DIR=PROJECT/("work" if BENCHMARK_PROFILE=="full" else "smoke_work")
RESULTS_BASE_DIR=RESULTS_DIR
WORK_BASE_DIR=WORK_DIR
os.environ["UTILITY_LOCAL_LOAD_4BIT"]="1" if MODEL_QUANTIZE_4BIT else "0"
os.environ["UTILITY_LOCAL_MAX_INPUT_TOKENS"]=str(MODEL_CONTEXT_TOKENS)
os.environ["UTILITY_LOCAL_MODEL_REVISION"]=MODEL_REVISION
if ASK_FOR_POWER_RANGE:
    from utility_compare.joint_language import parse_power_range
    answer=input("Nonlinear benchmark power interval. Press Enter for 0.5, 1.5: ").strip()
    if answer:
        USER_POWER_RANGE=parse_power_range(answer)
if len(SEEDS)!=1 or QUESTION_CAP!=15:raise ValueError("Use one seed and 15 total current-system questions")
if min(TUPLE_COUNTS)<6:raise ValueError("At least six tuples are required")
if not 0<USER_POWER_RANGE[0]<USER_POWER_RANGE[1]:raise ValueError("Use a positive increasing power range")
if MAX_CASES_PER_SESSION<1:raise ValueError("Keep the process recycling cap positive")
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]=str(CPU_NUM_THREADS)
print("Results base folder:",RESULTS_BASE_DIR)
print("Cases:",len(ATTRIBUTE_COUNTS)*len(TUPLE_COUNTS),"; one evaluation seed:",SEEDS)
print("One fresh child process per",MAX_CASES_PER_SESSION,"size(s)")

print("Benchmark profile:", BENCHMARK_PROFILE, "| Additional AA/EA comparisons:", RUN_AA_EA_COMPARISONS)

import queue,threading,time,signal
from utility_compare.runtime_health import resource_snapshot
def run_checked(arguments,stage):
    logs=RESULTS_DIR/"logs";logs.mkdir(exist_ok=True)
    log_path=logs/(stage+"_"+time.strftime("%Y%m%d_%H%M%S")+".log")
    process=subprocess.Popen(arguments,cwd=PROJECT,env=os.environ.copy(),stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1,
        start_new_session=(os.name=="posix"))
    messages=queue.Queue(maxsize=256)
    def read_output():
        try:
            for line in process.stdout:messages.put(line)
        finally:messages.put(None)
    reader=threading.Thread(target=read_output,daemon=True);reader.start()
    finished=False
    try:
        with log_path.open("w",encoding="utf-8") as log:
            while not finished:
                try:line=messages.get(timeout=30)
                except queue.Empty:
                    print("Still running; progress and resource heartbeats are saved.",flush=True)
                    continue
                if line is None:finished=True
                else:print(line,end="",flush=True);log.write(line);log.flush()
        result=process.wait()
    except BaseException:
        if process.poll() is None:
            if os.name=="posix":os.killpg(process.pid,signal.SIGTERM)
            else:process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name=="posix":os.killpg(process.pid,signal.SIGKILL)
                else:process.kill()
                process.wait()
        print("Stopped. Saved progress remains in",RESULTS_DIR)
        raise
    if result:
        raise RuntimeError(f"Child process exited {result}; see {log_path}. Saved checkpoints remain. Inspect runtime_health.json before retrying.")
    return log_path

def sweep_command():
    cmd=[sys.executable,"-u","-m","utility_compare.joint_sweep",
        "--attributes",*[str(x) for x in ATTRIBUTE_COUNTS],"--tuples",*[str(x) for x in TUPLE_COUNTS],
        "--seeds",*[str(x) for x in SEEDS],"--questions",str(QUESTION_CAP),"--epsilon",str(EPSILON),
        "--iod-question-budgets",*[str(x) for x in IOD_QUESTION_BUDGETS],
        "--backend",BACKEND,"--feedback-mode",FEEDBACK_MODE,"--wording-mode",QUESTION_WORDING_MODE,"--model",str(MODEL_DOWNLOAD_DIR),"--output",str(RESULTS_DIR),"--work-dir",str(WORK_DIR),
        "--power-range-mode",POWER_RANGE_MODE,"--power-range",*[str(x) for x in USER_POWER_RANGE],
        "--distribution",DISTRIBUTION,"--preference-style",PREFERENCE_STYLE,
        "--train-episodes",str(TRAIN_EPISODES),"--train-d",str(TRAIN_D),"--train-seed",str(TRAIN_SEED),
        "--particles",str(PARTICLES),"--fit-steps",str(FIT_STEPS),"--ensemble-steps",str(ENSEMBLE_STEPS),
        "--new-certify-seconds",str(NEW_CERTIFY_SECONDS),"--new-certify-candidates",str(NEW_CERTIFY_CANDIDATES),
        "--new-certify-anchors",str(NEW_CERTIFY_ANCHORS),
        "--workers",str(CASE_WORKERS),"--ensemble-workers",str(ENSEMBLE_WORKERS),"--threads-per-worker",str(CPU_NUM_THREADS),
        "--max-cases-per-session",str(MAX_CASES_PER_SESSION),
        "--iod-grid-size",str(IOD_GRID_SIZE),"--iod-pair-pool",str(IOD_PAIR_POOL),
        "--iod-timeout",str(IOD_TIMEOUT_SECONDS),"--iod-memory-gib",str(IOD_MEMORY_GIB),
        "--iod-membership-lp-candidates",str(IOD_MEMBERSHIP_LP_CANDIDATES),"--iod-membership-seconds",str(IOD_MEMBERSHIP_SECONDS)]
    if RESUME:cmd.append("--resume")
    if KEEP_DATA:cmd.append("--keep-data")
    return cmd



from itertools import count
import tempfile

from utility_compare import joint_experiment as v4_engine
from utility_compare.joint_sweep import parser as sweep_parser, validate as validate_sweep
from utility_compare.measurement_identity import build_measurement_identity, identity_digest


def recorded_identity(folder):
    # A v4 configuration is authoritative once the benchmark has started.
    configuration_path=folder/"configuration.json"
    marker=folder/"notebook_route_identity.json"
    try:
        if configuration_path.is_file():
            saved=json.loads(configuration_path.read_text())["configuration"]["measurement_identity"]
        elif marker.is_file():
            saved=json.loads(marker.read_text())["identity"]
        else:
            return None
        return saved if isinstance(saved,dict) else None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def current_identity(previous=None):
    args=sweep_parser().parse_args(sweep_command()[4:])
    validate_sweep(args)
    planned=len(args.seeds)*len(args.attributes)*len(args.tuples)
    capacity=min(planned,args.max_cases_per_session) if args.max_cases_per_session else planned
    execution=v4_engine.resolve_execution(args,capacity)
    return build_measurement_identity(args,source_sha256=v4_engine.source_digest(),
                                      effective_parallel=execution,recorded_identity=previous)


def needs_v4_measurement(folder):
    return any(not (folder/f"case_n{n}_d{d}_seed{s}"/"metrics.json").is_file()
               for s in SEEDS for d in ATTRIBUTE_COUNTS for n in TUPLE_COUNTS)


def reusable_folder(folder, digest):
    if not RESUME:
        return False
    saved=recorded_identity(folder)
    try:
        return saved is not None and identity_digest(saved)==digest
    except (TypeError, ValueError):
        return False


def select_run_folder(base, identity):
    digest=identity_digest(identity)
    old=recorded_identity(base)
    if reusable_folder(base,digest) or (not base.exists() or (base.is_dir() and not any(base.iterdir()))):
        return base
    stem=f"{base.name}-run-{digest[:16]}"
    for i in count(1):
        candidate=base.with_name(stem if i==1 else f"{stem}-{i}")
        if reusable_folder(candidate,digest):
            print("Resuming the matching run in",candidate)
            return candidate
        if not candidate.exists() or (candidate.is_dir() and not any(candidate.iterdir())):
            if isinstance(old,dict) and old!=identity:
                changed=", ".join(sorted(k for k in old.keys()|identity.keys() if old.get(k)!=identity.get(k)))
                print("Existing run differs in",changed)
            print("Starting a separate run in",candidate)
            return candidate


def prepare_model_snapshot():
    global MODEL_DOWNLOAD_DIR
    devices=resource_snapshot(PROJECT,include_gpu=True).get("gpu",{}).get("devices",[])
    if not devices:
        raise RuntimeError("A CUDA GPU runtime is required for the full Qwen run. Select L4 or A100.")
    print("Detected GPUs:",devices)
    from utility_compare.local_llm import download_model
    MODEL_DOWNLOAD_DIR=download_model(MODEL_ID,MODEL_DOWNLOAD_DIR,revision=MODEL_REVISION)
    os.environ["UTILITY_LOCAL_MODEL_DIR"]=str(MODEL_DOWNLOAD_DIR)


if BACKEND=="huggingface":
    if needs_v4_measurement(RESULTS_BASE_DIR) or RUN_USER_TEXT or RUN_AA_EA_COMPARISONS:
        prepare_model_snapshot()
        active_identity=current_identity()
    else:
        # An exact cached export may use the old immutable model snapshot metadata.
        previous=recorded_identity(RESULTS_BASE_DIR)
        saved_model=(previous or {}).get("model",{})
        saved_model=saved_model if isinstance(saved_model,dict) else {}
        snapshot=saved_model.get("snapshot",{})
        can_reuse_snapshot=(
            saved_model.get("requested_model")==str(MODEL_DOWNLOAD_DIR)
            and isinstance(snapshot,dict) and snapshot.get("sha256")
            and snapshot.get("revision")==MODEL_REVISION
        )
        manifest=MODEL_DOWNLOAD_DIR/"utility_model_manifest.json"
        if previous is not None and (manifest.is_file() or can_reuse_snapshot):
            active_identity=current_identity(previous)
        else:
            prepare_model_snapshot()
            active_identity=current_identity()
        if not manifest.is_file() and not reusable_folder(RESULTS_BASE_DIR,identity_digest(active_identity)):
            prepare_model_snapshot()
            active_identity=current_identity()
elif BACKEND=="template":
    active_identity=current_identity()
    print("CPU smoke profile uses generated numeric fixtures and no model download.")
else:
    raise ValueError("Use huggingface or template")

run_digest=identity_digest(active_identity)
RESULTS_DIR=select_run_folder(RESULTS_BASE_DIR,active_identity)
WORK_DIR=WORK_BASE_DIR/RESULTS_DIR.name
EXTENSION_RESULTS_DIR=RESULTS_DIR.with_name(RESULTS_DIR.name+"_ISRL_Comparison")
needs_new_run=needs_v4_measurement(RESULTS_DIR)
RESULTS_DIR.mkdir(parents=True,exist_ok=True)

# Reserve a fresh folder across setup/preflight interruptions before v4 writes
# configuration.json. No marker is needed when resuming a v4 configuration.
route_marker=RESULTS_DIR/"notebook_route_identity.json"
if not (RESULTS_DIR/"configuration.json").exists() and not route_marker.exists():
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=RESULTS_DIR,
                                         prefix=".notebook-route-",delete=False) as stream:
            temporary=Path(stream.name)
            json.dump({"digest":run_digest,"identity":active_identity},stream,indent=2)
        temporary.replace(route_marker)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
print("Active results folder:",RESULTS_DIR)
print("Working folder:",WORK_DIR)

snapshot=resource_snapshot(PROJECT,include_gpu=True)
(RESULTS_DIR/"notebook_start_resources.json").write_text(json.dumps(snapshot,indent=2))
print(json.dumps(snapshot,indent=2))

if RUN_TESTS:
    model_test_env={k:v for k,v in os.environ.items() if k.startswith("UTILITY_LOCAL_")}
    try:
        for key in model_test_env:os.environ.pop(key,None)
        run_checked([sys.executable,"-m","unittest","discover","-s","tests","-v"],"tests")
    finally:os.environ.update(model_test_env)
if RUN_TEXT_PREFLIGHT:
    run_checked([sys.executable,"validation/realistic_text_validation.py","--output",str(RESULTS_DIR/"text_validation.json")],"text_preflight")


if RUN_FRESH_PREFLIGHT and needs_new_run:
    preflight=RESULTS_DIR/"preflight"
    cmd=[sys.executable,"-u","-m","utility_compare.joint_sweep",
        "--attributes","8","--tuples","32","--seeds",str(PREFLIGHT_SEED),
        "--questions","15","--iod-question-budgets","0","--backend",BACKEND,
        "--wording-mode",QUESTION_WORDING_MODE,"--model",str(MODEL_DOWNLOAD_DIR),
        "--power-range",*[str(x) for x in USER_POWER_RANGE],"--epsilon",str(EPSILON),
        "--train-episodes","8","--train-d","8","--train-seed","9027",
        "--particles","4","--fit-steps","30","--ensemble-steps","8",
        "--ensemble-workers",str(ENSEMBLE_WORKERS),"--new-certify-seconds","3",
        "--iod-timeout","30","--output",str(preflight),"--work-dir",str(PROJECT/"preflight_work"),"--resume"]
    run_checked(cmd,"fresh_preflight")
    import pandas as pd
    pf=pd.read_csv(preflight/"all_budget_results.csv")
    new=pf[pf.method.eq("ContextJointUtility_estimated")]
    if new.empty or not new.coverage_valid.eq(True).all():raise RuntimeError("Preflight coverage failed; inspect diagnostics")
    print("Preflight coverage passed; inspect selectivity separately. This is not proof of the research claim.")
else:print("Fresh preflight not needed for cached/baseline-only recovery or explicitly disabled.")


command=sweep_command()
(RESULTS_DIR/"notebook_command.json").write_text(json.dumps(command,indent=2))
previous_remaining=None
for chunk in range(1,len(ATTRIBUTE_COUNTS)*len(TUPLE_COUNTS)+2):
    print("Starting isolated chunk",chunk,flush=True)
    run_checked(command,f"benchmark_chunk_{chunk}")
    progress_path=RESULTS_DIR/"session_progress.json"
    if not progress_path.is_file():raise RuntimeError("Missing session progress; inspect the saved log")
    progress=json.loads(progress_path.read_text());print(json.dumps(progress,indent=2))
    if progress.get("all_done"):
        print("All configured single-run comparisons are complete. Inspect coverage, returned size and statuses.");break
    remaining=progress.get("remaining_cases")
    if previous_remaining is not None and remaining is not None and remaining>=previous_remaining:
        raise RuntimeError("No case-level progress was made; inspect saved diagnostics before retrying")
    previous_remaining=remaining
    if not AUTO_CONTINUE_CHUNKS:
        print("Clean pause. Re-run this cell to continue saved work.");break
else:raise RuntimeError("Chunk limit reached before all cases completed")


if RUN_AA_EA_COMPARISONS:
    target = RESULTS_DIR / "session_progress.json"
    legacy_progress = json.loads(target.read_text())
    if legacy_progress.get("all_done"):
        EXTENSION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        settings = {
            "profile": BENCHMARK_PROFILE, "existing_author_repo": os.environ.get("IOD_ISRL_AUTHOR_REPO"),
            "extension_root": str(EXTENSION_RESULTS_DIR), "legacy_results": str(RESULTS_DIR),
            "tuple_counts": TUPLE_COUNTS, "attribute_counts": ATTRIBUTE_COUNTS, "seed": SEEDS[0],
            "backend": BACKEND, "model_path": str(MODEL_DOWNLOAD_DIR), "epsilon": EPSILON,
            "ensemble_workers": ENSEMBLE_WORKERS, "model_provenance": {},
        }
        if BACKEND=="huggingface":
            from utility_compare.joint_experiment import immutable_model_manifest_sha256
            manifest=json.loads((MODEL_DOWNLOAD_DIR/"utility_model_manifest.json").read_text())
            settings["model_provenance"]={
                "model_id": MODEL_ID, "revision": MODEL_REVISION,
                "snapshot_sha256": immutable_model_manifest_sha256(manifest),
                "quantization": "NF4 4-bit" if MODEL_QUANTIZE_4BIT else "unquantized",
                "context_tokens": MODEL_CONTEXT_TOKENS,
            }
        settings_path = EXTENSION_RESULTS_DIR / "settings.json"
        settings_path.write_text(json.dumps(settings,indent=2))
        for track in ("nonlinear","linear"):
            print("Running the",track,"comparison with AA and EA.",flush=True)
            run_checked([sys.executable,"-u","-m","comparison_notebook_driver",track,str(settings_path)],
                        "isrl_"+track)
    else:
        print("The original sweep is paused. Resume it to complete the AA/EA comparisons on every catalog.")
