"""Stable shared identities for partial state and completed measurements.

Inspection uses distribution metadata, operating-system facts and nvidia-smi.
It never imports torch, initializes CUDA, downloads a model or allocates model
weights. PID, timestamps, free RAM, GPU utilization and output/work paths are not
measurement identity. A changed timing hardware profile requires new results.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

SCHEMA_VERSION = "measurement-identity-v4.1"
DEFAULT_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
_CONTROL_ARGUMENTS = {"resume", "output", "work_dir", "keep_data", "workers", "parallel_backend",
    "threads_per_worker", "parallel_memory_gib", "ensemble_workers", "max_cases_per_session", "plot_partial",
    "case_execution", "measurement_identity", "measurement_identity_sha256", "case_seed_streams"}
_NUMERIC_PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "igraph", "leidenalg", "threadpoolctl")
_MODEL_PACKAGES = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers", "safetensors", "huggingface-hub")


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError("Measurement identity must contain finite JSON-compatible values")


def identity_digest(identity):
    if not isinstance(identity, dict) or not identity:
        raise ValueError("An explicit measurement identity is required")
    payload = json.dumps(_plain(identity), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_identity(current, recorded):
    if identity_digest(current) != identity_digest(recorded):
        changed = sorted(key for key in set(current) | set(recorded) if current.get(key) != recorded.get(key))
        raise ValueError("Measurement identity changed (" + ", ".join(changed) + "); use a fresh output root; prior results were not changed")


def dependency_identity(backend="template"):
    packages = _NUMERIC_PACKAGES + (() if backend == "template" else _MODEL_PACKAGES)
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "implementation": platform.python_implementation(), "packages": versions}


def collect_hardware_identity():
    """Collect stable timing capabilities without touching a CUDA runtime."""
    model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") or line.startswith("Hardware"):
                model = line.split(":", 1)[1].strip()
                break
    except (OSError, IndexError):
        pass
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count()
    try:
        total_memory = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        total_memory = None
    gpu = {"status": "unavailable", "devices": []}
    fields = "name,memory.total,driver_version,compute_cap"
    try:
        answer = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if answer.returncode != 0:
            answer = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False)
        if answer.returncode == 0:
            devices = []
            for line in answer.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) not in (3, 4):
                    raise ValueError("Unrecognized stable GPU fields")
                devices.append({"name": parts[0], "memory_total_mib": int(float(parts[1])),
                    "driver_version": parts[2], "compute_capability": parts[3] if len(parts) == 4 else None})
            gpu = {"status": "available", "devices": devices}
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return {"architecture": platform.machine(), "system": platform.system(), "cpu_model": model,
        "logical_cpus": os.cpu_count(), "affinity_cpus": affinity, "memory_total_bytes": total_memory, "gpu": gpu}


def _snapshot_identity(manifest):
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("model_id"), str)
            or not re.fullmatch(r"[0-9a-f]{40}",str(manifest.get("revision","")))):
        raise ValueError("Model manifest must identify an immutable model and revision")
    files = manifest.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("Model manifest files must be a mapping")
    snapshot = {"model_id": manifest["model_id"], "revision": manifest["revision"],
        "files": {name: {key: details[key] for key in ("bytes", "sha256") if key in details}
                  for name, details in files.items()}}
    snapshot["sha256"] = identity_digest(snapshot)
    return snapshot


def build_measurement_identity(args, *, source_sha256, effective_parallel, model_manifest=None,
        recorded_identity=None, environment=None, dependency_versions=None, hardware=None):
    """One canonical execution identity shared by both cache layers.

    ``recorded_identity`` may supply immutable snapshot metadata when cached
    export/baseline recovery no longer has model files. Requested model and all
    current settings are still checked; this does not load or trust old runtime
    environment values. Current manifests, when present, always take precedence.
    """
    env = os.environ if environment is None else environment
    backend = str(getattr(args, "backend", "template"))
    requested_model = str(getattr(args, "model", ""))
    hardware = collect_hardware_identity() if hardware is None else hardware
    dependencies = dependency_identity(backend) if dependency_versions is None else dependency_versions
    params = {key: _plain(value) for key, value in vars(args).items()
              if key not in _CONTROL_ARGUMENTS and not key.startswith("_")}
    params.pop("model", None)
    parallel = {key: effective_parallel[key] for key in ("workers", "threads_per_worker", "ensemble_workers")}
    # One worker has no process/thread scheduling distinction. Normalizing the
    # inactive selector permits harmless cached replot configuration changes.
    parallel["parallel_backend"] = effective_parallel.get("parallel_backend", "process") if parallel["workers"] > 1 else "serial"
    model = {"backend": backend, "requested_model": requested_model}
    if backend != "template":
        quantized = str(env.get("UTILITY_LOCAL_LOAD_4BIT", "1")).lower()
        if quantized not in ("0", "1", "false", "true"):
            raise ValueError("UTILITY_LOCAL_LOAD_4BIT must be 1/0 or true/false")
        try:
            context = int(env.get("UTILITY_LOCAL_MAX_INPUT_TOKENS", "4096"))
        except (TypeError, ValueError):
            raise ValueError("UTILITY_LOCAL_MAX_INPUT_TOKENS must be an integer") from None
        if not 128 <= context <= 32768:
            raise ValueError("UTILITY_LOCAL_MAX_INPUT_TOKENS must lie in [128,32768]")
        if model_manifest is None:
            path = Path(requested_model).expanduser() / "utility_model_manifest.json"
            if path.is_file():
                model_manifest = json.loads(path.read_text(encoding="utf-8"))
        if model_manifest is not None:
            snapshot = _snapshot_identity(model_manifest)
        elif recorded_identity is not None and recorded_identity.get("model", {}).get("requested_model") == requested_model:
            snapshot = recorded_identity["model"].get("snapshot")
        else:
            raise ValueError("A fresh local-model measurement needs its immutable model manifest; run the download/setup cell first. No CUDA model was loaded")
        if not isinstance(snapshot, dict) or not snapshot.get("sha256"):
            raise ValueError("Cached model snapshot identity is incomplete; use a fresh output root")
        requested_revision=env.get("UTILITY_LOCAL_MODEL_REVISION")
        if requested_revision is not None and requested_revision!=snapshot.get("revision"):
            raise ValueError("Requested model revision differs from the available or cached immutable snapshot; download the requested revision and use a fresh output root")
        devices = hardware.get("gpu", {}).get("devices", [])
        capability = devices[0].get("compute_capability") if devices else None
        try:
            dtype = "torch.bfloat16" if float(capability) >= 8.0 else "torch.float16"
        except (TypeError, ValueError):
            dtype = "runtime_auto_unresolved"
        model.update(snapshot=snapshot, requested_model_revision=requested_revision,
            quantization="nf4_double_quantized_4bit" if quantized in ("1", "true") else "unquantized",
            max_input_tokens=context, compute_dtype_policy="bfloat16_if_cuda_supported_else_float16",
            expected_compute_dtype=dtype, requested_compute_dtype=str(env.get("UTILITY_LOCAL_COMPUTE_DTYPE", "auto")),
            inference={"do_sample": False, "enable_thinking": False, "temperature": 1., "top_p": 1., "top_k": 50,
                "max_output_tokens": 512, "attention": "sdpa", "trust_remote_code": False},
            device_selection={key: env.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_VERSION")})
    return _plain({"schema_version": SCHEMA_VERSION, "source_sha256": str(source_sha256),
        "result_schema": "joint-results-v4", "parameters": params, "model": model,
        "dependencies": dependencies, "hardware": hardware, "effective_parallel": parallel})
