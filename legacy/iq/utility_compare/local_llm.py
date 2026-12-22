"""Frozen, downloaded Qwen inference; no API key or hosted inference calls.

Download once into an explicit directory. Only the experiment process loads
weights, in 4-bit NF4 by default, so notebook setup cannot duplicate GPU memory.
The numerical learner retains authority over coefficients and question pairs.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import os
# This pipeline uses PyTorch only. Prevent Transformers from importing an
# unrelated TensorFlow/JAX runtime and retaining its host-memory allocations.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
import re
import time
from typing import Any

DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-8B"
DEFAULT_LOCAL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MANIFEST_NAME = "utility_model_manifest.json"
DOWNLOAD_STATE_NAME = "utility_model_download.json"
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer.*",
                  "vocab.*", "*.model", "LICENSE*", "README.md"]
_MODELS: dict[tuple[str, bool, str], tuple[Any, Any]] = {}
_MODEL_PROVENANCE: dict[tuple[str, bool, str], dict[str, Any]] = {}
_STATS: Counter = Counter()
_LAST_PROVENANCE: dict[str, Any] = {}


class LocalModelError(RuntimeError):
    """Actionable local download, hardware, generation or validation failure."""


class LocalOutputValidationError(LocalModelError):
    """Generated content failed validation; hardware/model failures stay distinct."""


def _model_id(value: str) -> str:
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError("model_id must be a public Hugging Face owner/repository ID")
    return value


def _check_artifacts(directory: Path) -> list[Path]:
    """Check downloaded artifacts without hashing all 16 GB of base weights."""
    required = [directory / "config.json", directory / "tokenizer_config.json"]
    if not any((directory / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        raise LocalModelError("Downloaded model lacks its tokenizer artifact; rerun the download cell.")
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted(set(weight_map.values()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise LocalModelError("Model shard index is invalid; rerun the download cell.") from exc
        if not shards:
            raise LocalModelError("Model shard index is empty.")
        for shard in shards:
            candidate = (directory / shard).resolve()
            if not candidate.is_relative_to(directory.resolve()):
                raise LocalModelError("Model shard index references a path outside the model directory.")
            required.append(candidate)
    else:
        required.append(directory / "model.safetensors")
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        raise LocalModelError("Model download is incomplete; rerun the download cell to resume missing files.")
    return required


def _verified_manifest(directory: Path, model_id: str, revision: str) -> dict | None:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (value.get("complete") is not True or value.get("model_id") != model_id
                or not re.fullmatch(r"[0-9a-f]{40}",str(value.get("revision","")))
                or not isinstance(value.get("files"), dict)):
            return None
        if not _same_requested_revision(value, revision):
            return None
        for relative, metadata in value["files"].items():
            artifact = (directory / relative).resolve()
            if not artifact.is_relative_to(directory.resolve()) or not artifact.is_file():
                return None
            if artifact.stat().st_size != metadata["bytes"]:
                return None
            if metadata.get("sha256") and hashlib.sha256(artifact.read_bytes()).hexdigest() != metadata["sha256"]:
                return None
        _check_artifacts(directory)
        return value
    except (OSError, ValueError, KeyError, TypeError, LocalModelError):
        return None


def _same_requested_revision(value: dict, revision: str) -> bool:
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return value.get("revision") == revision
    return revision == "main" or revision == value.get("requested_revision")


def _read_state(path: Path) -> dict:
    try:
        value=json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(value,dict) or not isinstance(value.get("model_id"),str)
                or not re.fullmatch(r"[0-9a-f]{40}",str(value.get("revision","")))):
            raise ValueError("invalid download identity")
        return value
    except (OSError,ValueError,TypeError) as exc:
        raise LocalModelError("Existing model download metadata is malformed. Choose a fresh model download directory; existing files were not changed.") from exc


def _write_json(path: Path, value: dict) -> None:
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def download_model(model_id: str = DEFAULT_LOCAL_MODEL, download_dir: str | Path | None = None,
                   revision: str = DEFAULT_LOCAL_REVISION) -> Path:
    """Download an immutable snapshot; reuse a complete local snapshot offline.

    Runtime 4-bit conversion reduces GPU memory, not download size: official
    Qwen3-8B safetensors occupy about 16.4 GB. No weights are loaded here.
    """
    model_id = _model_id(model_id)
    if download_dir is None:
        download_dir = os.environ.get("UTILITY_LOCAL_MODEL_DIR")
    if not download_dir:
        raise ValueError("Provide an explicit download_dir or UTILITY_LOCAL_MODEL_DIR")
    if not isinstance(revision, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", revision):
        raise ValueError("revision must be an immutable commit or a valid Hub revision")
    directory = Path(download_dir).expanduser().resolve()
    manifest_path=directory/MANIFEST_NAME;state_path=directory/DOWNLOAD_STATE_NAME
    existing=_read_state(manifest_path) if manifest_path.is_file() else None
    pending=_read_state(state_path) if state_path.is_file() else None
    for state in (existing,pending):
        if state is not None and (state['model_id']!=model_id or not _same_requested_revision(state,revision)):
            raise LocalModelError("This model directory belongs to a different model/revision. Choose a fresh directory; snapshots are never overlaid.")
    if existing is not None:
        if _verified_manifest(directory,model_id,revision) is not None:
            return directory
        # Missing files of the same immutable snapshot can resume. Existing
        # corrupt artifacts cannot be trusted or silently relabeled as valid.
        if existing.get('complete') is not True or not isinstance(existing.get('files'),dict):
            raise LocalModelError("Existing download manifest is malformed; choose a fresh model directory.")
        for relative,metadata in existing['files'].items():
            artifact=(directory/relative).resolve()
            if not artifact.is_relative_to(directory):
                raise LocalModelError("Manifest references a path outside the model directory.")
            if artifact.is_file() and (artifact.stat().st_size!=metadata.get('bytes') or
                    (metadata.get('sha256') and hashlib.sha256(artifact.read_bytes()).hexdigest()!=metadata['sha256'])):
                raise LocalModelError("Existing model artifacts changed or are corrupted; choose a fresh model directory.")
    elif pending is None and directory.is_dir() and any(directory.iterdir()):
        raise LocalModelError("The requested download directory is nonempty without verified model identity. Choose a fresh directory to avoid mixing snapshots.")
    if existing is not None and pending is not None and existing['revision']!=pending['revision']:
        raise LocalModelError("Download metadata identities conflict; choose a fresh model directory.")
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        from huggingface_hub import model_info, snapshot_download
    except ImportError as exc:
        raise LocalModelError("Install huggingface_hub using the notebook backend setup cell.") from exc
    try:
        previous=existing or pending
        resolved=str(previous['revision']) if previous else str(model_info(model_id, revision=revision, token=False).sha)
        if not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise LocalModelError("The Hub did not resolve an immutable model revision.")
        _write_json(state_path,{'model_id':model_id,'revision':resolved,'requested_revision':revision})
        snapshot_download(repo_id=model_id, revision=resolved, local_dir=str(directory),
                          allow_patterns=ALLOW_PATTERNS, token=False)
    except LocalModelError:
        raise
    except Exception as exc:
        raise LocalModelError("Model download failed. Check internet access and free disk space, then rerun the download cell.") from exc
    _check_artifacts(directory)
    files = {}
    for artifact in sorted(directory.rglob("*")):
        relative = artifact.relative_to(directory)
        if not artifact.is_file() or any(part.startswith(".") for part in relative.parts) or artifact.name in (MANIFEST_NAME,DOWNLOAD_STATE_NAME):
            continue
        metadata = {"bytes": artifact.stat().st_size}
        if metadata["bytes"] <= 1024 * 1024:
            metadata["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        files[str(relative)] = metadata
    manifest = {"complete": True, "model_id": model_id, "revision": resolved,
                "requested_revision": revision,
                "license": "Apache-2.0" if model_id == DEFAULT_LOCAL_MODEL else "see repository LICENSE",
                "download_directory": str(directory), "download_seconds": time.perf_counter() - started,
                "download_bytes": sum(row["bytes"] for row in files.values()), "files": files,
                "verification": "immutable Hub revision; recorded file sizes and SHA256 for artifacts <=1 MiB",
                "weights_loaded": False}
    _write_json(directory/MANIFEST_NAME,manifest)
    return directory


def _settings() -> tuple[bool, int]:
    value = os.environ.get("UTILITY_LOCAL_LOAD_4BIT", "1").lower()
    if value not in ("1", "0", "true", "false"):
        raise ValueError("UTILITY_LOCAL_LOAD_4BIT must be 1 or 0")
    try:
        maximum = int(os.environ.get("UTILITY_LOCAL_MAX_INPUT_TOKENS", "4096"))
    except ValueError as exc:
        raise ValueError("UTILITY_LOCAL_MAX_INPUT_TOKENS must be an integer") from exc
    if not 128 <= maximum <= 32768:
        raise ValueError("UTILITY_LOCAL_MAX_INPUT_TOKENS must lie in [128,32768]")
    return value in ("1", "true"), maximum


def _model_directory(model_name: str | Path | None) -> Path:
    candidate = str(model_name or os.environ.get("UTILITY_LOCAL_MODEL_DIR", ""))
    if candidate == DEFAULT_LOCAL_MODEL:
        candidate = os.environ.get("UTILITY_LOCAL_MODEL_DIR", "")
    if not candidate or not Path(candidate).expanduser().is_dir():
        raise LocalModelError("Download the model first and set UTILITY_LOCAL_MODEL_DIR to that directory, or pass the local model path.")
    directory = Path(candidate).expanduser().resolve()
    _check_artifacts(directory)
    manifest=directory/MANIFEST_NAME
    if manifest.is_file():
        state=_read_state(manifest)
        if _verified_manifest(directory,state['model_id'],state['revision']) is None:
            raise LocalModelError("Model manifest verification failed; resume missing files with the download cell or choose a fresh directory for changed artifacts.")
    return directory


def _load_model(model_name: str | Path | None = None) -> tuple[Any, Any]:
    global _LAST_PROVENANCE
    directory = _model_directory(model_name)
    quantized, _ = _settings()
    config_hash=hashlib.sha256((directory/'config.json').read_bytes()).hexdigest()
    identity_files=_check_artifacts(directory)
    identity={'config_sha256':config_hash,'files':[(str(path.relative_to(directory)),path.stat().st_size,path.stat().st_mtime_ns) for path in identity_files]}
    if (directory/MANIFEST_NAME).is_file():
        identity['manifest_sha256']=hashlib.sha256((directory/MANIFEST_NAME).read_bytes()).hexdigest()
    key = (str(directory), quantized, hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest())
    if key in _MODELS:
        _LAST_PROVENANCE=dict(_MODEL_PROVENANCE[key])
        _LAST_PROVENANCE['max_input_tokens']=_settings()[1]
        return _MODELS[key]
    started = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise LocalModelError("Install the notebook's local-model dependencies before running the experiment.") from exc
    if not torch.cuda.is_available():
        raise LocalModelError("Local 8B inference requires a CUDA GPU. Select L4 or another GPU runtime in Colab; no CPU fallback is performed.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"local_files_only": True, "trust_remote_code": False, "device_map": "auto",
              "torch_dtype": dtype, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(str(directory), **kwargs)
        placements = getattr(model, "hf_device_map", {})
        if (not re.fullmatch(r'cuda(?::[0-9]+)?',str(model.device)) or
                any(not ((isinstance(placement,int) and not isinstance(placement,bool) and placement>=0) or
                         re.fullmatch(r'cuda(?::[0-9]+)?',str(placement))) for placement in placements.values())):
            raise LocalModelError("The model was offloaded to CPU/disk. Free GPU memory or keep 4-bit loading enabled before retrying.")
        model.eval()
        # Qwen's saved sampling parameters are irrelevant to greedy generation.
        # Normalize a copy, preserving the downloaded model files and decoding.
        config = getattr(model, "generation_config", None)
        if config is not None:
            config = copy.deepcopy(config)
            config.do_sample, config.temperature, config.top_p, config.top_k = False, 1.0, 1.0, 50
            model.generation_config = config
    except LocalModelError:
        raise
    except Exception as exc:
        raise LocalModelError("Local model loading failed. Check CUDA, the pinned Transformers/bitsandbytes dependencies, and available GPU memory.") from exc
    manifest = {}
    if (directory / MANIFEST_NAME).is_file():
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    _LAST_PROVENANCE = {"model_id": manifest.get("model_id", "local-model-unverified"),
        "model_revision": manifest.get("revision", "local-unversioned"), "model_directory": str(directory),
        "quantization": "bitsandbytes NF4 4-bit, double quantization" if quantized else "unquantized",
        "compute_dtype": str(dtype), "device": str(model.device), "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "model_load_seconds": time.perf_counter() - started,
        "enable_thinking": False, "do_sample": False,
        "greedy_sampling_defaults": {"temperature":1.0,"top_p":1.0,"top_k":50},
        "max_input_tokens": _settings()[1], "max_output_tokens": 512,
        "decoding_note": "Greedy non-thinking decoding chosen for reproducible short extraction/wording, not the model card's sampling recommendation",
        "local_files_only": True, "trust_remote_code": False, "hosted_inference_calls": 0}
    _STATS["model_loads"] += 1
    _MODELS[key] = (tokenizer, model)
    _MODEL_PROVENANCE[key]=dict(_LAST_PROVENANCE)
    return tokenizer, model


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    if "<think>" in text or "</think>" in text:
        raise LocalOutputValidationError("The model returned an incomplete thinking block despite non-thinking mode.")
    return text.strip()


def generate_text(prompt: str, model_name: str | Path | None = None,
                  max_new_tokens: int = 256) -> str:
    """Generate one bounded, deterministic local response without truncating evidence."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Local-model prompt must be nonempty text")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be an integer in [1,512]")
    _, maximum = _settings()
    tokenizer, model = _load_model(model_name)
    import torch
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    input_count = int(inputs["input_ids"].shape[-1])
    if input_count > maximum:
        raise LocalModelError(f"Local prompt has {input_count} tokens, exceeding the configured {maximum}; reduce context instead of silently truncating evidence.")
    maximum_position=getattr(getattr(model,'config',None),'max_position_embeddings',None)
    if isinstance(maximum_position,int) and input_count+max_new_tokens>maximum_position:
        raise LocalModelError("Prompt plus requested output exceeds the model context limit; reduce context or output length.")
    _STATS["generation_calls"] += 1
    _STATS["input_tokens"] += input_count
    inputs = inputs.to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=1.0, top_p=1.0, top_k=50,
            num_beams=1, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    output = generated[0, input_count:]
    _STATS["output_tokens"] += int(output.shape[-1])
    _STATS["generation_milliseconds"] += int(1000 * (time.perf_counter() - started))
    text = _strip_thinking(tokenizer.decode(output, skip_special_tokens=True))
    if not text:
        raise LocalOutputValidationError("The local model produced no usable response text.")
    return text


def _json_object(text: str) -> dict:
    text = _strip_thinking(text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Local model did not return a JSON object")


def generate_json(prompt: str, schema: dict[str, Any], model_name: str | Path | None = None,
                  max_new_tokens: int = 512) -> dict:
    """Validate local JSON; allow one bounded repair without fabricating fallback data."""
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError("generate_json requires an object JSON schema")
    from .gemini import _schema_check
    current_prompt = prompt + "\nReturn exactly one JSON object matching this schema: " + json.dumps(schema)
    for attempt in range(2):
        text = generate_text(current_prompt, model_name=model_name, max_new_tokens=max_new_tokens)
        try:
            result = _json_object(text)
            _schema_check(result, schema)
            return result
        except (ValueError, RuntimeError) as exc:
            if attempt:
                _STATS["json_validation_failures"] += 1
                raise LocalOutputValidationError("Local JSON validation failed after one bounded repair; no template or invented result was substituted.") from exc
            _STATS["json_repairs"] += 1
            current_prompt = (prompt + "\nYour previous response was not valid for the required JSON schema. "
                "Return one corrected JSON object only, preserving facts from the original task. "
                "Do not add reasoning. Schema: " + json.dumps(schema) + "\nPrevious response: " + text[:2000])
    raise LocalOutputValidationError("Local JSON generation failed")


def provenance() -> dict[str, Any]:
    return dict(_LAST_PROVENANCE)


def stats() -> dict[str, Any]:
    result = {name: int(_STATS[name]) for name in ("model_loads", "generation_calls", "input_tokens",
        "output_tokens", "generation_milliseconds", "json_repairs", "json_validation_failures")}
    result.update(provenance())
    return result
