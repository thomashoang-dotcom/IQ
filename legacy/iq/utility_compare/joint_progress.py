"""Atomic observable-only state for resuming a joint interaction.

No executable serialization or evaluator truth is accepted. Source, catalog,
elicited range, model and policy identities belong in the caller's immutable
``identity`` mapping; a different mapping is a hard error on load. The format
preserves optimizer coordinates, priors, bootstrap RNG and every answered
comparison instead of refitting or redrawing an approximation on resume.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import threading
from contextlib import contextmanager

import numpy as np

from .joint_learner import JointUtilityLearner, LEARNER_REVISION

SCHEMA_VERSION = 1
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_DIMENSION = 100000
MAX_ENSEMBLE = 256
MAX_ARRAY_VALUES = 8000000
MAX_ANSWERS = 14
_FORBIDDEN_KEYS = {"truth", "ground_truth", "evaluation_truth", "true_weights", "true_powers",
                   "hidden_weights", "hidden_powers", "oracle", "oracle_scores"}
_CONFIG_KEYS = {"d", "power_range", "seed", "ensemble_size", "fit_steps", "ensemble_steps",
                "temperature", "regularization", "semantic_strength", "allow_known_power",
                "ensemble_workers"}
_LEARNER_KEYS = {"schema_version", "learner_revision", "config", "params", "prior",
                 "ensemble_params", "ensemble_priors", "prior_scales", "power_global_std",
                 "observations", "mass_orders", "mass_ratios", "curvature_evidence",
                 "last_fit", "rng"}
_PAYLOAD_KEYS = {"identity", "learner", "policy_rng", "acquisition_rng", "history", "asked",
                 "parsed_preferences", "applied_preferences", "initial_weights", "initial_powers",
                 "interaction_seconds", "checkpoint_io_seconds", "pending"}


class JointProgressError(ValueError):
    """A checkpoint is invalid or belongs to a different scientific run."""


def _plain(value, depth=0):
    if depth > 64:
        raise JointProgressError("Progress structure is too deeply nested")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fiub" and value.dtype.itemsize<=8:
            # NumPy validates numerical finiteness in C; tolist then produces
            # JSON-native scalar values. Rewalking every float in Python was
            # a substantial cost for each full high-dimensional snapshot.
            if not np.isfinite(value).all():raise JointProgressError("Progress must contain finite JSON values only")
            return value.tolist()
        return _plain(value.tolist(), depth + 1)
    if isinstance(value, np.generic):
        return _plain(value.item(), depth + 1)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise JointProgressError("Progress mappings require string keys")
        if any(key.lower() in _FORBIDDEN_KEYS for key in value):
            raise JointProgressError("Evaluator-only fields cannot enter interaction progress")
        return {key: _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item, depth + 1) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    raise JointProgressError("Progress must contain finite JSON values only")


def _canonical(value):
    return _canonical_json(_plain(value))


def _canonical_json(value):
    """Encode an already validated JSON value without copying full model arrays."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def identity_fingerprint(identity):
    if not isinstance(identity, dict) or not identity:
        raise JointProgressError("An explicit immutable run identity is required")
    return hashlib.sha256(_canonical(identity)).hexdigest()


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum or (maximum is not None and value > maximum):
        raise JointProgressError(f"Invalid {name}")
    return int(value)


def _array(value, shape, name):
    array = np.asarray(value)
    if array.shape != tuple(shape) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise JointProgressError(f"Invalid progress array: {name}")
    return np.asarray(array, dtype=np.float64).copy()


def _rng_state(value):
    state = value.bit_generator.state if isinstance(value, np.random.Generator) else value
    state = _plain(state)
    if not isinstance(state, dict) or state.get("bit_generator") != "PCG64":
        raise JointProgressError("Progress RNG must use the current PCG64 generator")
    try:
        probe = np.random.PCG64()
        probe.state = copy.deepcopy(state)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise JointProgressError("Invalid progress RNG state") from exc
    return state


def export_learner_state(learner):
    """Snapshot a declared state allowlist; derived arrays are reconstructed."""
    if not isinstance(learner, JointUtilityLearner):
        raise JointProgressError("Expected a JointUtilityLearner")
    config = {key: getattr(learner, key) for key in _CONFIG_KEYS - {"allow_known_power"}}
    config["allow_known_power"] = learner.known_power_ablation
    state = {"schema_version": SCHEMA_VERSION, "learner_revision": learner.learner_revision,
             "config": config, "params": learner._params, "prior": learner._prior,
             "ensemble_params": learner._ensemble_params, "ensemble_priors": learner._ensemble_priors,
             "prior_scales": learner.prior_scales, "power_global_std": learner.power_global_std,
             "observations": [{"a": a, "b": b, "choice": choice} for a, b, choice in learner.observations],
             "mass_orders": learner.mass_orders, "mass_ratios": learner.mass_ratios,
             "curvature_evidence": learner.curvature_evidence, "last_fit": learner.last_fit,
             "rng": _rng_state(learner.rng)}
    return _plain(state)


def restore_learner_state(state, *, ensemble_workers=None, _already_plain=False):
    """Restore exact fitted coordinates and random stream without an extra fit."""
    if not _already_plain:state = _plain(state)
    if not isinstance(state, dict) or set(state) != _LEARNER_KEYS:
        raise JointProgressError("Unsupported learner progress fields")
    if state["schema_version"] != SCHEMA_VERSION or state["learner_revision"] != LEARNER_REVISION:
        raise JointProgressError("Learner progress revision mismatch")
    config = dict(state["config"])
    if set(config) != _CONFIG_KEYS:
        raise JointProgressError("Unsupported learner constructor fields")
    d = _integer(config["d"], "dimension", 1, MAX_DIMENSION)
    ensemble = _integer(config["ensemble_size"], "ensemble size", 1, MAX_ENSEMBLE)
    observations = state["observations"]
    if not isinstance(observations, list) or len(observations) > MAX_ANSWERS:
        raise JointProgressError("Progress exceeds the fourteen adaptive comparison cap")
    if (4 * d * (1 + ensemble) + 2 * d * len(observations)) > MAX_ARRAY_VALUES:
        raise JointProgressError("Progress state exceeds its array size bound")
    if ensemble_workers is not None:
        config["ensemble_workers"] = _integer(ensemble_workers, "ensemble workers", 1)
    learner = JointUtilityLearner(**config)
    learner._params = _array(state["params"], (2 * d,), "params")
    learner._prior = _array(state["prior"], (2 * d,), "prior")
    learner._ensemble_params = _array(state["ensemble_params"], (ensemble, 2 * d), "ensemble_params")
    learner._ensemble_priors = _array(state["ensemble_priors"], (ensemble, 2 * d), "ensemble_priors")
    for array in (learner._params, learner._prior, *learner._ensemble_params, *learner._ensemble_priors):
        if np.any(np.abs(array[d:]) > 20. + 1e-10):
            raise JointProgressError("Progress power coordinates exceed the numerical guard")
    learner.prior_scales = _array(state["prior_scales"], (2,), "prior scales")
    if np.any(learner.prior_scales <= 0):
        raise JointProgressError("Progress prior scales must be positive")
    global_std = state["power_global_std"]
    if isinstance(global_std, bool) or not np.isfinite(global_std) or global_std <= 0:
        raise JointProgressError("Invalid global power prior scale")
    learner.power_global_std = float(global_std)
    for key, length, apply in (("mass_orders", 2, learner.add_mass_order),
                               ("mass_ratios", 4, learner.add_mass_ratio),
                               ("curvature_evidence", 2, learner.add_curvature_evidence)):
        entries = state[key]
        if not isinstance(entries, list) or len(entries) > 2 * d + 64:
            raise JointProgressError("Invalid or oversized semantic progress evidence")
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != length:
                raise JointProgressError("Malformed semantic progress evidence")
            apply(*entry)
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != {"a", "b", "choice"}:
            raise JointProgressError("Malformed progress observation")
        a = _array(observation["a"], (d,), "observed first item")
        b = _array(observation["b"], (d,), "observed second item")
        if np.any((a < 0) | (a > 1)) or np.any((b < 0) | (b > 1)):
            raise JointProgressError("Progress observations must remain normalized")
        choice = observation["choice"]
        if isinstance(choice, bool) or choice not in (-1, 0, 1):
            raise JointProgressError("Invalid saved comparison answer")
        learner.observations.append((a, b, int(choice)))
    if not isinstance(state["last_fit"], dict):
        raise JointProgressError("Malformed fit progress diagnostic")
    learner.last_fit = copy.deepcopy(state["last_fit"])
    learner.rng.bit_generator.state = _rng_state(state["rng"])
    learner._publish()
    return learner


def _pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise JointProgressError("Progress pair must have two item indices")
    first, second = (_integer(index, "item index") for index in value)
    if first == second:
        raise JointProgressError("Progress pair must compare different items")
    return tuple(sorted((first, second)))


def _validate_payload(payload, identity, *, learner=None):
    if isinstance(payload, dict) and set(payload) == _PAYLOAD_KEYS - {"checkpoint_io_seconds"}:
        payload = {**payload, "checkpoint_io_seconds": 0.}
    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
        raise JointProgressError("Unsupported interaction progress fields")
    if identity_fingerprint(payload["identity"]) != identity_fingerprint(identity):
        raise JointProgressError("Progress identity/source/catalog/model/policy mismatch; choose a matching checkpoint")
    if learner is None:learner = restore_learner_state(payload["learner"])
    if "d" in identity and identity["d"] != learner.d:
        raise JointProgressError("Progress dimension disagrees with its catalog identity")
    if "power_range" in identity and not np.array_equal(np.asarray(identity["power_range"]), learner.power_range):
        raise JointProgressError("Progress powers disagree with the elicited range identity")
    history, asked = payload["history"], payload["asked"]
    if not isinstance(history, list) or len(history) > MAX_ANSWERS or len(history) != learner.observation_count:
        raise JointProgressError("Progress history and answered observations disagree")
    if not isinstance(asked, list):
        raise JointProgressError("Malformed saved asked-pair set")
    pairs = [_pair(record["pair"]) for record in history if isinstance(record, dict) and "pair" in record]
    saved_pairs = [_pair(pair) for pair in asked]
    if len(pairs) != len(history) or len(set(pairs)) != len(pairs) or len(set(saved_pairs)) != len(saved_pairs) or set(pairs) != set(saved_pairs):
        raise JointProgressError("Progress asked-pair set disagrees with completed history")
    if "n" in identity:
        n = _integer(identity["n"], "catalog size", 1)
        if any(second >= n for _, second in pairs):
            raise JointProgressError("Saved comparison lies outside its catalog")
    for index, record in enumerate(history):
        if record.get("choice") != learner.observations[index][2]:
            raise JointProgressError("Saved answer disagrees with fitted observation")
        if "round" in record and record["round"] != index + 1:
            raise JointProgressError("Saved interaction rounds are not consecutive")
    for key in ("policy_rng", "acquisition_rng"):
        _rng_state(payload[key])
    w = _array(payload["initial_weights"], (learner.d,), "initial weights")
    p = _array(payload["initial_powers"], (learner.d,), "initial powers")
    lo, hi = learner.power_range
    if np.any(w < 0) or not np.isclose(w.sum(), 1., rtol=0., atol=1e-8) or np.any((p < lo) | (p > hi)):
        raise JointProgressError("Invalid initial parameter reference")
    for field in ("interaction_seconds", "checkpoint_io_seconds"):
        elapsed = payload[field]
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not np.isfinite(elapsed) or elapsed < 0:
            raise JointProgressError("Invalid accumulated time: " + field)
    if not isinstance(payload["parsed_preferences"], dict) or not isinstance(payload["applied_preferences"], dict):
        raise JointProgressError("Malformed initial observable preference evidence")
    pending = payload["pending"]
    if pending is not None:
        if not isinstance(pending, dict) or "pair" not in pending or _pair(pending["pair"]) in set(pairs) or len(history) >= MAX_ANSWERS:
            raise JointProgressError("Invalid pending comparison progress")
        if "n" in identity and _pair(pending["pair"])[1] >= identity["n"]:
            raise JointProgressError("Pending comparison lies outside its catalog")
        if "choice" in pending and (isinstance(pending["choice"], bool) or pending["choice"] not in (-1, 0, 1)):
            raise JointProgressError("Invalid pending saved answer")
    return payload


# Full snapshots remain readable as JSON. Prepared/answered changes contain no
# numerical learner arrays and live in a small, integrity-checked event journal.
STORAGE_VERSION = 2
JOURNAL_VERSION = 1
MAX_JOURNAL_BYTES = 32 * 1024 * 1024
MAX_JOURNAL_EVENTS = 4096
_ZERO_HASH = "0" * 64
_MUTABLE_KEYS = {"policy_rng", "acquisition_rng", "interaction_seconds", "checkpoint_io_seconds", "pending"}
_CACHE = {}
_CACHE_LOCK = threading.RLock()
_PROCESS_PROFILE = {}


def _paths(path):
    path=Path(path)
    return path,path.with_name(path.name+".previous"),path.with_name(path.name+".journal.json")


def has_joint_progress(path):
    current,previous,journal=_paths(path)
    return current.is_file() or previous.is_file() or journal.is_file()


def _token(path):
    try:
        value=path.stat()
        return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns
    except FileNotFoundError:return None


def _tokens(path):
    return tuple(_token(item) for item in _paths(path))


@contextmanager
def _case_lock(path):
    """Enforce the documented single active writer per case on Linux/Colab."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name(path.name+".lock").open("a+b") as stream:
        try:import fcntl
        except ImportError:fcntl=None
        if fcntl is not None:
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise JointProgressError("Another writer is using this interaction checkpoint") from exc
        try:yield
        finally:
            if fcntl is not None:fcntl.flock(stream,fcntl.LOCK_UN)


def _sync_directory(path):
    try:
        descriptor=os.open(path,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    except OSError:pass


def _write_atomic(path,encoded,*,previous=None):
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode="wb",prefix=path.name+".",suffix=".tmp",dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        if previous is not None and path.is_file():
            # Rename, rather than copy, keeps the previous complete generation
            # without writing its full numerical state a second time.
            os.replace(path,previous)
        os.replace(temporary,path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def _state_digest(learner):
    """Hash declared fitted state directly, without list export or reconstruction."""
    if not isinstance(learner,JointUtilityLearner):raise JointProgressError("Expected a JointUtilityLearner")
    digest=hashlib.sha256()
    config={key:getattr(learner,key) for key in _CONFIG_KEYS-{"allow_known_power","ensemble_workers"}}
    config["allow_known_power"]=learner.known_power_ablation
    digest.update(_canonical({"config":config,"learner_revision":learner.learner_revision,
        "mass_orders":learner.mass_orders,"mass_ratios":learner.mass_ratios,
        "curvature_evidence":learner.curvature_evidence,"last_fit":learner.last_fit,
        "power_global_std":learner.power_global_std,"rng":_rng_state(learner.rng)}))
    for name in ("_params","_prior","_ensemble_params","_ensemble_priors","prior_scales"):
        value=np.ascontiguousarray(getattr(learner,name),dtype=np.float64)
        digest.update(name.encode());digest.update(str(value.shape).encode());digest.update(memoryview(value).cast("B"))
    for a,b,choice in learner.observations:
        for value in (a,b):
            value=np.ascontiguousarray(value,dtype=np.float64)
            digest.update(str(value.shape).encode());digest.update(memoryview(value).cast("B"))
        digest.update(str(int(choice)).encode())
    return digest.hexdigest()


def _context_digest(payload):
    return hashlib.sha256(_canonical_json({key:payload[key] for key in _PAYLOAD_KEYS-(_MUTABLE_KEYS|{"learner"})})).hexdigest()


def _read_json(path,limit,kind):
    if not path.is_file() or path.stat().st_size>limit:raise JointProgressError(kind+" exceeds its size bound or is not a regular file")
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError,UnicodeError,RecursionError) as exc:raise JointProgressError(kind+" is incomplete or malformed") from exc


def _read_snapshot(path,identity):
    envelope=_read_json(path,MAX_FILE_BYTES,"Progress file")
    if not isinstance(envelope,dict):raise JointProgressError("Unsupported progress format")
    version=envelope.get("schema_version")
    expected={"schema_version","payload_sha256","payload"}
    if version==STORAGE_VERSION:expected|={"recovery","recovery_sha256"}
    elif version!=SCHEMA_VERSION:raise JointProgressError("Unsupported progress format")
    if set(envelope)!=expected:raise JointProgressError("Unsupported progress format")
    payload=_plain(envelope["payload"])
    if hashlib.sha256(_canonical_json(payload)).hexdigest()!=envelope["payload_sha256"]:
        raise JointProgressError("Progress integrity checksum mismatch")
    if identity_fingerprint(payload.get("identity"))!=identity_fingerprint(identity):
        raise JointProgressError("Progress identity/source/catalog/model/policy mismatch; choose a matching checkpoint")
    learner=restore_learner_state(payload["learner"],_already_plain=True)
    payload=_validate_payload(payload,identity,learner=learner)
    state=_state_digest(learner);context=_context_digest(payload)
    if version==STORAGE_VERSION:
        recovery=envelope["recovery"]
        if hashlib.sha256(_canonical(recovery)).hexdigest()!=envelope["recovery_sha256"]:
            raise JointProgressError("Progress recovery metadata checksum mismatch")
        if set(recovery)!={"state_sha256","context_sha256","applied_journal_sequence","applied_journal_sha256","statistics"}:
            raise JointProgressError("Unsupported recovery metadata")
        if recovery["state_sha256"]!=state or recovery["context_sha256"]!=context:
            raise JointProgressError("Progress fitted-state integrity mismatch")
        _integer(recovery["applied_journal_sequence"],"applied journal sequence",0,MAX_JOURNAL_EVENTS)
    else:
        recovery={"state_sha256":state,"context_sha256":context,"applied_journal_sequence":0,
            "applied_journal_sha256":_ZERO_HASH,"statistics":{"full_snapshot_writes":0,"full_snapshot_payload_bytes":0}}
    return {"payload":payload,"payload_sha256":envelope["payload_sha256"],"recovery":recovery,
        "learner":learner,"read_path":path}


def _read_events(path,identity):
    if not path.exists():return []
    journal=_read_json(path,MAX_JOURNAL_BYTES,"Progress journal")
    if (not isinstance(journal,dict) or set(journal)!={"schema_version","identity_sha256","events"}
            or journal["schema_version"]!=JOURNAL_VERSION):raise JointProgressError("Unsupported progress journal")
    if journal["identity_sha256"]!=identity_fingerprint(identity):raise JointProgressError("Progress journal identity mismatch")
    events=journal["events"]
    if not isinstance(events,list) or len(events)>MAX_JOURNAL_EVENTS:raise JointProgressError("Progress journal exceeds its event bound")
    previous=_ZERO_HASH
    for index,event in enumerate(events,1):
        if not isinstance(event,dict) or set(event)!={"body","sha256"}:raise JointProgressError("Malformed journal event")
        body=_plain(event["body"])
        if set(body)!={"sequence","previous_sha256","base_snapshot_sha256","base_state_sha256","base_context_sha256",
                "base_history_count","question_id","kind","metadata","base_snapshot_statistics"}:
            raise JointProgressError("Unsupported journal event fields")
        if body["sequence"]!=index or body["previous_sha256"]!=previous:
            raise JointProgressError("Progress journal sequence mismatch")
        if hashlib.sha256(_canonical_json(body)).hexdigest()!=event["sha256"]:
            raise JointProgressError("Progress journal checksum mismatch")
        if set(body["metadata"])!=_MUTABLE_KEYS:raise JointProgressError("Unsupported compact journal fields")
        _integer(body["base_history_count"],"journal history count",0,MAX_ANSWERS)
        if body["kind"] not in {"prepared","answered","metadata"}:raise JointProgressError("Invalid journal event kind")
        previous=event["sha256"]
    return events


def _storage(path,identity):
    path=Path(path).resolve();key=str(path);tokens=_tokens(path)
    cached=_CACHE.get(key)
    if cached is not None and cached["tokens"]==tokens:
        if cached["identity"]!=identity_fingerprint(identity):raise JointProgressError("Progress identity mismatch")
        return cached
    current,previous,journal=_paths(path)
    events=_read_events(journal,identity)
    selected=None;original_error=None
    for candidate in (current,previous):
        if not candidate.exists():continue
        try:selected=_read_snapshot(candidate,identity);break
        except JointProgressError as exc:
            # A requested different identity is never an excuse to fall back.
            if "mismatch; choose" in str(exc):raise
            original_error=exc
    if selected is None:
        if original_error is not None:raise original_error
        if events:raise JointProgressError("Durable journal exists without a recoverable fitted snapshot")
        return None
    applied=selected["recovery"]["applied_journal_sequence"]
    if applied>len(events):raise JointProgressError("Progress journal is missing acknowledged events")
    expected=events[applied-1]["sha256"] if applied else _ZERO_HASH
    if selected["recovery"]["applied_journal_sha256"]!=expected:
        raise JointProgressError("Progress snapshot/journal lineage mismatch")
    selected.update(events=events,identity=identity_fingerprint(identity),tokens=tokens,
        recovered_from_previous=selected["read_path"]==previous)
    _CACHE[key]=selected
    return selected


def _pending_transition(old,new):
    if old is None:return
    if new is None:raise JointProgressError("Cannot discard a pending question or durable answer without committing its fit")
    if tuple(old["pair"])!=tuple(new["pair"]):raise JointProgressError("Cannot replace or reverse a pending question")
    if old.get("record")!=new.get("record"):raise JointProgressError("Cannot replace the grounded pending question record")
    if "choice" in old and ("choice" not in new or old["choice"]!=new["choice"]):
        raise JointProgressError("Cannot discard or change a durable answer")


def _apply_event(payload,event,identity,learner):
    candidate={**payload,**copy.deepcopy(event["body"]["metadata"])}
    _validate_payload(candidate,identity,learner=learner)
    _pending_transition(payload["pending"],candidate["pending"])
    return candidate


def _effective(storage,identity,pair_resolver=None,*,copy_payload=True):
    payload=copy.deepcopy(storage["payload"]) if copy_payload else storage["payload"]
    learner=storage["learner"]
    state=storage["recovery"]["state_sha256"];context=storage["recovery"]["context_sha256"]
    replayed=0
    for event in storage["events"][storage["recovery"]["applied_journal_sequence"]:]:
        body=event["body"]
        if body["base_state_sha256"]!=state or body["base_context_sha256"]!=context:
            pending=payload["pending"]
            if pending is None or "choice" not in pending or pair_resolver is None:
                raise JointProgressError("Newer durable journal state requires a matching snapshot or pair_resolver replay")
            # Fallback from a lost/corrupt newest snapshot may cross one already
            # fitted answer. Reconstruct from recorded observations only.
            learner=restore_learner_state(payload["learner"])
            a,b=map(int,pending["pair"]);first,second=pair_resolver(a,b)
            learner.observe(first,second,int(pending["choice"]))
            record=copy.deepcopy(pending.get("record",{}))
            record.update(pair=[a,b],choice=int(pending["choice"]),round=len(payload["history"])+1,fit=copy.deepcopy(learner.last_fit))
            payload["history"].append(record);payload["asked"].append(list(sorted((a,b))))
            payload["asked"].sort()
            payload["learner"]=export_learner_state(learner);payload["pending"]=None
            state=_state_digest(learner);context=_context_digest(payload);replayed+=1
            if body["base_state_sha256"]!=state or body["base_context_sha256"]!=context:
                raise JointProgressError("Replayed answer differs from the recorded fitted state")
        if body["base_history_count"]!=len(payload["history"]):raise JointProgressError("Journal question-count lineage mismatch")
        payload=_apply_event(payload,event,identity,learner)
    return payload,replayed


def _metadata(identity,learner,policy_rng,acquisition_rng,history,asked,parsed_preferences,applied_preferences,
              initial_weights,initial_powers,interaction_seconds,pending,checkpoint_io_seconds):
    return _plain({"identity":identity,"policy_rng":_rng_state(policy_rng),"acquisition_rng":_rng_state(acquisition_rng),
        "history":history,"asked":sorted(_pair(pair) for pair in asked),"parsed_preferences":parsed_preferences,
        "applied_preferences":applied_preferences,"initial_weights":initial_weights,"initial_powers":initial_powers,
        "interaction_seconds":interaction_seconds,"checkpoint_io_seconds":checkpoint_io_seconds,"pending":pending})


def _acknowledged(events,payload,starting):
    applied=starting;count=len(payload["history"])
    for event in events[starting:]:
        body=event["body"];base=body["base_history_count"];pending=body["metadata"]["pending"]
        if base>count:break
        if base==count:
            if pending!=payload["pending"]:break
        elif pending is not None:
            recorded=payload["history"][base]
            if tuple(recorded["pair"])!=tuple(pending["pair"]) or ("choice" in pending and recorded["choice"]!=pending["choice"]):
                raise JointProgressError("Snapshot would discard or change a journaled answer")
        applied=body["sequence"]
    return applied


def save_joint_progress(path, *, identity, learner, policy_rng, acquisition_rng, history, asked,
                        parsed_preferences, applied_preferences, initial_weights, initial_powers,
                        interaction_seconds, pending=None, checkpoint_io_seconds=0.):
    """Write a full fitted snapshot or a compact prepared/answered journal event."""
    started=time.perf_counter();path=Path(path).resolve()
    with _CACHE_LOCK,_case_lock(path):
        storage=_storage(path,identity)
        payload=_metadata(identity,learner,policy_rng,acquisition_rng,history,asked,parsed_preferences,applied_preferences,
            initial_weights,initial_powers,interaction_seconds,pending,checkpoint_io_seconds)
        state=_state_digest(learner);context=_context_digest(payload)
        if (storage is not None and state==storage["recovery"]["state_sha256"]
                and context==storage["recovery"]["context_sha256"]):
            effective,_=_effective(storage,identity,copy_payload=False)
            candidate={**payload,"learner":storage["payload"]["learner"]}
            _validate_payload(candidate,identity,learner=learner)
            _pending_transition(effective["pending"],pending)
            events=storage["events"]
            if len(events)>=MAX_JOURNAL_EVENTS:raise JointProgressError("Progress journal exceeds its event bound")
            kind="metadata" if pending is None else "answered" if "choice" in pending else "prepared"
            body={"sequence":len(events)+1,"previous_sha256":events[-1]["sha256"] if events else _ZERO_HASH,
                "base_snapshot_sha256":storage["payload_sha256"],"base_state_sha256":state,"base_context_sha256":context,
                "base_history_count":len(history),"question_id":None if pending is None else f"{identity_fingerprint(identity)[:16]}:Q{len(history)+2}",
                "kind":kind,"metadata":{key:payload[key] for key in _MUTABLE_KEYS},
                "base_snapshot_statistics":storage["recovery"]["statistics"]}
            event={"body":body,"sha256":hashlib.sha256(_canonical_json(body)).hexdigest()}
            updated=[*events,event]
            encoded=_canonical_json({"schema_version":JOURNAL_VERSION,"identity_sha256":identity_fingerprint(identity),"events":updated})
            if len(encoded)>MAX_JOURNAL_BYTES:raise JointProgressError("Progress journal exceeds its size bound")
            _write_atomic(_paths(path)[2],encoded)
            storage["events"]=updated;storage["tokens"]=_tokens(path)
            kind="journal"
        else:
            payload["learner"]=export_learner_state(learner)
            validated_learner=restore_learner_state(payload["learner"],_already_plain=True)
            _validate_payload(payload,identity,learner=validated_learner)
            if storage is not None:
                previous_count=len(storage["payload"]["history"])
                if len(history)<previous_count or payload["history"][:previous_count]!=storage["payload"]["history"]:
                    raise JointProgressError("Cannot roll back or rewrite committed question history")
                if len(history)==previous_count:
                    old,_=_effective(storage,identity,copy_payload=False)
                    _pending_transition(old["pending"],payload["pending"])
            events=[] if storage is None else storage["events"]
            starting=0 if storage is None else storage["recovery"]["applied_journal_sequence"]
            applied=_acknowledged(events,payload,starting)
            body=_canonical_json(payload)
            previous_stats={} if storage is None else storage["recovery"]["statistics"]
            for event in events:
                observed=event["body"]["base_snapshot_statistics"]
                if observed.get("full_snapshot_writes",0)>previous_stats.get("full_snapshot_writes",0):previous_stats=observed
            statistics={"full_snapshot_writes":int(previous_stats.get("full_snapshot_writes",0))+1,
                "full_snapshot_payload_bytes":int(previous_stats.get("full_snapshot_payload_bytes",0))+len(body)}
            recovery={"state_sha256":state,"context_sha256":context,"applied_journal_sequence":applied,
                "applied_journal_sha256":events[applied-1]["sha256"] if applied else _ZERO_HASH,"statistics":statistics}
            envelope={"schema_version":STORAGE_VERSION,"payload_sha256":hashlib.sha256(body).hexdigest(),"payload":payload,
                "recovery":recovery,"recovery_sha256":hashlib.sha256(_canonical_json(recovery)).hexdigest()}
            encoded=_canonical_json(envelope)
            if len(encoded)>MAX_FILE_BYTES:raise JointProgressError("Progress file exceeds its size bound")
            if storage is not None and storage["recovered_from_previous"]:
                # Keep the valid previous generation; do not overwrite it with
                # a known corrupt current file while recovering.
                if path.exists():os.replace(path,path.with_name(path.name+".corrupt"))
                previous=None
            else:previous=_paths(path)[1]
            _write_atomic(path,encoded,previous=previous)
            _CACHE[str(path)]={"payload":payload,"payload_sha256":envelope["payload_sha256"],
                "recovery":recovery,"learner":validated_learner,"read_path":path,"events":events,
                "identity":identity_fingerprint(identity),"tokens":_tokens(path),"recovered_from_previous":False}
            kind="full_snapshot"
        profile=_PROCESS_PROFILE.setdefault(str(path),{"session_save_seconds":0.,"session_full_snapshot_writes":0,"session_journal_writes":0})
        elapsed=time.perf_counter()-started
        profile["session_save_seconds"]+=elapsed;profile["last_save_seconds"]=elapsed;profile["last_save_kind"]=kind
        profile["session_full_snapshot_writes" if kind=="full_snapshot" else "session_journal_writes"]+=1
    return path


def load_joint_progress(path, *, identity, pair_resolver=None):
    """Merge validated journal changes; never request a stored answer again."""
    identity_fingerprint(identity);path=Path(path).resolve()
    with _CACHE_LOCK,_case_lock(path):
        storage=_storage(path,identity)
        if storage is None:return None
        payload,replayed=_effective(storage,identity,pair_resolver)
        if replayed:
            # Commit replayed fitted state before the engine continues to the
            # newest pending event. These are fits, not additional questions.
            restored=restore_learner_state(payload["learner"])
            kwargs={key:payload[key] for key in _PAYLOAD_KEYS-{"identity","learner"}}
            # The process-level lock is reentrant; release the filesystem lock
            # before invoking the public writer below.
        else:return payload
    save_joint_progress(path,identity=identity,learner=restored,**kwargs)
    return payload


def progress_statistics(path, *, identity=None):
    """Committed counts/bytes plus explicitly session-local save timings."""
    path=Path(path).resolve()
    with _CACHE_LOCK,_case_lock(path):
        if identity is None:
            for candidate in _paths(path)[:2]:
                if candidate.is_file():
                    value=_read_json(candidate,MAX_FILE_BYTES,"Progress file")
                    identity=value.get("payload",{}).get("identity");break
            if identity is None:return {"full_snapshot_writes":0,"journal_writes":0}
        storage=_storage(path,identity)
        if storage is None:return {"full_snapshot_writes":0,"journal_writes":0}
        statistics=dict(storage["recovery"]["statistics"])
        statistics.update(journal_writes=len(storage["events"]),
            journal_payload_bytes=sum(len(_canonical_json(event["body"])) for event in storage["events"]),
            recovered_from_previous=storage["recovered_from_previous"],
            storage_schema=STORAGE_VERSION,statistics_scope="Committed full snapshots and compact journal events; timing counters are local to this process")
        statistics.update(_PROCESS_PROFILE.get(str(path),{}))
        return statistics


