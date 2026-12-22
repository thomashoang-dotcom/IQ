"""Answer-only NYC adapters for the released ICDE 2025 EA and AA algorithms.

The training simulation uses sampled linear users on public catalog features. The
test oracle is supplied only to inference. The recommendations use the original
algorithms and the project's bounded interaction wrapper. Top-10 is a separate
terminal-score adapter over every catalog row.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from nyc_data import score_order

SOURCE = Path(__file__).resolve().parent / "icde_source"
MANIFEST_HASH = "0699890496d42ced84f00e76a040d97a3425e563153b5e2f88c539ddb76ece2c"


def _bytes_hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sources(repo):
    raw = (SOURCE / "manifest.json").read_bytes()
    if _bytes_hash(raw) != MANIFEST_HASH:
        raise ValueError("Pinned ICDE manifest failed SHA-256 verification")
    manifest = json.loads(raw)
    for directory, entries in ((SOURCE, manifest["notebook_adapter_sha256"]), (repo, manifest["files"])):
        for filename, expected in entries.items():
            if _bytes_hash((directory / filename).read_bytes()) != expected:
                raise ValueError(f"ICDE source differs from the archive: {filename}")
    from icde_source import isrl_adapter as native, isrl_feature_adapter as features

    # The original wrapper insists on a Git checkout. The portable snapshot has
    # exactly the same nine files and SHA-256 values as the original run receipt.
    def verify_snapshot(candidate):
        location = Path(candidate).resolve()
        for name, expected in manifest["files"].items():
            if _bytes_hash((location / name).read_bytes()) != expected:
                raise ValueError(f"ICDE checkout failed its archived source hash: {name}")
        return location

    native._verify_repo = verify_snapshot
    return native, features, manifest


def _policy_hash(arrays):
    digest = hashlib.sha256()
    for key, arr in sorted(arrays.items()):
        val = np.ascontiguousarray(arr)
        digest.update(_json_bytes([key, val.dtype.str, val.shape]))
        digest.update(memoryview(val).cast("B"))
    return digest.hexdigest()


@contextmanager
def _locked(lock_path):
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _train_or_load(native, modules, matrix, positions, ids, method, repo, params, cache_dir):
    torch = modules[0].torch
    eps = params["native_regret_threshold"]
    seed = params["training_seed"]
    actual = native._candidate_ids(matrix, positions)
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "numpy", "scipy", "swiglpk", "cvxpy", "qpsolvers")}
    identity = {
        **params, "method": method, "source_manifest": MANIFEST_HASH, "format": 1,
        "adapter_file_sha256": _bytes_hash(Path(__file__).read_bytes()),
        "versions": versions, "threads": 1, "shape": list(matrix.shape),
        "matrix_sha256": native._digest(matrix), "ids_sha256": _bytes_hash(_json_bytes(ids)),
        "candidates_sha256": native._digest(actual),
    }
    key = _bytes_hash(_json_bytes(identity))
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + ".npz")
    start = perf_counter()
    with _locked(cache_dir / (key + ".lock")):
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                receipt = json.loads(saved["receipt"].tobytes())
                state = {k: saved[k] for k in saved.files if k != "receipt"}
            if (receipt["identity"] != identity or receipt["weights_sha256"] != _policy_hash(state)
                    or receipt["training"]["dqn_updates"] < 1):
                raise ValueError("ICDE policy cache failed its recorded identity or model checksum")
            with native._random_stream(seed, torch):
                agent = native._new_agent(method, matrix.shape[1], 5, modules)
            agent.Q_eval.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
            agent.EPSILON = 0
            agent.Q_eval.eval()
            policy = native.ISRLPolicy(method, eps, 5, matrix.shape[1], identity["matrix_sha256"],
                                       False, actual, agent, modules, torch)
            return policy, receipt["training"], key, "reused", perf_counter()-start
        policy, training = native.train_isrl(
            repo, method, matrix, epsilon=eps, episodes=params["episodes"], seed=seed,
            action_space_size=5, episode_turn_cap=params["train_turn_cap"],
            training_seconds_cap=params["train_seconds"], candidate_ids=positions,
        )
        if policy is not None:
            state = {k: v.detach().cpu().numpy() for k, v in policy.agent.Q_eval.state_dict().items()}
            receipt = {"identity": identity, "training": training, "weights_sha256": _policy_hash(state)}
            with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as f:
                tmp = Path(f.name)
            try:
                np.savez_compressed(tmp, receipt=np.frombuffer(_json_bytes(receipt), dtype=np.uint8), **state)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        return policy, training, key, "fresh", perf_counter()-start


def run_icde(method, X, ids, ask, config, workdir):
    """Return row-position outputs. ask(i, j) returns A, B or tie for one charged turn.

    Optional config keys include seed, epsilon, max_turns, episodes, train_seconds,
    train_turn_cap, online_seconds, max_candidates, cache_dir and author_repo.
    Pass the same cache_dir between calls to share a policy on identical inputs.
    """
    method = method.upper()
    x = np.asarray(X, dtype=np.float64)
    ids = [i.item() if isinstance(i, np.generic) else i for i in ids]
    if method not in ("EA", "AA") or x.shape != (len(ids), 4) or len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("EA/AA needs a four-feature catalog and unique aligned IDs")
    eps = float(config.get("epsilon", .05))
    budget = config.get("max_turns", 15)
    if not 0 < eps or not np.isfinite(eps) or type(budget) is not int or not 0 <= budget <= 15:
        raise ValueError("Use epsilon > 0 and an integer online budget in 0..15")
    repo = Path(config.get("author_repo") or SOURCE / "author").resolve()
    base_seed = int(config.get("seed", 42))
    seeds = np.random.SeedSequence([base_seed, len(x), 4, {"AA": 321031, "EA": 741103}[method]]).spawn(2)
    train_seed, infer_seed = (int(s.generate_state(1)[0]) for s in seeds)
    params = {"native_regret_threshold": eps/(1+eps), "episodes": int(config.get("episodes", 256)),
              "train_turn_cap": int(config.get("train_turn_cap", 60)),
              "train_seconds": float(config.get("train_seconds", 180.0)), "training_seed": train_seed}
    cache_dir = Path(config.get("cache_dir") or Path(workdir) / "isrl_policies")
    transcript = []
    result = {"method": method, "completed": False, "status": "failed",
              "stopping_reason": None, "recommendation": None, "outputs": {}, "transcript": transcript,
              "charged_turns": 0, "comparisons": 0, "timing": {}, "diagnostics": {},
              "provenance": {"source_manifest_sha256": MANIFEST_HASH,
                             "algorithm": "Wang et al. ICDE 2025; released DQN and geometry",
                             "feature_model": "4 identity columns with archived numerical floor 1e-12; unit powers",
                             "top10": "adapter: terminal linear scores over all rows; ascending parcel ID on score ties",
                             "response_ties": "charged once; record tie; lower row position supplies the native binary weak cut"}}
    start = perf_counter()
    try:
        native, features, manifest = _sources(repo)
        mods = native._author_modules(repo)
        result["provenance"].update(commit=manifest["commit"], upstream=manifest["upstream"])
        result["timing"]["source_import_and_verification_seconds"] = perf_counter()-start
        fstart = perf_counter()
        matrix, fmap = features.build_isrl_features(x, method=method, max_dimensions=4)
        cstart = perf_counter()
        positions, pool = features.select_isrl_candidates(matrix, max_candidates=int(config.get("max_candidates", 192)))
        actual = native._candidate_ids(matrix, positions)
        result["timing"].update(feature_preprocessing_seconds=cstart-fstart,
                                candidate_preprocessing_seconds=perf_counter()-cstart)
        result["diagnostics"].update(candidate_pool=pool, distinct_candidate_positions=actual.tolist(),
                                     projected_features=False, feature_map=fmap, inference_seed=infer_seed,
                                     epsilon=eps, max_turns=budget, native_regret_threshold=params["native_regret_threshold"])
        torch = mods[0].torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with threadpool_limits(limits=1):
                policy, training, key, origin, prep = _train_or_load(
                    native, mods, matrix, positions, ids, method, repo, params, cache_dir)
                result["diagnostics"].update(training=training, policy_identity=key, policy_origin=origin)
                result["timing"].update(policy_preparation_seconds_this_call=prep,
                                        offline_training_seconds_original=training["training_seconds"],
                                        offline_training_seconds_this_call=training["training_seconds"] if origin=="fresh" else 0.)
                if policy is None:
                    result["stopping_reason"] = training["status"]
                    if training.get("training_stop_counts", {}).get("training_time_cap"):
                        result["status"] = "time_limited"
                    return result

                def answer(i, j):
                    choice = ask(i, j)
                    if choice not in ("A", "B", "tie"):
                        raise ValueError("ask must return A, B or tie")
                    winner = i if choice == "A" else j if choice == "B" else min(i, j)
                    transcript.append({"turn":len(transcript)+1, "type":"pairwise", "i":i, "j":j,
                                       "id_i":ids[i], "id_j":ids[j], "answer":choice,
                                       "binary_winner_position":winner})
                    return winner

                online = native.run_isrl(policy, matrix, answer, seed=infer_seed, total_turn_cap=budget,
                                         online_seconds_cap=float(config.get("online_seconds", 60.)),
                                         certificate_check=method=="EA")
        finally:
            torch.set_num_threads(old_threads)
        reason = online["stop_reason"]
        verified = online["native_exact_verified"]
        if reason == "native_exact" and verified is not True:
            reason = "candidate_pool_terminal" if len(actual)<len(x) else "native_terminal_unverified"
        status = ("time_limited" if reason=="time_cap" else "failed"
                  if reason in ("numeric_or_geometry_failure","infeasible") else "completed")
        result.update(status=status, completed=status=="completed", stopping_reason=reason)
        result["diagnostics"].update(native_stop=online["stop_reason"], recommendation_rule=online["recommendation_rule"],
                                     recommendation_turn=online["recommendation_turn"], native_exact_verified=verified,
                                     certificate_max_violation=online["certificate_max_violation"],
                                     ea_verification_scope="all rows in the four original catalog features" if verified is not None else None,
                                     detail=online.get("detail"), observed_answer_turns=online["questions"])
        result["timing"].update(recommendation_seconds=online["online_seconds"],
                                native_input_check_seconds=online["preprocess_seconds"],
                                answer_wait_seconds=online["answer_seconds"],
                                ea_verification_seconds=online.get("certificate_check_seconds",0.0))
        if status=="completed" and online["recommended_id"] is not None:
            result["recommendation"] = int(online["recommended_id"])
            s = perf_counter()
            result["outputs"]["top10"] = score_order(online["rank_scores"], ids)[:min(10,len(x))].tolist()
            extra = perf_counter()-s
            result["timing"].update(top10_adapter_seconds=extra, online_seconds=online["online_seconds"],
                                    top10_output_seconds=online["online_seconds"]+extra)
        elif online["recommended_id"] is not None:
            result["diagnostics"]["last_partial_recommendation"] = int(online["recommended_id"])
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        result["stopping_reason"] = "adapter_failed"
        result["diagnostics"]["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result.update(charged_turns=len(transcript), comparisons=len(transcript))
        result["timing"]["whole_call_wall_seconds"] = perf_counter()-start
        result["timing_scopes"] = {
            "source_import_and_verification_seconds": "dependency import and published-source hash checks",
            "feature_preprocessing_seconds": "catalog-wide four-feature identity mapping with native numerical floor",
            "candidate_preprocessing_seconds": "public candidate selection and duplicate geometry checks",
            "policy_preparation_seconds_this_call": "policy cache verification and loading or training plus atomic checkpoint write; includes any lock wait",
            "offline_training_seconds_original": "case-independent training cost of this specific catalog policy; repeated across reuses",
            "offline_training_seconds_this_call": "offline optimizer training newly run for this call; zero when a trained policy was reused",
            "online_seconds": "native inference through recommendation, excluding answer callback, preprocessing, training and optional verification",
            "recommendation_seconds": "native inference through recommendation, excluding answer callback, preprocessing, training and optional verification",
            "top10_output_seconds": "same recommendation path plus ranking of all catalog rows, excluding verification",
            "top10_adapter_seconds": "full-catalog score sorting and stable tie break after native recommendation",
            "native_input_check_seconds": "shape validation and native full-catalog identity check before inference",
            "answer_wait_seconds": "time in the supplied answer callback; excluded from native online time",
            "ea_verification_seconds": "optional EA terminal verification on all original catalog rows",
            "whole_call_wall_seconds": "entire invocation including source preparation, offline policy handling, online inference, feedback, and output",
        }
    return result
