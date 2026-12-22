"""NYC sales adapter for the archived, continuous-power IQ v4 interactive system."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from utility_compare.joint_certified_membership import certified_joint_membership
from utility_compare.joint_data import score_values
from utility_compare.joint_experiment import plain, run_joint_system
from utility_compare.joint_policy import verify_evaluation_seed
from utility_compare.joint_progress import load_joint_progress
from nyc_data import FEATURE_NAMES, score_order

POLICY_SHA256 = "fc1d3b238f4b2b3db404417cd4cbf1ab2a54bc5b5db08e7729aa16946f53b6b2"
POLICY_FILE = Path(__file__).resolve().with_name("iq_policy.json")
OPENING = "I am comparing properties and have not stated any definite priorities yet."
ANSWERS = {"A": 1, "B": -1, "tie": 0}
LABELS = {value: key for key, value in ANSWERS.items()}
GENERATION_COUNTERS = ("generation_calls", "input_tokens", "output_tokens", "generation_milliseconds",
                       "json_repairs", "json_validation_failures")


class SalesCatalog:
    def __init__(self, X, ids, names):
        self.X = np.asarray(X, dtype=np.float64)
        self.names = tuple(names)
        self.attribute_names = self.names
        self.ids = tuple(map(str, ids))
        if self.X.ndim != 2 or min(self.X.shape) < 1 or len(self.X) < 2:
            raise ValueError("IQ needs at least two rows and one benefit attribute")
        self.n, self.d = self.X.shape
        if len(self.ids) != self.n or len(set(self.ids)) != self.n:
            raise ValueError("Catalog IDs must be unique and match matrix rows")
        if len(self.names) != self.d or len(set(self.names)) != self.d:
            raise ValueError("Feature names must be unique and match matrix columns")
        if any(not isinstance(n, str) or not n.strip() or any(c in n for c in "=;:\n") for n in self.names):
            raise ValueError("Supply feature names without evidence delimiters")
        if not np.isfinite(self.X).all() or np.any((self.X < 0) | (self.X > 1)):
            raise ValueError("IQ requires normalized, finite benefit scores in [0,1]")

    def read_paragraph(self, index):
        facts = "; ".join(f"{name}={float(value)!r}" for name, value in zip(self.names, self.X[index]))
        return f"Property T{index} has normalized benefits {facts}."


def _language_setup(stack, backend, config, workdir):
    """Initialize and warm a real model before the measured online interval."""
    if backend == "template":
        return None, {"backend": "grounded numeric template"}
    if backend == "qwen-cpu":
        from v4_rental_qwen import QwenCPUBackend

        model = stack.enter_context(QwenCPUBackend(config["iq_gguf"],
                                        llama_server=config.get("llama_server"),
                                        threads=int(config.get("iq_model_threads", 2))))
        return str(model.gguf_path), model.provenance()
    if backend == "qwen-gpu":
        import torch
        from utility_compare import local_llm

        if not torch.cuda.is_available():
            raise RuntimeError("The qwen-gpu path needs a CUDA runtime")
        cache = config.get("iq_model_dir") or (Path(workdir).parent / "model-cache" / "Qwen3-8B")
        model_path = local_llm.download_model(local_llm.DEFAULT_LOCAL_MODEL, cache, local_llm.DEFAULT_LOCAL_REVISION)
        local_llm.generate_text("Reply with OK.", model_name=model_path, max_new_tokens=8)
        return str(model_path), local_llm.provenance()
    raise ValueError("iq_backend must be template, qwen-cpu, or qwen-gpu")


def run_iq(X, ids, ask, config, workdir):
    """Execute a neutral-opening pilot; the caller checkpoints completed method records atomically.

    An optional native journal restores validated answers, learner state and RNGs.
    The adapter sees the public power range and observes choices only through ask(i,j).
    """
    from utility_compare import local_llm

    catalog = SalesCatalog(X, ids, config.get("feature_names", FEATURE_NAMES))
    eps = float(config.get("epsilon", 0.05))
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("Invalid query tolerance")
    bounds = tuple(map(float, config["power_range"]))
    if len(bounds) != 2 or not all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1]:
        raise ValueError("Expected a positive increasing power range")
    seed = int(config.get("iq_seed", config.get("seed", 73137)))
    policy_file = Path(config.get("iq_policy_path", POLICY_FILE))
    policy_bytes = policy_file.read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != POLICY_SHA256:
        raise ValueError("IQ policy checksum does not match the archived trained selector")
    policy = json.loads(policy_bytes)
    verify_evaluation_seed(seed, policy["training_config"], user_seed=config.get("user_seed"))
    backend = config.get("iq_backend", "template")
    caps = {"new_certify_seconds": float(config.get("iq_certify_seconds", 15.0)),
            "new_certify_candidates": int(config.get("iq_certify_candidates", 64)),
            "new_certify_anchors": int(config.get("iq_certify_anchors", 4))}
    range_answer = f"All of my attribute powers lie between {bounds[0]} and {bounds[1]}."
    progress_path = config.get("iq_progress_path")
    identity = None
    prior = None
    restored_answers = []
    if progress_path is not None:
        public_identity = config.get("iq_progress_identity")
        if not isinstance(public_identity, dict) or not public_identity:
            raise ValueError("IQ recovery requires the runner's immutable case and method identity")
        identity = {"case": public_identity, "adapter_format": 1, "algorithm_seed": seed,
                    "power_range": list(bounds), "epsilon": eps, "public_names": list(catalog.names),
                    "shape": list(catalog.X.shape), "policy": POLICY_SHA256,
                    "matrix_sha256": hashlib.sha256(np.ascontiguousarray(catalog.X).tobytes()).hexdigest(),
                    "ids_sha256": hashlib.sha256(json.dumps(catalog.ids, ensure_ascii=True).encode()).hexdigest(),
                    "opening": OPENING, "backend": backend, "certifier_limits": caps}
        prior = load_joint_progress(progress_path, identity=identity,
                                    pair_resolver=lambda i, j: (catalog.X[i], catalog.X[j]))
        if prior is not None:
            restored = list(prior["history"])
            pending = prior.get("pending")
            if pending is not None and "choice" in pending:
                restored.append(pending)
            restored_answers = [(int(q["pair"][0]), int(q["pair"][1]), LABELS[int(q["choice"])]) for q in restored]
    waits = 0.0
    pairs = []

    def compare(i, j):
        nonlocal waits
        start = perf_counter()
        answer = ask(int(i), int(j))
        waits += perf_counter() - start
        if answer not in ANSWERS:
            raise ValueError("The IQ comparison response must be A, B, or tie")
        pairs.append((int(i), int(j), answer))
        return ANSWERS[answer]

    with ExitStack() as stack:
        started = perf_counter()
        model_name, model_identity = _language_setup(stack, backend, config, workdir)
        setup_seconds = perf_counter() - started
        before = local_llm.stats() if backend != "template" else {}
        started = perf_counter()
        result = run_joint_system(
            catalog, range_answer, OPENING, list(catalog.names), compare,
            checkpoint=policy_file, questions=15, seed=seed, epsilon=eps,
            backend="template" if backend == "template" else "huggingface", model_name=model_name,
            particles=8, fit_steps=80, ensemble_steps=12, ensemble_workers=1,
            wording_mode="grounded", feedback_mode="truthful",
            progress_path=progress_path, progress_identity=identity, **caps)
        native_session_seconds = perf_counter() - started
        after = local_llm.stats() if backend != "template" else {}

    usage = {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in GENERATION_COUNTERS}
    resumed = bool(result["resumed_interaction"])
    if resumed != (prior is not None):
        raise RuntimeError("IQ recovery origin changed during this run")
    if backend != "template" and usage["generation_calls"] < (1 if resumed else 2):
        raise RuntimeError("Real IQ requires a measured summary and a measured opening on a fresh run")
    if any(result["applied_preferences"].values()):
        raise RuntimeError("The neutral opening unexpectedly supplied operative preference evidence")
    transcript = [{"kind": "range", "turn": 1, "question": result["range_question"]["question"],
                   "answer": range_answer, "power_range": list(bounds), "cost": 1}]
    all_answers = restored_answers + pairs
    for event, answered in zip(result["trace"], all_answers, strict=True):
        i, j = map(int, event["pair"])
        label = LABELS[int(event["choice"])]
        if (i, j, label) != answered:
            raise RuntimeError("The stored IQ transcript disagrees with the answers collected")
        transcript.append({"kind": "pair", "turn": int(event["question_number"]),
                           "i": i, "j": j, "left_id": catalog.ids[i], "right_id": catalog.ids[j],
                           "answer": label, "cost": 1, "question": event["wording"]})
    if (result["questions_total"] != len(transcript)
            or len({tuple(sorted(p[:2])) for p in all_answers}) != len(all_answers)):
        raise RuntimeError("IQ charged budget or repeated-pair mismatch")

    started = perf_counter()
    w, p = result["weights_estimate"], result["powers_estimate"]
    scores = score_values(catalog.X, w, p)
    score_seconds = perf_counter() - started
    if not np.allclose(scores, result["point_scores"], rtol=0.0, atol=1e-12):
        raise RuntimeError("The public catalog point scores disagree with the native fit")
    started = perf_counter()
    point = np.flatnonzero((1.0 + eps) * scores >= scores.max() - 1e-12).tolist()
    point_seconds = perf_counter() - started
    started = perf_counter()
    top = score_order(scores, catalog.ids)[:min(10, catalog.n)].tolist()
    top_seconds = perf_counter() - started

    # Same post-fit guide, empirical mask, range, bounds and stopping budget as IQ.
    # Only the accepted comparison cuts are removed. Guide selection still reflects feedback.
    started = perf_counter()
    try:
        no_feedback = certified_joint_membership(
            catalog.X, bounds, eps, [], empirical_selected=result["empirical_selected"],
            point_scores=result["point_scores"], parsed_preferences=result["parsed_preferences"],
            attribute_names=catalog.names, time_limit_seconds=caps["new_certify_seconds"],
            max_lp_candidates=caps["new_certify_candidates"], anchor_count=caps["new_certify_anchors"])
    except TimeoutError as error:
        no_feedback = {"selected": result["certified_envelope_selected"], "membership_certified": True,
                       "time_exhausted": True, "fallback_reason": f"TimeoutError: {error}"}
    control_seconds = perf_counter() - started
    if not no_feedback["membership_certified"]:
        raise RuntimeError("No-feedback control returned an uncertified mask")
    started = perf_counter()
    certified_rows = np.flatnonzero(result["selected"]).tolist()
    certified_output_seconds = perf_counter() - started
    outputs = {"point_set": point, "top10": top, "empirical_set": np.flatnonzero(result["empirical_selected"]).tolist(),
               "certified_outer": certified_rows,
               "range_envelope": np.flatnonzero(result["certified_envelope_selected"]).tolist(),
               "return_all": list(range(catalog.n)), "no_feedback_outer": np.flatnonzero(no_feedback["selected"]).tolist()}
    interaction = result["interaction_seconds"] - waits
    stage = result["stage_times"]
    timing = {**stage, "model_setup_s": setup_seconds, "simulated_answer_s": waits,
              "interaction_s": interaction, "point_score_s": score_seconds, "point_set_s": point_seconds,
              "top10_s": top_seconds, "online_point_s": interaction + score_seconds + point_seconds,
              "online_top10_s": interaction + score_seconds + top_seconds,
              "empirical_s": result["empirical_classification_seconds"], "certification_s": result["certification_seconds"],
              "outer_decode_s": certified_output_seconds,
              "online_outer_s": interaction + result["classification_seconds"] + certified_output_seconds,
              "native_full_s": result["system_body_seconds"] - waits, "no_feedback_control_s": control_seconds}
    timing.update(native_this_session_s=native_session_seconds,
                  native_accumulated_active_s=result["system_body_seconds"],
                  native_checkpoint_io_s=result["checkpoint_io_seconds"])
    if resumed:
        # Native cumulative time includes prefix answer and journal I/O; past wait was not
        # individually journaled. Its warm/no-wait endpoints cannot be reconstructed.
        for key in ("interaction_s", "online_point_s", "online_top10_s", "online_outer_s", "native_full_s"):
            timing[key] = None
    fit_parameters = {"weights": w.tolist(), "powers": p.tolist(),
                      "prior_weights": result["initial_weights"].tolist(), "prior_powers": result["initial_powers"].tolist()}
    diagnostic_fields = ("graph", "fit", "stopping_reason", "policy_provenance", "parsed_preferences", "applied_preferences",
                         "wording_mode", "wording_fallback_count", "summary", "summary_backend", "summary_error",
                         "certificate", "certificate_assumptions", "certificate_fallback_reason", "certificate_uses_feedback")
    diagnostics = {key: result[key] for key in diagnostic_fields}
    diagnostics.update(variant=backend, training_epsilon=policy["training_config"]["epsilon"], policy_sha256=POLICY_SHA256,
                       training_updates=policy["trained_update_count"], model_provenance=model_identity,
                       model_usage=usage, policy_seed=seed, certificate_limits=caps, native_trace=result["trace"],
                       no_feedback_certificate={k: v for k, v in no_feedback.items() if k != "selected"},
                       control_scope="same fitted anchor guide and empirical mask; no pairwise cuts",
                       stage_timing_scope="Warm online clocks exclude simulator, model setup, summary and separate no-feedback replay.")
    diagnostics["recovery"] = {"origin": "resumed" if resumed else "fresh",
                               "restored_pair_responses": len(restored_answers),
                               "new_pair_responses": len(pairs),
                               "native_journal": progress_path is not None,
                               "checkpoint_statistics": result["checkpoint_statistics"],
                               "stage_times_and_model_counters": "current session only",
                               "matched_warm_endpoints_available": not resumed}
    return plain({"method": "IQ", "status": "completed", "outputs": outputs, "recommendation": top[0], "transcript": transcript,
                  "timing": timing, "fit_parameters": fit_parameters, "scores": scores,
                  "timing_scopes": {"online_point_s": "warm_to_point_set_wait_excluded",
                                    "online_top10_s": "warm_to_top10_wait_excluded",
                                    "online_outer_s": "warm_to_outer_set_wait_excluded"},
                  "diagnostics": diagnostics, "range_questions": 1, "range_responses": 1,
                  "charged_turns": len(transcript), "comparisons": len(all_answers),
                  "adaptive_comparisons": len(all_answers), "ties": sum(a[2] == "tie" for a in all_answers),
                  "abstentions": 0, "clarifications": 0, "opening_judgments": 0})
