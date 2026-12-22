"""Rental-catalog interface for the original IQ v4 learner and certified solver."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import tempfile
import time
from typing import Callable, Sequence

import numpy as np


BOUNDED_ADAPTIVE_PROPOSAL_CAP = 32
BOUNDED_ADAPTIVE_PROBE_CAP = 256
RANK_INFORMATION_TOP_K = 10


@dataclass(frozen=True)
class IQConfig:
    particles: int = 8
    fit_steps: int = 80
    ensemble_steps: int = 12
    ensemble_workers: int = 1
    certify_seconds: float = 15.0
    certify_candidates: int = 64
    certify_anchors: int = 4
    selector: str = "reinforce"
    graph: bool = True
    backend: str = "template"
    model_name: str | None = None
    wording_mode: str = "grounded"
    compute_certificate: bool = True
    evidence_scaling: str = "mean"


def patch_joint_experiment(source: str) -> str:
    """Patch one authored upstream entry point while leaving its scientific core intact.

    The bundle builder runs this against the checked IQ v4 source. Exact anchors
    make release drift a visible build error, rather than a different IQ method.
    Unit tests and the original entry point can still run with native defaults.
    """
    def replace(anchor: str, replacement: str) -> None:
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError("Cannot identify the IQ v4 extension boundary: " + anchor[:100])
        source = source.replace(anchor, replacement, 1)

    replace(
        'new_certify_candidates=64,new_certify_anchors=4,wording_mode="grounded",feedback_mode="truthful"):',
        'new_certify_candidates=64,new_certify_anchors=4,wording_mode="grounded",feedback_mode="truthful",\n'
        '                     shared_pair_pool=None,selector="reinforce",graph_factory=None,\n'
        '                     capture_parameters=False,compute_certificate=True,comparison_adapter=False,\n'
        '                     evidence_scaling="mean"):',
    )
    replace(
        '    """Observable-only online algorithm. All unknown powers remain learnable."""',
        '    """Observable-only online algorithm. All unknown powers remain learnable."""\n'
        '    if evidence_scaling not in ("mean","sum"):\n'
        '        raise ValueError("Unknown IQ evidence scaling")\n'
        '    if evidence_scaling=="sum" and progress_path is not None:\n'
        '        raise ValueError("Cumulative IQ evidence uses completed-case checkpoints")',
    )
    replace(
        '        parsed=parse_user_preferences(initial_text,initial_schema,backend=backend,model_name=model_name)',
        '        parsing_backend="template" if (comparison_adapter or shared_pair_pool is not None) and not initial_text else backend\n'
        '        parsed=parse_user_preferences(initial_text,initial_schema,backend=parsing_backend,model_name=model_name)',
    )
    replace(
        '    context=JointGraphContext(catalog,seed=seed,initial_preferences=parsed)',
        '    context=(graph_factory or JointGraphContext)(catalog,seed=seed,initial_preferences=parsed)\n'
        '    base_regularization=learner.regularization\n'
        '    base_semantic_strength=learner.semantic_strength',
    )
    replace(
        '    checkpoint_io_session=0.',
        '    checkpoint_io_session=0.\n'
        '    answer_seconds_session=0.',
    )
    replace(
        '                    interaction_seconds=elapsed_before+time.perf_counter()-started,pending=pending_value,',
        '                    interaction_seconds=elapsed_before+time.perf_counter()-started-answer_seconds_session,pending=pending_value,',
    )
    replace(
        '            pairs,acquisition=propose_joint_pairs(catalog,learner,asked,rng,return_scores=True)\n'
        '            if not pairs:break\n'
        '            features=joint_question_features(catalog,learner,pairs,(questions-1-turn)/15.,point_scores=acquisition)\n'
        '            index,_,probability=policy.choose(features)',
        '            if shared_pair_pool is None:\n'
        '                pairs,acquisition=propose_joint_pairs(catalog,learner,asked,rng,\n'
        f'                    pool_size={BOUNDED_ADAPTIVE_PROPOSAL_CAP},return_scores=True,acquisition_items={BOUNDED_ADAPTIVE_PROBE_CAP})\n'
        '                scope=acquisition.get("scope","bounded_catalog_pool")\n'
        '            else:\n'
        '                pairs=[pair for pair in shared_pair_pool if tuple(sorted(pair)) not in asked]\n'
        '                acquisition=None\n'
        '                scope="shared_truth_blind_pair_pool"\n'
        '            if not pairs:break\n'
        '            rank_information_score=None\n'
        '            if selector=="rank_information":\n'
        '                from rental_rank_policy import rank_information_choice\n'
        '                rank_scenarios=learner.predict_particles(catalog.X)\n'
        '                rank_point=learner.predict(catalog.X)\n'
        '                index,rank_information_score=rank_information_choice(\n'
        f'                    catalog.X,pairs,rank_scenarios,rank_point,top_k={RANK_INFORMATION_TOP_K})\n'
        '                selected_probability=None\n'
        '            elif selector=="random":\n'
        '                index=int(policy.rng.integers(len(pairs)))\n'
        '                selected_probability=1./len(pairs)\n'
        '            else:\n'
        '                features=joint_question_features(catalog,learner,pairs,(questions-1-turn)/15.,point_scores=acquisition)\n'
        '                if selector=="uncertainty":\n'
        '                    index=int(np.argmax(features[:,1]))\n'
        '                    selected_probability=None\n'
        '                else:\n'
        '                    index,_,probability=policy.choose(features)\n'
        '                    selected_probability=float(probability[index])',
    )
    replace(
        '                "rl_pair":[i,j],"rl_probability":float(probability[index]),"context":packet,\n'
        '                "acquisition_scope":acquisition.get("scope","bounded_catalog_pool")}',
        '                "rl_pair":[i,j] if selector=="reinforce" else None,\n'
        '                "rl_probability":selected_probability if selector=="reinforce" else None,\n'
        '                "selector":selector,"selection_probability":selected_probability,\n'
        '                "context":packet,"acquisition_scope":scope}\n'
        '            if comparison_adapter:\n'
        '                proposal=np.ascontiguousarray(pairs,dtype="<i8")\n'
        '                record.update(proposal_count=len(pairs),proposal_sha256=hashlib.sha256(proposal.tobytes()).hexdigest(),\n'
        f'                    proposal_cap={BOUNDED_ADAPTIVE_PROPOSAL_CAP} if shared_pair_pool is None else len(shared_pair_pool),\n'
        '                    proposal_probe_count=None if acquisition is None else len(acquisition["indices"]))\n'
        '            if rank_information_score is not None:\n'
        '                record.update(rank_information_score=float(rank_information_score),\n'
        f'                    rank_information_top_k=min({RANK_INFORMATION_TOP_K},catalog.n),\n'
        '                    rank_information_scenarios=len(rank_scenarios))',
    )
    replace(
        '        record=dict(pending["record"]);record.update(choice=choice,fit=learner.last_fit)\n'
        '        asked.add(tuple(sorted((i,j))));history.append(record)',
        '        record=dict(pending["record"]);record.update(choice=choice,fit=learner.last_fit)\n'
        '        if capture_parameters:\n'
        '            record["weights_after_answer"]=learner.weights.tolist()\n'
        '            record["powers_after_answer"]=learner.powers.tolist()\n'
        '        asked.add(tuple(sorted((i,j))));history.append(record)',
    )
    replace(
        '            reply=compare(i,j)\n'
        '            choice=reply.get("choice") if isinstance(reply,dict) else reply',
        '            answer_started=time.perf_counter()\n'
        '            try:\n'
        '                reply=compare(i,j)\n'
        '            finally:\n'
        '                if comparison_adapter or shared_pair_pool is not None:\n'
        '                    answer_seconds_session+=time.perf_counter()-answer_started\n'
        '            choice=reply.get("choice") if isinstance(reply,dict) else reply',
    )
    replace(
        '    interaction_seconds=elapsed_before+time.perf_counter()-started\n',
        '    interaction_seconds=elapsed_before+time.perf_counter()-started-answer_seconds_session\n',
    )
    replace(
        '            learner.observe(catalog.X[i],catalog.X[j],choice)',
        '            if evidence_scaling=="sum":\n'
        '                # The v4 likelihood is a mean. Divide fixed evidence\n'
        '                # and prior penalties to obtain the summed objective\n'
        '                # up to multiplication by a positive constant.\n'
        '                comparison_count=learner.observation_count+1\n'
        '                learner.regularization=base_regularization/comparison_count\n'
        '                learner.semantic_strength=base_semantic_strength/comparison_count\n'
        '            learner.observe(catalog.X[i],catalog.X[j],choice)',
    )
    replace(
        '    membership=empirical_joint_membership(catalog.X,learner,epsilon)\n'
        '    certification_started=time.perf_counter()\n'
        '    try:\n'
        '        certificate=certified_joint_membership(catalog.X,observed_range,epsilon,history if feedback_mode=="truthful" else [],\n'
        '            empirical_selected=membership["selected"],point_scores=membership["point_scores"],\n'
        '            parsed_preferences=parsed if feedback_mode=="truthful" else None,attribute_names=catalog.names,\n'
        '            time_limit_seconds=new_certify_seconds,max_lp_candidates=new_certify_candidates,anchor_count=new_certify_anchors)\n'
        '    except TimeoutError as exc:\n'
        '        # Time exhaustion cannot justify excluding an unresolved candidate.\n'
        '        # The already computed broader range envelope remains a valid outer set.\n'
        '        certificate={"selected":membership["certified_envelope_selected"],"seconds":time.perf_counter()-certification_started,\n'
        '            "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"exact_membership":False,\n'
        '            "uses_feedback":False,"time_exhausted":True,"certificate_fallback_reason":f"TimeoutError: {exc}",\n'
        '            "certificate_assumptions":"Normalized benefit data, simplex weights, and true powers within the elicited positive range; unresolved candidates retained"}\n'
        '    if not certificate.get("membership_certified",False):\n'
        '        raise ValueError("The primary classifier did not return a declared membership certificate")\n'
        '    selected=np.asarray(certificate["selected"])\n'
        '    if selected.dtype.kind!="b" or selected.shape!=(catalog.n,):raise ValueError("Certified primary membership must be a Boolean catalog mask")',
        '    point_scoring_seconds=0.\n'
        '    point_scores=None\n'
        '    if capture_parameters or not compute_certificate:\n'
        '        scoring_started=time.perf_counter()\n'
        '        point_scores=learner.predict(catalog.X)\n'
        '        point_scoring_seconds=time.perf_counter()-scoring_started\n'
        '    if compute_certificate:\n'
        '        membership=empirical_joint_membership(catalog.X,learner,epsilon)\n'
        '        certification_started=time.perf_counter()\n'
        '        try:\n'
        '            certificate=certified_joint_membership(catalog.X,observed_range,epsilon,history if feedback_mode=="truthful" else [],\n'
        '                empirical_selected=membership["selected"],point_scores=membership["point_scores"],\n'
        '                parsed_preferences=parsed if feedback_mode=="truthful" else None,attribute_names=catalog.names,\n'
        '                time_limit_seconds=new_certify_seconds,max_lp_candidates=new_certify_candidates,anchor_count=new_certify_anchors)\n'
        '        except TimeoutError as exc:\n'
        '            # Retain the certified range envelope when the proof budget runs out.\n'
        '            certificate={"selected":membership["certified_envelope_selected"],"seconds":time.perf_counter()-certification_started,\n'
        '                "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"exact_membership":False,\n'
        '                "uses_feedback":False,"time_exhausted":True,"certificate_fallback_reason":f"TimeoutError: {exc}",\n'
        '                "certificate_assumptions":"Normalized benefit data, simplex weights, and true powers within the elicited positive range; unresolved candidates retained"}\n'
        '        if not certificate.get("membership_certified",False):\n'
        '            raise ValueError("The primary classifier did not return a declared membership certificate")\n'
        '        selected=np.asarray(certificate["selected"])\n'
        '        if selected.dtype.kind!="b" or selected.shape!=(catalog.n,):\n'
        '            raise ValueError("Certified primary membership must be a Boolean catalog mask")\n'
        '        if point_scores is None:point_scores=membership["point_scores"]\n'
        '    else:\n'
        '        selected=None\n'
        '        if comparison_adapter:\n'
        '            membership=empirical_joint_membership(catalog.X,learner,epsilon,include_envelope=False)\n'
        '        else:\n'
        '            membership={"selected":None,"point_scores":point_scores,"membership_scope":None,"seconds":0.}\n'
        '        certificate={"seconds":0.,"membership_certified":False}',
    )
    replace(
        '    if backend!="template":\n'
        '        from .local_llm import generate_text,LocalOutputValidationError',
        '    if not compute_certificate:\n'
        '        summary="Fitted separate weights and continuous powers inside the user-elicited interval."\n'
        '    if backend!="template" and shared_pair_pool is None and compute_certificate and not comparison_adapter:\n'
        '        from .local_llm import generate_text,LocalOutputValidationError',
    )
    replace(
        '    return {"stage_times":stage_times,"stage_times_scope":',
        '    scenario_scores=None\n'
        '    scenario_scoring_seconds=0.\n'
        '    if comparison_adapter:\n'
        '        scenario_started=time.perf_counter()\n'
        '        scenario_scores=learner.predict_particles(catalog.X)\n'
        '        scenario_scoring_seconds=time.perf_counter()-scenario_started\n'
        '    return {"scenario_scores":scenario_scores,"scenario_scoring_seconds":scenario_scoring_seconds,\n'
        '        "base_regularization":base_regularization,\n'
        '        "stage_times":stage_times,"stage_times_scope":',
    )
    replace(
        '"selected":selected,"point_scores":membership["point_scores"],\n'
        '        "membership_scope":"continuous_range_feedback_outer","membership_certified":True,"exact_membership":False,',
        '"selected":selected,"point_scores":point_scores,\n'
        '        "membership_scope":"continuous_range_feedback_outer" if compute_certificate else None,\n'
        '        "membership_certified":compute_certificate,"exact_membership":False,',
    )
    replace(
        '        "returns_all":bool(np.all(selected)),',
        '        "returns_all":bool(np.all(selected)) if compute_certificate else None,',
    )
    replace(
        '        "certificate_excluded_count":int(len(selected)-np.sum(selected)),',
        '        "certificate_excluded_count":int(len(selected)-np.sum(selected)) if compute_certificate else None,',
    )
    replace(
        '        "interaction_seconds":interaction_seconds,\n'
        '        "empirical_classification_seconds":membership["seconds"],"certification_seconds":certificate["seconds"],',
        '        "interaction_seconds":interaction_seconds,"point_scoring_seconds":point_scoring_seconds,\n'
        '        "answer_seconds_current_session":answer_seconds_session,\n'
        '        "empirical_ensemble_scoring_seconds":membership.get("empirical_seconds",0.),\n'
        '        "empirical_classification_seconds":membership["seconds"],"certification_seconds":certificate["seconds"],',
    )
    return source


class _Catalog:
    """Thin source adapter for IQ's normalized evidence packet."""

    def __init__(self, X: np.ndarray, names: Sequence[str]):
        self.X = np.asarray(X, dtype=np.float64)
        self.names = tuple(names)
        self.attribute_names = self.names
        if self.X.ndim != 2 or self.X.shape[0] < 2 or self.X.shape[1] < 1:
            raise ValueError("At least two listings and one attribute are required")
        self.n, self.d = self.X.shape
        if len(self.names) != self.d or len(set(self.names)) != self.d:
            raise ValueError("Names must match the unique rental features")
        if any(not isinstance(name, str) or not name.strip() or any(mark in name for mark in "=;:\n") for name in self.names):
            raise ValueError("Feature names must be non-empty strings without evidence delimiters")
        if not np.isfinite(self.X).all() or np.any((self.X < 0.) | (self.X > 1.)):
            raise ValueError("IQ requires finite observable values normalized to [0, 1]")

    def read_paragraph(self, index: int) -> str:
        # IQ's graph parser expects one normalized name/value pair per selected
        # attribute. This is a faithful rendering of the observable matrix.
        # Raw prose and derivation remain in the rental feature adapter, not here.
        return "; ".join(f"{name}={float(value)!r}" for name, value in zip(self.names, self.X[index]))


def _flat_question_context(catalog: _Catalog, seed: int, initial_preferences=None):
    """Use the same evidence and routing code with flat feature retrieval."""
    from utility_compare.joint_language import JointGraphContext
    from utility_compare.scale_context import ScaleGraphContext

    class FlatScaleContext(ScaleGraphContext):
        def __init__(self, source):
            self.catalog = source
            self.n, self.d = source.n, source.d
            self.names = source.names
            self.max_context_attributes = 8
            self.communities = [[i] for i in range(self.d)]
            self.membership = {i: i for i in range(self.d)}
            self.graph_metadata = {
                "nodes": self.d, "edges": 0, "communities": self.d,
                "community_backend": "disabled_flat_feature_retrieval", "k_hop": 0,
                "relation_semantics": "all observable features available to relevance selection",
            }

        def _ego(self, centers, hops=None):
            return set(range(self.d))

    class FlatContext(JointGraphContext):
        def __init__(self):
            self.context = FlatScaleContext(catalog)
            self.indices = {name: i for i, name in enumerate(catalog.names)}
            self.initial_preferences = initial_preferences or {"constraints": [], "curvature": []}
            self.graph_metadata = self.context.graph_metadata

    return FlatContext()


def ensure_policy(
    cache_dir: str | Path,
    *,
    episodes: int = 48,
    training_seed: int = 2026,
    train_d: int = 12,
    horizon: int = 14,
    epsilon: float = .05,
) -> Path:
    """Reuse an exact v4 policy or train on v4's independent synthetic streams."""
    from utility_compare.joint_policy import ensure_joint_policy

    # The epsilon is part of the training objective. Its exact normalized value
    # makes concurrent result directories with distinct objectives independent.
    suffix = hashlib.sha256(float(epsilon).hex().encode()).hexdigest()[:12]
    name = f"iq_v4_policy_d{train_d}_e{episodes}_s{training_seed}_h{horizon}_{suffix}.json"
    return ensure_joint_policy(Path(cache_dir) / name, episodes, training_seed, train_d, horizon, epsilon=epsilon)


def prepare_model(model_name: str | Path) -> dict:
    """Load and warm the optional v4 local LLM before warm-online measurement."""
    from utility_compare.local_llm import _load_model, generate_text, provenance

    start = time.perf_counter()
    _load_model(model_name)
    generate_text("Reply with OK.", model_name=model_name, max_new_tokens=8)
    return {**provenance(), "load_and_warmup_seconds": time.perf_counter() - start}


def run_iq(
    X: np.ndarray,
    names: Sequence[str],
    pairs: np.ndarray | None,
    answer: Callable[[int, int], int],
    *,
    seed: int,
    questions: int = 15,
    power_bounds: tuple[float, float] = (.5, 1.5),
    epsilon: float = .05,
    config: IQConfig | None = None,
    checkpoint: str | Path | None = None,
    progress_path: str | Path | None = None,
    progress_identity: dict | None = None,
    feedback_mode: str = "truthful",
    acquisition: str = "shared_pool",
) -> dict:
    """Run IQ with a common legal pool or its original bounded adaptive proposer.

    Checkpoint keys count actual pair answers. The initial range question is
    separately charged. The native empirical ensemble union is returned on
    either track. Structured certification is a separate optional output.
    """
    from utility_compare.joint_data import score_values
    from utility_compare.joint_experiment import run_joint_system

    if config is None:
        config = IQConfig()
    if not isinstance(config, IQConfig):
        raise ValueError("Pass an IQConfig, or omit it to use the standard settings")
    if config.selector not in {"reinforce", "uncertainty", "random", "rank_information"}:
        raise ValueError("IQ selector must be reinforce, uncertainty, random, or rank_information")
    if config.evidence_scaling not in {"mean", "sum"}:
        raise ValueError("IQ evidence_scaling must be mean or sum")
    if config.evidence_scaling == "sum" and progress_path is not None:
        raise ValueError("Cumulative IQ evidence uses completed-case checkpoints")
    if config.backend not in {"template", "huggingface"}:
        raise ValueError("IQ backend must be template or huggingface")
    if config.backend == "huggingface" and not config.model_name:
        raise ValueError("Use a verified local IQ model path with the huggingface backend")
    if config.wording_mode == "model" and config.backend != "huggingface":
        raise ValueError("Model wording requires the huggingface backend")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("IQ seed must be a nonnegative integer")
    if isinstance(questions, (bool, np.bool_)) or not isinstance(questions, (int, np.integer)) or not 1 <= questions <= 15:
        raise ValueError("IQ allows 1–15 charged questions including the initial range")
    bounds = np.asarray(power_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
        raise ValueError("IQ requires finite, positive, increasing power bounds")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("IQ requires a nonnegative finite epsilon")
    catalog = _Catalog(X, names)
    if acquisition not in {"shared_pool", "bounded_adaptive"}:
        raise ValueError("IQ acquisition must be shared_pool or bounded_adaptive")
    pool = None
    if acquisition == "shared_pool":
        pairs = np.asarray(pairs)
        if (
            pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0) or np.any(pairs >= catalog.n) or np.any(pairs[:, 0] == pairs[:, 1])
        ):
            raise ValueError("The shared pair pool must contain distinct in-range listing indices")
        pool = tuple(map(tuple, pairs.astype(np.int64, copy=False).tolist()))
        if len({tuple(sorted(pair)) for pair in pool}) != len(pool):
            raise ValueError("The shared pair pool contains duplicated comparisons")
    elif pairs is not None:
        raise ValueError("Pass pairs=None to restore the native bounded adaptive proposer")
    if progress_path is not None and not progress_identity:
        raise ValueError("Pass an immutable, non-secret case identity for the IQ progress file")
    if checkpoint is None:
        checkpoint = ensure_policy(Path(tempfile.gettempdir()) / "iq_rental_policy", epsilon=epsilon)
    checkpoint = Path(checkpoint)
    if progress_path is not None:
        def digest(array):
            return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()
        progress_config = asdict(config)
        # The legacy per-question journal predates this configuration field.
        # Mean evidence still has the same state transition and resume identity.
        progress_config.pop("evidence_scaling")
        progress_identity = {
            "rental_case": progress_identity, "n": catalog.n, "d": catalog.d,
            "power_range": bounds.tolist(), "catalog_sha256": digest(catalog.X),
            "features": list(catalog.names), "pairs_sha256": digest(pairs) if pool is not None else None,
            "acquisition": acquisition,
            "policy_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "seed": int(seed), "questions": int(questions), "epsilon": float(epsilon),
            "feedback_mode": feedback_mode, "config": progress_config,
        }
    started = time.perf_counter()
    result = run_joint_system(
        catalog, f"{float(bounds[0])!r} to {float(bounds[1])!r}", "", list(names), answer,
        checkpoint=checkpoint, questions=int(questions), seed=int(seed), epsilon=float(epsilon),
        backend=config.backend, model_name=config.model_name, particles=config.particles,
        fit_steps=config.fit_steps, ensemble_steps=config.ensemble_steps,
        ensemble_workers=config.ensemble_workers, progress_path=progress_path,
        progress_identity=progress_identity, new_certify_seconds=config.certify_seconds,
        new_certify_candidates=config.certify_candidates, new_certify_anchors=config.certify_anchors,
        wording_mode=config.wording_mode, feedback_mode=feedback_mode,
        shared_pair_pool=pool, selector=config.selector,
        graph_factory=None if config.graph else _flat_question_context,
        capture_parameters=True, compute_certificate=config.compute_certificate, comparison_adapter=True,
        evidence_scaling=config.evidence_scaling,
    )
    measured_body_seconds = time.perf_counter() - started
    history = result["trace"]
    checkpoint_start = time.perf_counter()
    checkpoints = {0: score_values(catalog.X, result["initial_weights"], result["initial_powers"])}
    for turn, record in enumerate(history, start=1):
        checkpoints[turn] = score_values(catalog.X, record["weights_after_answer"], record["powers_after_answer"])
    scores = result["point_scores"]
    if history:
        checkpoints[len(history)] = scores
    checkpoint_seconds = time.perf_counter() - checkpoint_start
    # Measure the shared point-output path before the auxiliary native ensemble
    # and certifier, and give those stages to callers for their distinct rows.
    online_seconds = result["interaction_seconds"] + result["point_scoring_seconds"]
    certified_seconds = online_seconds + result["classification_seconds"]
    empirical_seconds = result["empirical_ensemble_scoring_seconds"]
    return {
        "scores": scores,
        "scenario_scores": result["scenario_scores"],
        "weights": result["weights_estimate"],
        "powers": result["powers_estimate"],
        "history": history,
        "checkpoints": checkpoints,
        "empirical_set": np.flatnonzero(result["empirical_selected"]),
        "certified_set": None if result["selected"] is None else np.flatnonzero(result["selected"]),
        "envelope_set": None if result["certified_envelope_selected"] is None else np.flatnonzero(result["certified_envelope_selected"]),
        "comparisons_consumed": result["adaptive_questions"],
        "questions_consumed": result["questions_total"],
        "diagnostics": {
            "online_seconds": online_seconds,
            "interaction_seconds": result["interaction_seconds"],
            "answer_seconds_excluded_current_session": result["answer_seconds_current_session"],
            "point_scoring_seconds": result["point_scoring_seconds"],
            "scenario_scoring_seconds": result["scenario_scoring_seconds"],
            "certification_seconds": result["certification_seconds"],
            "auxiliary_ensemble_seconds": result["empirical_classification_seconds"],
            "empirical_ensemble_scoring_seconds": empirical_seconds,
            "empirical_ensemble_online_seconds": result["interaction_seconds"] + empirical_seconds,
            "empirical_ensemble_scope": result["empirical_membership_scope"],
            "acquisition": acquisition,
            "proposal_cap": len(pool) if pool is not None else BOUNDED_ADAPTIVE_PROPOSAL_CAP,
            "probe_cap": None if pool is not None else BOUNDED_ADAPTIVE_PROBE_CAP,
            "native_certified_online_seconds": certified_seconds if config.compute_certificate else None,
            "measured_body_seconds": measured_body_seconds,
            "checkpoint_scores_seconds_excluded": checkpoint_seconds,
            "stage_times": result["stage_times"],
            "range_question": result["range_question"],
            "stopping_reason": result["stopping_reason"],
            "membership_certified": result["membership_certified"],
            "certificate": result["certificate"],
            "policy": result["policy_provenance"],
            "graph": result["graph"],
            "fit": result["fit"],
            "evidence_scaling": config.evidence_scaling,
            "base_regularization": result["base_regularization"],
            "ranking_acquisition": (
                {"top_k": min(RANK_INFORMATION_TOP_K, catalog.n),
                 "catalog_rows_scored": catalog.n,
                 "ensemble_size": config.particles,
                 "information_score_source": "current fitted continuous-power ensemble"}
                if config.selector == "rank_information" else None
            ),
            "wording_fallbacks": result["wording_fallback_count"],
            "feedback_mode": feedback_mode,
            "progress_resumed": result["resumed_interaction"],
            "configuration": asdict(config),
        },
    }
