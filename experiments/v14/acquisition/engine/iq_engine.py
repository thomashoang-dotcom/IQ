"""Observable-only IQ trajectories, nested prefix snapshots and acquisition ablations.

The same frozen 15-response policy acts in every arm. A 5-response checkpoint
takes the learner state immediately after one range and four choices. No extra
fits, new users, or restarts are introduced at these checkpoints. The reduced
models optimize the original objective with equality constraints on its powers.
"""
from __future__ import annotations

from collections import Counter
from time import perf_counter as clock
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from utility_compare import local_llm
from utility_compare.joint_learner import JointUtilityLearner
from utility_compare.joint_policy import (
    JointQuestionPolicy, joint_question_features, propose_joint_pairs,
)
from utility_compare.joint_language import (
    JointGraphContext, apply_user_preferences, parse_power_range, parse_user_preferences,
)
from utility_compare.language import build_question
from utility_compare.joint_data import score_values
from utility_compare.joint_evaluation import empirical_joint_membership, certified_range_envelope
from utility_compare.joint_certified_membership import certified_joint_membership

NEUTRAL_OPENING = "I am comparing rentals and have not stated any definite priorities yet."
# Exact, audited benchmark messages only. Empty, unfamiliar, qualified and
# volunteered messages cannot take this shortcut.
NEUTRAL_TEXTS = frozenset((
    NEUTRAL_OPENING,
    "I am comparing properties and have not stated any definite priorities yet.",
    "I want to compare the available places to rent. I have no fixed priority order, "
    "and I would like to decide by comparing options.",
    "I am comparing complete records and have no fixed priority order. "
    "I would like to decide by comparing options.",
))
COUNTERS = ("generation_calls", "input_tokens", "output_tokens", "generation_milliseconds",
            "json_repairs", "json_validation_failures")
VARIANTS = ("IQ-Full", "IQ-Shared", "IQ-Linear")


class _Learner(JointUtilityLearner):
    """Use the native optimizer for the full model and exact reduced gradients otherwise."""

    def __init__(self, d, observed_range, seed, variant):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown IQ variant {variant}")
        self.variant = variant
        self.free = {"IQ-Full": d, "IQ-Shared": 1, "IQ-Linear": 0}[variant]
        super().__init__(d, observed_range, seed=seed, ensemble_size=8,
                         fit_steps=80, ensemble_steps=12, ensemble_workers=1)
        if variant == "IQ-Full":
            return
        # Preserve the native bootstrap stream and all mass logits. The
        # randomized shared-power prior retains the original global shift.
        # Remove the within-attribute residuals for constrained fits.
        if variant == "IQ-Linear" and not observed_range[0] <= 1 <= observed_range[1]:
            raise ValueError("Unit powers are outside the elicited range")
        for p in (self._prior, self._params, self._ensemble_priors, self._ensemble_params):
            part = p[..., self.d:]
            part[...] = 0 if variant == "IQ-Linear" else part.mean(axis=-1, keepdims=True)
        self._publish()

    def _decode(self, params):
        w, p, dp = super()._decode(params)
        if self.variant == "IQ-Linear":
            # Preserve the elicited range for graph normalization and provenance.
            return w, np.ones_like(p), np.zeros_like(dp)
        return w, p, dp

    def _expand(self, vector):
        x = np.empty(2*self.d)
        x[:self.d] = vector[:self.d]
        x[self.d:] = vector[-1] if self.free else 0.
        return x

    def _reduced_loss(self, vector, prior, bootstrap):
        loss, g = self._objective(self._expand(vector), prior, bootstrap)
        # Each component receives the same logit r. Chain rule gives sum_j dL/dr_j.
        if self.free:
            g[self.d] = np.sum(g[self.d:])
        return loss, g[:self.d+self.free]

    def _minimize(self, start, prior, observation_weights, steps):
        if self.variant == "IQ-Full":
            vector, info = super()._minimize(start, prior, observation_weights, steps)
        else:
            reduced = start[:self.d+self.free].copy()
            args = (prior, observation_weights)
            initial = self._reduced_loss(reduced, *args)[0]
            result = minimize(self._reduced_loss, reduced, args=args, jac=True, method="L-BFGS-B",
                              bounds=[(None, None)]*self.d+[(-20., 20.)]*self.free,
                              options={"maxiter": steps, "ftol": 1e-11, "gtol": 1e-8,
                                       "maxls": 30, "maxcor": 8})
            final, gradient = self._reduced_loss(result.x, *args)
            if (not np.isfinite(result.x).all() or not np.isfinite(result.fun)
                    or not np.isfinite(final) or not np.isfinite(gradient).all()
                    or final > initial + 1e-7):
                raise RuntimeError(f"Invalid constrained fit for {self.variant}")
            vector = self._expand(result.x)
            info = dict(converged=bool(result.success), iterations=int(result.nit),
                        message=str(result.message), initial_objective=float(initial),
                        objective=float(final), gradient_norm=float(np.linalg.norm(gradient)),
                        optimizer_status=int(result.status), iteration_limit=steps,
                        termination_reason="converged" if result.success else
                        ("iteration_or_evaluation_limit" if result.status == 1 else "optimizer_stopped_without_convergence"),
                        finite=True, nonincreasing_objective=True, objective_improvement=float(initial-final))
        self._optimization_log.append(info)
        return vector, info

    def fit(self):
        self._optimization_log = []
        value = super().fit()
        if len(self._optimization_log) != 9:
            raise RuntimeError("Expected one point optimizer and eight ensemble optimizers")
        self.last_fit.update(variant=self.variant, power_dimension=self.free,
                             ensemble=[{k: row[k] for k in ("converged", "iterations", "optimizer_status",
                                      "termination_reason", "objective", "gradient_norm")}
                                       for row in self._optimization_log[1:]])
        if self.variant != "IQ-Full":
            shared = self.variant == "IQ-Shared"
            self.last_fit.update(method=self.variant+" restricted pairwise likelihood",
                                 known_power_ablation=not shared,
                                 power_parameterization="shared_range_sigmoid" if shared else "fixed_unit",
                                 power_prior="global shift only" if shared else "fixed to one")
            self.last_fit["learning_diagnostics"]["free_continuous_power_coordinates"] = self.free
            if shared:
                if np.any(self.powers != self.powers[0]) or np.any(np.ptp(self.particle_powers, axis=1) != 0):
                    raise RuntimeError("Shared-power constraint violated")
            elif not (np.all(self.powers == 1) and np.all(self.particle_powers == 1)):
                raise RuntimeError("Unit-power constraint violated")
        return value


def _usage(start, stop):
    return {name: int(stop.get(name, 0))-int(start.get(name, 0)) for name in COUNTERS}


def _bound(catalog, epsilon, state, empirical, history, parsed, envelope, controls):
    started = clock()
    try:
        proof = certified_joint_membership(
            catalog.X, state.power_range, epsilon, history,
            empirical_selected=empirical["selected"], point_scores=empirical["point_scores"],
            parsed_preferences=parsed, attribute_names=catalog.names,
            time_limit_seconds=15., max_lp_candidates=64, anchor_count=4,
        )
    except TimeoutError as err:
        proof = dict(selected=envelope["selected"].copy(), membership_certified=True,
                     exact_membership=False, uses_feedback=False, time_exhausted=True,
                     certificate_fallback_reason=f"TimeoutError: {err}")
    elapsed = clock()-started
    selected = proof.pop("selected")
    if (not proof.get("membership_certified") or np.asarray(selected).dtype.kind != "b"
            or selected.shape != (catalog.n,)):
        raise RuntimeError("Expected a conditional outer set on the full catalog")
    # Preserve row decisions separately and compress long per-row status lists.
    if "statuses" in proof:
        proof["status_counts"] = dict(Counter(proof.pop("statuses")))
    proof.update(seconds=elapsed, guide="same fitted scores and empirical mask at this prefix",
                 cuts="removed" if controls else "observed",
                 timing_limit=15., lp_candidate_limit=64, anchor_limit=4,
                 arithmetic="native floating-point guards, conditional on model, features and answers")
    return selected, elapsed, proof


def _snapshot(catalog, state, total, history, parsed, epsilon, check, stage, interaction, answer_wait):
    start = clock()
    scores = score_values(catalog.X, state.weights, state.powers)
    score_time = clock()-start
    # This optional output independently scores the point plus eight members,
    # as in v4. Its incremental cost is outside the point-snapshot timer.
    empirical = empirical_joint_membership(catalog.X, state, epsilon, include_envelope=False)
    if not np.allclose(scores, empirical["point_scores"], atol=1e-12, rtol=0):
        raise RuntimeError("Scoring disagreement between native and matched outputs")
    snap = dict(scores=scores, weights=state.weights, powers=state.powers,
                charged_turns=total, comparisons=total-1, range_questions=1,
                empirical_selected=empirical["selected"], empirical_seconds=empirical["seconds"],
                fit=state.last_fit, stage_times=stage, interaction_seconds=interaction,
                online_seconds=interaction+score_time, point_scoring_seconds=score_time,
                answer_seconds_excluded=answer_wait,
                certified_selected=None, certification_seconds=None, certificate=None,
                envelope_selected=None, envelope_seconds=None, no_feedback_selected=None,
                no_feedback_seconds=None, no_feedback_certificate=None)
    if check:
        env = certified_range_envelope(catalog.X, state.power_range, epsilon)
        snap.update(envelope_selected=env["selected"], envelope_seconds=env["seconds"])
        selected, elapsed, details = _bound(
            catalog, epsilon, state, empirical, history, parsed, env, False)
        snap.update(certified_selected=selected, certification_seconds=elapsed, certificate=details)
        # Eliminate comparison and opening inequalities only. The shared fitted
        # guide and candidate mask still depend on observed answers.
        control, extra, metadata = _bound(
            catalog, epsilon, state, empirical, [], None, env, True)
        snap.update(no_feedback_selected=control, no_feedback_seconds=extra,
                    no_feedback_certificate=metadata)
    return snap


def _summary(snapshot, variant, model_name):
    sel = snapshot["certified_selected"]
    if sel is not None:
        prompt = ("Summarize these measured outputs in at most two sentences. Do not infer a guarantee or "
                  "claim exact parameter recovery. Total questions: 15, including one global power-range question. "
                  f"Primary outer set: {int(np.sum(sel))} items. "
                  "Weights and individual continuous powers were numerically fitted. The primary continuous-range "
                  "answer uses observed comparisons and retains unresolved candidates. Coverage assumes the declared "
                  "utility model, truthful comparisons and elicited range; it does not establish exact parameter "
                  "recovery or superior selectivity.")
        fallback = f"IQ retained {int(np.sum(sel))} rows in the conditional outer set."
    else:
        n = int(np.sum(snapshot["empirical_selected"]))
        prompt = (f"Summarize the {variant} empirical result in one sentence. In 15 total responses, "
                  f"the fitted ensemble selected {n} items. Coverage is unknown. Make no guarantee.")
        fallback = f"The empirical ensemble returned {n} items. Coverage is unknown."
    if model_name is None:
        return fallback, "deterministic_numeric_summary", None
    try:
        result = local_llm.generate_text(prompt, model_name=model_name, max_new_tokens=120)
        return result, "frozen_local_model", None
    except local_llm.LocalOutputValidationError as error:
        return fallback, "deterministic_after_invalid_model_content", str(error)


def run_iq(catalog, answer, *, checkpoint, seed, variant="IQ-Full",
           opening_text=NEUTRAL_OPENING, opening_schema=None,
           range_answer="All of my attribute powers lie between 0.5 and 1.5.",
           trusted_features=True, epsilon=.05, backend="template", model_name=None,
           budgets=(5, 8, 10, 12, 15), certify=True):
    """Adaptive v4 trajectory. Inputs exclude reference features and user parameters.

    For C, keep the verified CPU backend context open across both arms and pass
    the same GGUF path as model_name. An exact neutral-message match skips
    *only* opening generation. Non-neutral messages retain the Qwen pathway.
    """
    if backend not in {"template", "qwen", "bypass"}:
        raise ValueError("backend must be template, qwen, or bypass")
    live = backend != "template"
    if live and not model_name:
        raise ValueError("Load the pinned CPU model before selecting qwen or bypass")
    if not isinstance(opening_text, str) or not opening_text.strip():
        raise ValueError("An explicit opening message is required")
    schema = list(catalog.names if opening_schema is None else opening_schema)
    if len(set(schema)) != len(schema) or not set(schema).issubset(catalog.names):
        raise ValueError("The opening schema must be drawn from observable attributes")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("IQ requires a nonnegative integer seed")
    seed = int(seed)
    budgets = tuple(budgets)
    if (15 not in budgets or len(set(budgets)) != len(budgets)
            or any(type(q) is not int or q < 2 or q > 15 for q in budgets)):
        raise ValueError("Use distinct integer total budgets in 2..15, including 15")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("A finite, nonnegative tolerance is required")
    check = bool(certify and trusted_features and variant == "IQ-Full")
    opening_bypassed = backend == "bypass" and opening_text in NEUTRAL_TEXTS
    opening_live = live and not opening_bypassed
    before = local_llm.stats() if live else {}
    stages = dict(preference_parsing_seconds=0., graph_seconds=0., fitting_seconds=0.,
                  acquisition_seconds=0., wording_seconds=0., summary_seconds=0.)
    started = clock()
    observed_range = parse_power_range(range_answer)
    policy = JointQuestionPolicy(checkpoint, seed=seed)
    rng = np.random.default_rng(seed+17001)
    learner = _Learner(catalog.d, observed_range, seed, variant)
    t0 = clock()
    parsed = parse_user_preferences(opening_text, schema,
                                    backend="huggingface" if opening_live else "template",
                                    model_name=model_name if opening_live else None)
    stages["preference_parsing_seconds"] = clock()-t0
    evidence = apply_user_preferences(learner, parsed, catalog.names)
    if opening_bypassed and any(evidence.values()):
        raise RuntimeError("A neutral opening supplied evidence. Rejecting the bypass.")
    opening_stats = local_llm.stats() if live else {}
    opening_usage = _usage(before, opening_stats)
    if (opening_live and opening_usage["generation_calls"] < 1) or (
            not opening_live and opening_usage["generation_calls"] != 0):
        raise RuntimeError("The expected Qwen opening dispatch did not occur")
    t0 = clock()
    learner.fit()
    stages["fitting_seconds"] += clock()-t0
    t0 = clock()
    context = JointGraphContext(catalog, seed=seed, initial_preferences=parsed)
    stages["graph_seconds"] += clock()-t0
    history, asked, snapshots = [], set(), {}
    wait = 0.
    extra = 0.
    # Same 15-turn horizon feature as run_joint_system. Reads of the learner
    # at the selected prefixes do not consume the acquisition or bootstrap RNG.
    for turn in range(14):
        t0 = clock()
        pairs, acquisition = propose_joint_pairs(catalog, learner, asked, rng, return_scores=True)
        if not pairs:
            raise RuntimeError("Catalog exhausted before the requested comparison cap")
        features = joint_question_features(catalog, learner, pairs, (14-turn)/15., point_scores=acquisition)
        index, _, probabilities = policy.choose(features)
        i, j = map(int, pairs[index])
        key = tuple(sorted((i, j)))
        if key in asked or i == j:
            raise RuntimeError("Repeated or invalid comparison")
        packet = context.packet(learner, history, (i, j), 14-turn)
        stages["acquisition_seconds"] += clock()-t0
        t0 = clock()
        question = build_question(packet, i, j, catalog, backend="template", model_name=None,
                                  strict=False, allow_wording_fallback=True)
        stages["wording_seconds"] += clock()-t0
        row = dict(round=turn+1, question_number=turn+2, pair=[i, j], rl_pair=[i, j],
                   wording=question["wording"], backend=question["backend"],
                   wording_fallback_used=question.get("wording_fallback_used", False),
                   wording_attempts=question.get("wording_attempts", []), wording_error=question.get("error"),
                   rl_probability=float(probabilities[index]), context=packet,
                   acquisition_scope=acquisition.get("scope", "bounded_catalog_pool"))
        t0 = clock()
        reply = answer(i, j)
        wait += clock()-t0
        choice = reply.get("choice") if isinstance(reply, dict) else reply
        if isinstance(choice, (bool, np.bool_)) or choice not in (-1, 0, 1):
            raise ValueError("One comparison requires 1 for A, -1 for B or 0 for a tie")
        choice = int(choice)
        t0 = clock()
        learner.observe(catalog.X[i], catalog.X[j], choice)
        stages["fitting_seconds"] += clock()-t0
        row.update(choice=choice, fit=learner.last_fit)
        history.append(row)
        asked.add(key)
        total = turn+2
        if total in budgets:
            cut = clock()
            # Copy each fitted array at the checkpoint. All output computation
            # sees only this prefix and cannot mutate the adaptive state.
            state = SimpleNamespace(
                weights=learner.weights.copy(), powers=learner.powers.copy(),
                particle_weights=learner.particle_weights.copy(), particle_powers=learner.particle_powers.copy(),
                power_range=observed_range, last_fit=learner.last_fit)
            snapshots[total] = _snapshot(catalog, state, total, history, parsed, epsilon, check,
                                         stages.copy(), cut-started-wait-extra, wait)
            extra += clock()-cut

    endpoint = snapshots[15]
    t0 = clock()
    summary, summary_backend, summary_error = _summary(endpoint, variant, model_name if live else None)
    stages["summary_seconds"] = clock()-t0
    after = local_llm.stats() if live else {}
    summary_usage = _usage(opening_stats, after)
    if live and summary_usage["generation_calls"] < 1:
        raise RuntimeError("No measured summary generation in the Qwen arm")
    counters = _usage(before, after)
    policy_info = dict(model_family=policy.metadata.get("model_family"),
                       training_config=policy.metadata.get("training_config"), target_d=catalog.d,
                       dimension_transfer=True, dimension_transfer_validation_status="not_established_by_training")
    # Endpoint totals include optional classification and summary exactly once.
    # The extra no-feedback control, range diagnostic, earlier output checks,
    # answer waits, cold model setup, writes and evaluation are excluded.
    native = (endpoint["online_seconds"] + endpoint["empirical_seconds"]
              + (endpoint["certification_seconds"] or 0.) + stages["summary_seconds"])
    diagnostics = dict(
        variant=variant, backend=backend, opening_bypassed=opening_bypassed,
        opening_model_usage=opening_usage, summary_model_usage=summary_usage,
        opening_generation_calls=opening_usage["generation_calls"],
        summary_generation_calls=summary_usage["generation_calls"],
        model_usage=counters, model_provenance={k:v for k,v in after.items() if k not in COUNTERS},
        model_status=("template_control" if not live else
                      ("generated_with_content_fallback" if parsed.get("semantic_error") or summary_error else "generated")),
        summary=summary, summary_backend=summary_backend, summary_error=summary_error,
        applied_preferences=evidence, parsed_preferences=parsed, stage_times=stages,
        policy=policy_info, graph=context.graph_metadata, fit=learner.last_fit, wording_mode="grounded",
        wording_fallback_count=sum(bool(h["wording_fallback_used"]) for h in history),
        stopping_reason="question_cap", policy_horizon=15, range_questions=1,
        range_question=dict(question="Which positive lower and upper bounds describe your expected attribute powers?",
                            answer=range_answer, cost=1), power_range=list(observed_range),
        online_seconds=endpoint["online_seconds"], interaction_seconds=endpoint["interaction_seconds"],
        point_scoring_seconds=endpoint["point_scoring_seconds"],
        empirical_classification_seconds=endpoint["empirical_seconds"], certification_seconds=endpoint["certification_seconds"],
        native_seconds=native, answer_seconds_excluded=wait, total_output_checks_seconds=extra,
        certificate_status=("conditional_outer" if check else
                            ("outside_scope_imputed_features" if not trusted_features else "not_requested_for_arm")),
        timing_scope="Warm point through scoring. Prefix diagnostics, simulation, I/O, controls and cold setup excluded.",
    )
    return dict(snapshots=snapshots, history=history, diagnostics=diagnostics)
