"""Conservative preference parsing and optional local LLM question wording.

The fully offline backend is a declared controlled-language baseline. The
optional Hugging Face backend performs actual generation. It cannot alter the
pair being asked, the numerical evidence, or the mathematical constraint.
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-8B"


def _parse_controlled(text: str, names: list[str]) -> dict[str, Any]:
    """Parse literal normalized-swing orders and coarse numerical ratio bins.

    Supported example: ``quality is more important than speed``. The stated
    mathematical interpretation is normalized worst-to-best swing importance.
    Supported numerical syntax is ``comfort has between 0.25 and 0.5 times
    the importance of quality``. This is an interval on sums of an attribute's
    power-atom coefficients, never an exact weight or an inferred exponent.
    Qualifiers, negations and inferred preferences do not become hard cuts.
    """
    canonical = {str(name).casefold(): str(name) for name in names}
    if len(canonical) != len(names):
        raise ValueError("Attribute names must be unique ignoring case")
    alternatives = "|".join(re.escape(n) for n in sorted(canonical, key=len, reverse=True))
    if not alternatives:
        return {"constraints": [], "unresolved": [text], "parser": "controlled_swing_intervals_v2", "input": str(text)}
    pattern = re.compile(
        rf"(?<!\w)(?P<more>{alternatives})\s+(?:is\s+more\s+important\s+than|"
        rf"matters\s+more\s+than|has\s+higher\s+importance\s+than)\s+"
        rf"(?P<less>{alternatives})(?!\w)", re.IGNORECASE,
    )
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    ratio_pattern = re.compile(
        rf"(?<!\w)(?P<numerator>{alternatives})\s+has\s+between\s+"
        rf"(?P<lower>{number})\s+and\s+(?P<upper>{number})\s+times\s+"
        rf"the\s+importance\s+of\s+(?P<reference>{alternatives})(?!\w)",
        re.IGNORECASE,
    )
    constraints: list[dict[str, Any]] = []
    unresolved = []
    # Sentence punctuation must not split the decimal interval endpoints.
    boundaries = list(re.finditer(r"[;\n]+|[.!?](?=\s|$)", str(text)))
    segments = []
    previous = 0
    for boundary in boundaries + [None]:
        end = boundary.start() if boundary is not None else len(str(text))
        raw = str(text)[previous:end]
        if raw.strip():
            offset = previous + len(raw) - len(raw.lstrip())
            segments.append((raw.strip(), offset))
        previous = boundary.end() if boundary is not None else end
    for segment, offset in segments:
        if re.search(r"\b(?:not|never|maybe|perhaps|might|uncertain|unsure|sometimes|if|when|unless|depending|except|provided|usually|probably|possibly)\b|don't|doesn't", segment, re.I):
            unresolved.append(segment)
            continue
        matches = list(pattern.finditer(segment))
        ratios = list(ratio_pattern.finditer(segment))
        if not matches and not ratios:
            unresolved.append(segment)
            continue
        for match in matches:
            more = canonical[match.group("more").casefold()]
            less = canonical[match.group("less").casefold()]
            if more != less:
                constraints.append({
                    "kind": "attribute_mass_order", "more": more, "less": less,
                    "source": match.group(0),
                    "span": [offset + match.start(), offset + match.end()],
                    "interpretation": "importance of normalized worst-to-best swing",
                })
        for match in ratios:
            numerator = canonical[match.group("numerator").casefold()]
            reference = canonical[match.group("reference").casefold()]
            lower, upper = float(match.group("lower")), float(match.group("upper"))
            if (numerator == reference or not np.isfinite([lower, upper]).all()
                    or not 0.0 <= lower <= upper <= 1.0):
                unresolved.append(segment)
                continue
            constraints.append({
                "kind": "attribute_mass_ratio_interval", "numerator": numerator,
                "reference": reference, "lower": lower, "upper": upper,
                "source": match.group(0),
                "span": [offset + match.start(), offset + match.end()],
                "interpretation": "ratio of normalized worst-to-best swing importance",
            })
    return {"constraints": constraints, "unresolved": unresolved,
            "parser": "controlled_swing_intervals_v2", "input": str(text),
            "limitation": "Only literal unqualified normalized-swing orders and ratio intervals are parsed; no general NLU claim."}


def apply_initial_preferences(learner: Any, parsed: dict[str, Any],
                              names: list[str]) -> int:
    """Apply validated literal initial constraints as one transactional batch.

    For a ratio ``lower <= mass[numerator]/mass[reference] <= upper``, the
    two cuts are ``mass[numerator] - upper*mass[reference] <= 0`` and its
    lower-bound counterpart. No hidden simulator value is accessed here.
    The caller fits after applying all constraints, as in inference.
    """
    if learner.d != len(names):
        raise ValueError("Attribute schema does not match the preference learner")
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("Attribute names must be unique")
    rows = []
    def mass(name: str) -> np.ndarray:
        if name not in index:
            raise ValueError("Initial preference references an unknown attribute")
        vector = np.zeros((learner.d, learner.L))
        vector[index[name]] = 1.0
        return vector.ravel()
    for constraint in parsed.get("constraints", []):
        kind = constraint.get("kind")
        if kind == "attribute_mass_order":
            rows.append(mass(constraint["less"]) - mass(constraint["more"]))
        elif kind == "attribute_mass_ratio_interval":
            lower, upper = float(constraint["lower"]), float(constraint["upper"])
            if not np.isfinite([lower, upper]).all() or not 0 <= lower <= upper <= 1:
                raise ValueError("Invalid initial swing-ratio interval")
            numerator, reference = mass(constraint["numerator"]), mass(constraint["reference"])
            rows.extend([numerator - upper * reference, -numerator + lower * reference])
        else:
            raise ValueError("Unsupported initial preference constraint")
    if rows:
        learner._add_rows(rows, [0.0] * len(rows))
    return len(rows)


def parse_initial_preferences(text: str, names: list[str], backend: str = "template",
                              model_name: str = DEFAULT_LOCAL_MODEL,
                              strict: bool = False) -> dict[str, Any]:
    """Parse confirmed literal evidence and optionally propose semantic orders.

    A generated proposal is confirmed only when the controlled evidence parser
    independently supports that same order in its verbatim quote. All other
    valid generated proposals are logged as unconfirmed, not mathematical cuts.
    Neither parser receives hidden synthetic weights or oracle comparisons.
    """
    result = _parse_controlled(text, names)
    result.update({"requested_backend": backend, "backend": "controlled_parser",
                   "semantic_proposals": [], "semantic_error": None})
    if backend == "template":
        return result
    if backend not in {"hf", "huggingface", "local_llm", "gemini"}:
        raise ValueError("backend must be template, gemini, or hf/local_llm/huggingface")
    try:
        prompt = (
            "Extract explicitly stated relative attribute importance from the user's text. "
            "Return only JSON with an 'orders' list. Each entry must have 'more', 'less', "
            "and 'quote'. Use exact names from the supplied schema. The quote must be a "
            "verbatim substring of the user's text supporting that order. Do not invent "
            "coefficients, ratios, facts, or preferences. Vague, conditional, negated or "
            "uncertain statements belong in an 'unresolved' list, not orders. "
            "Schema: " + json.dumps(list(names)) + "\nUser text: " + str(text)
        )
        if backend == 'gemini':
            from .gemini import generate_json
            schema={'type':'object','properties':{'orders':{'type':'array','items':{'type':'object','properties':{'more':{'type':'string'},'less':{'type':'string'},'quote':{'type':'string'}},'required':['more','less','quote']}},'unresolved':{'type':'array','items':{'type':'string'}}},'required':['orders']}
            parsed=generate_json(prompt,schema,model_name=model_name)
        else:
            from .local_llm import generate_json
            schema={'type':'object','properties':{'orders':{'type':'array','items':{'type':'object','properties':{'more':{'type':'string'},'less':{'type':'string'},'quote':{'type':'string'}},'required':['more','less','quote']}},'unresolved':{'type':'array','items':{'type':'string'}}},'required':['orders']}
            parsed=generate_json(prompt,schema,model_name=model_name,max_new_tokens=512)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("orders", []), list):
            raise ValueError("Semantic parser schema requires an orders list")
        confirmed_pairs = {(c["more"], c["less"]) for c in result["constraints"]
                           if c["kind"] == "attribute_mass_order"}
        for proposal in parsed.get("orders", []):
            if not isinstance(proposal, dict):
                continue
            more, less, quote = proposal.get("more"), proposal.get("less"), proposal.get("quote")
            if more not in names or less not in names or more == less or not isinstance(quote, str):
                continue
            if not quote or quote not in text:
                continue
            evidence = _parse_controlled(quote, names)["constraints"]
            # A cropped quote cannot erase a qualification in the full input.
            supported = (more,less) in confirmed_pairs and any(c["kind"] == "attribute_mass_order" and c["more"] == more and c["less"] == less for c in evidence)
            entry = {"kind": "attribute_mass_order", "more": more, "less": less,
                     "source": quote, "confirmed": supported,
                     "status": "literal_evidence_confirmed" if supported else "unconfirmed_semantic_proposal"}
            result["semantic_proposals"].append(entry)
            if supported and (more, less) not in confirmed_pairs:
                result["constraints"].append({"kind": "attribute_mass_order", "more": more,
                                               "less": less, "source": quote,
                                               "interpretation": "importance of normalized worst-to-best swing"})
                confirmed_pairs.add((more, less))
        result["backend"] = ("gemini" if backend=='gemini' else "huggingface")+"_semantic_proposals_with_literal_validation"
        result["model_name"] = model_name
        result["limitation"] = (
            "Semantic proposals without independent literal evidence are unconfirmed and never added as hard constraints."
        )
    except Exception as exc:
        if strict or backend=='gemini':
            raise
        result["backend"] = "controlled_parser_fallback"
        result["semantic_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _valid_wording(text: str, i: int, j: int, allowed_attributes=()) -> tuple[bool, str]:
    if len(text) > 750 or len(text.split()) > 85:
        return False, "generation_too_long"
    if text.count("?") != 1 or not all(re.search(rf"\bT{x}\b", text) for x in (i, j)):
        return False, "one_question_and_exact_pair_ids_required"
    without_ids = re.sub(rf"\bT(?:{i}|{j})\b", "", text)
    # Attribute identities such as attribute_00341 legitimately contain digits;
    # only exact retrieved names may be mentioned, never invented facts/values.
    for name in allowed_attributes:
        if isinstance(name,str) and name:
            without_ids=re.sub(rf"(?<!\w){re.escape(name)}(?!\w)","",without_ids)
    if re.search(r"\d", without_ids):
        return False, "unsupported_numerical_content"
    if re.search(r"\b(?:weights?|coefficients?|powers?|exponents?|recommend|ignore|assume|must|should)\b|important than", text, re.I):
        return False, "unsupported_preference_or_instruction"
    if re.search(r"\bT\d+\b", without_ids):
        return False, "unexpected_item_id"
    return True, "validated"


def rerank_candidates(candidate_packets: list[dict[str, Any]], backend: str = "template",
                      model_name: str = DEFAULT_LOCAL_MODEL,
                      strict: bool = False) -> dict[str, Any]:
    """Choose one prevalidated question pair without access to synthetic truth.

    Candidate construction remains the learner's responsibility. The LLM may
    select an index but cannot introduce another pair or numerical constraint.
    The deterministic branch explicitly combines specialist scores. HF failure
    preserves the policy's first-ranked candidate and records the fallback.
    """
    if not candidate_packets:
        raise ValueError("At least one candidate packet is required")
    scores = []
    summaries = []
    for index, packet in enumerate(candidate_packets):
        pair = packet.get("pair")
        if not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("Every candidate must contain one distinct prevalidated pair")
        evidence = packet.get("evidence", [])
        values = []
        for item in evidence[:2]:
            values.append({f["attribute"]: float(f["value"]) for f in item.get("facts", [])
                           if f.get("value") is not None and f.get("agrees_with_catalog")})
        numerical = uncertainty = 0.0
        if len(values) == 2:
            for name in values[0].keys() & values[1].keys():
                difference = abs(values[0][name] - values[1][name])
                numerical += difference * float(packet.get("estimated_attribute_masses", {}).get(name, 0.0))
                uncertainty += difference * float(packet.get("attribute_uncertainty", {}).get(name, 0.0))
        similarity = float(packet.get("retrieval", {}).get("text_similarity", 0.0))
        semantic = max(0.0, 1.0 - similarity)
        routes = {e["expert"]: float(e["weight"]) for e in packet.get("expert_routes", [])}
        score = (routes.get("numerical_tradeoff", 1 / 3) * numerical
                 + routes.get("coefficient_uncertainty", 1 / 3) * uncertainty
                 + routes.get("textual_evidence", 1 / 3) * semantic)
        asked = [h.get("pair") for h in packet.get("history", []) if isinstance(h, dict)]
        repeated = any(old and sorted(old) == sorted(pair) for old in asked)
        if repeated:
            score = -1e9
        scores.append(float(score))
        summaries.append({"index": index, "pair": pair,
                          "uncertainty": packet.get("attribute_uncertainty", {}),
                          "estimated_masses": packet.get("estimated_attribute_masses", {}),
                          "evidence": evidence,
                          "expert_routes": packet.get("expert_routes", []),
                          "remaining_questions": packet.get("remaining_questions"),
                          "initial_preferences": packet.get("initial_preferences"),
                          "history": packet.get("history", []),
                          "repeated": repeated})
    default = int(np.argmax(scores))
    if backend == "template":
        return {"index": default, "backend": "deterministic_expert_mixture",
                "expert_scores": scores, "error": None}
    if backend not in {"hf", "huggingface", "local_llm"}:
        raise ValueError("backend must be template or hf/local_llm/huggingface")
    try:
        from .local_llm import generate_json
        prompt = (
            "Select exactly one candidate question index to improve estimation of the user's "
            "utility coefficients. Favor uncertain tradeoffs relevant to the catalog, supported "
            "by evidence, and avoid repeated questions. These are prevalidated candidate pairs; "
            "you cannot create a new pair, infer a user answer, or set coefficients. "
            "Return only JSON {\"index\": integer}. Candidates: " + json.dumps(summaries)
        )
        parsed = generate_json(prompt,{'type':'object','properties':{'index':{'type':'integer','minimum':0,'maximum':len(candidate_packets)-1}},'required':['index']},model_name=model_name,max_new_tokens=128)
        idx = parsed.get("index")
        if type(idx) is not int or not 0 <= idx < len(candidate_packets):
            raise ValueError("Generated index is outside the validated candidate list")
        return {"index": idx, "backend": "huggingface_context_reranker",
                "expert_scores": scores, "model_name": model_name, "error": None}
    except Exception as exc:
        if strict:
            raise
        return {"index": 0, "backend": "policy_order_fallback",
                "expert_scores": scores, "error": f"{type(exc).__name__}: {exc}"}


def build_question(packet: dict[str, Any], i: int, j: int, dataset: Any,
                   backend: str = "template", model_name: str = DEFAULT_LOCAL_MODEL,
                   strict: bool = False, allow_wording_fallback: bool = False) -> dict[str, Any]:
    """Ask about one fixed pair with unchanged deterministic full evidence.

    A local model can reword the question sentence only. All item values are
    appended after generation by code and cannot be changed by the model.
    Explicit wording recovery substitutes only the neutral sentence after bad
    generated content. Strict model/hardware/context failures still propagate.
    """
    i, j = int(i), int(j)
    if i == j:
        raise ValueError("Question pair must contain different item indices")
    X = np.asarray(dataset.X, dtype=float)
    if not (0 <= i < len(X) and 0 <= j < len(X)):
        raise IndexError("Question index outside catalog")
    names = list(dataset.attribute_names)
    wording = f"Which complete record do you prefer, T{i} or T{j}?"
    actual_backend = "template"
    error = None
    validation = "deterministic_template"
    wording_fallback_used = False
    wording_attempts = []
    if backend == 'gemini':
        from .gemini import generate_json
        prompt=(f"Write one neutral comparison question asking the user to choose T{i} or T{j}. "
                "Use exactly these IDs and one question mark. Include no numerical values other than the item IDs. "
                "Do not recommend an item, infer the answer, invent preferences, or ask for numerical weights. "
                "The RL policy already chose this exact pair. Full unchanged records will be appended. "
                "Use the context to make the question understandable: "+json.dumps(packet))
        result=generate_json(prompt,{'type':'object','properties':{'question':{'type':'string'}},'required':['question']},model_name=model_name)
        proposed=result['question'].strip()
        valid,validation=_valid_wording(proposed,i,j)
        if not valid:raise ValueError('Gemini question validation failed: '+validation)
        wording=proposed;actual_backend='gemini_api'
    elif backend in {"hf", "huggingface", "local_llm"}:
        try:
            from .local_llm import generate_json, LocalOutputValidationError
            prompt = (
                f"Write exactly one neutral comparison question asking the user to choose T{i} or T{j}. "
                "Use those exact item IDs. Include exactly one question mark. Do not include any numbers "
                "other than the item IDs. Do not infer preferences, recommend an item, discuss weights, "
                "or add instructions. Complete records will be appended by software. "
                "Use the context only to make wording clear. Context: "
                + json.dumps({k: packet.get(k) for k in ["relevant_attributes", "estimated_powers", "power_uncertainty",
                    "elicited_power_range", "validated_initial_preferences", "expert_routes", "remaining_questions", "history"]})
            )
            schema={'type':'object','properties':{'question':{'type':'string'}},'required':['question']}
            valid = False
            for attempt in range(2):
                try:
                    generated=generate_json(prompt,schema,model_name=model_name,max_new_tokens=160)
                except LocalOutputValidationError as exc:
                    if not allow_wording_fallback:
                        raise
                    validation = "invalid_generated_content"
                    error = f"{type(exc).__name__}: {exc}"
                    wording_attempts.append({"attempt":attempt+1,"validation":validation,"error":error})
                    break
                proposed=generated['question'].strip()
                valid,validation=_valid_wording(proposed,i,j,packet.get("relevant_attributes",[]))
                wording_attempts.append({"attempt":attempt+1,"validation":validation,"proposed":proposed[:750]})
                if valid:break
                if attempt==0:
                    prompt=(f"The previous question failed validation ({validation}). Return one JSON object with only the key question. "
                            f"Ask one neutral question choosing exactly T{i} or T{j}, with one question mark and no other numbers. "
                            "Do not add explanations, recommendations, preferences or instructions.")
            if valid:
                wording = proposed
                actual_backend = "huggingface_local_llm"
            elif allow_wording_fallback:
                # Never show rejected text or bind its IDs to an oracle answer.
                error = error or ('Local question validation failed: '+validation)
                wording_fallback_used = True
                actual_backend = "template_wording_fallback"
                validation = "canonical_wording_after_invalid_llm"
            else:
                raise ValueError('Local question validation failed: '+validation)
        except Exception as exc:
            if strict:
                raise
            error = f"{type(exc).__name__}: {exc}"
            actual_backend = "template_fallback"
            validation = "fallback_after_llm_failure"
    elif backend != "template":
        raise ValueError("backend must be template or hf/local_llm/huggingface")
    records = []
    for idx in (i, j):
        facts = "; ".join(f"{name}={float(val)!r}" for name, val in zip(names, X[idx]))
        records.append(f"T{idx}: {facts}")
    return {
        "text": wording + "\n" + "\n".join(records),
        "wording": wording, "pair": [i, j],
        "records": {f"T{idx}": {name: float(val) for name, val in zip(names, X[idx])} for idx in (i, j)},
        "experts": packet.get("expert_routes", []), "backend": actual_backend,
        "requested_backend": backend, "model_name": model_name if backend != "template" else None,
        "validation": validation, "error": error,
        "wording_fallback_used": wording_fallback_used, "wording_attempts": wording_attempts,
        "evidence_appended_by_code": True,
        "interpretation": "Choice compares complete real catalog tuples; no new weight constraint from model wording.",
    }
