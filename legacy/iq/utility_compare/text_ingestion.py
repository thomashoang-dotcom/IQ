"""Source-grounded extraction for a deliberately bounded realistic-text track.

Supported facts are explicit numeric measurements (including integer number
words) and declared category labels, near a declared attribute alias. This is
not unrestricted prose comprehension. Units, directions, category scores and
normalization bounds are supplied by the schema, never guessed from an item.
Unknown, negated, approximate, missing and conflicting facts stay unresolved.
Item facts produced here are not user-preference constraints.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

PARSER_REVISION="grounded-explicit-facts-v1"
EXAMPLE_SCHEMA=[
    {"name":"price","aliases":["price","cost","priced at"],"kind":"numeric","unit":"USD",
     "units":{"USD":1.,"dollars":1.,"$":1.},"direction":"cost","lower":500.,"upper":1500.},
    {"name":"battery","aliases":["battery life","battery","runtime"],"kind":"numeric","unit":"hour",
     "units":{"hours":1.,"hour":1.,"h":1.,"minutes":1/60},"direction":"benefit","lower":4.,"upper":16.},
    {"name":"weight","aliases":["weight","weighs","weighing","mass"],"kind":"numeric","unit":"kg",
     "units":{"kg":1.,"kilograms":1.,"kilogram":1.,"g":.001,"grams":.001},"direction":"cost","lower":1.,"upper":3.},
    {"name":"chassis","aliases":["chassis","case material","body"],"kind":"category","unit":"declared_category_score",
     "categories":{"plastic":0.,"magnesium":.8,"aluminum":1.},"direction":"benefit","lower":0.,"upper":1.}
]

_SMALL=dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),range(20)))
_TENS=dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(),range(20,100,10)))
_WORDS=sorted([*_SMALL,*_TENS,"hundred","thousand","and"],key=len,reverse=True)
_WORD_NUMBER=r"(?:"+"|".join(_WORDS)+r")(?:[\s-]+(?:"+"|".join(_WORDS)+r"))*"
_NUMBER=re.compile(r"(?<![\w.])(?:[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|"+_WORD_NUMBER+r")(?!\w)",re.I)
_MISSING=re.compile(r"\b(?:not\s+(?:been\s+)?(?:stated|specified|provided|available|listed)|unknown|unspecified|unlisted|missing|tbd|n/?a)\b",re.I)
_NEGATED=re.compile(r"\b(?:not|never|no|isn't|isn’t|doesn't|doesn’t)\b",re.I)
_APPROXIMATE=re.compile(r"\b(?:about|approximately|around|roughly|up\s+to|at\s+least|at\s+most|less\s+than|more\s+than|between|either|maybe|perhaps|or)\b",re.I)


def _canonical_schema(schema):
    if not isinstance(schema,(list,tuple)) or not schema:
        raise ValueError("schema must be a nonempty list of explicit attribute specifications")
    result=[];names=set()
    for original in schema:
        if not isinstance(original,dict):raise ValueError("Each text attribute requires a dictionary schema")
        spec=dict(original)
        name=spec.get("name");aliases=spec.get("aliases")
        if not isinstance(name,str) or not name or name in names:
            raise ValueError("Text attribute names must be unique nonempty strings")
        names.add(name)
        if not isinstance(aliases,(list,tuple)) or not aliases or any(not isinstance(alias,str) or not alias.strip() for alias in aliases):
            raise ValueError("Every attribute requires declared nonempty text aliases")
        if spec.get("direction") not in ("benefit","cost"):
            raise ValueError("Every attribute requires a declared benefit or cost direction")
        if isinstance(spec.get("lower"),bool) or isinstance(spec.get("upper"),bool):
            raise ValueError("Normalization bounds cannot be Boolean")
        try:lower,upper=float(spec["lower"]),float(spec["upper"])
        except (KeyError,TypeError,ValueError):raise ValueError("Declare finite normalization lower and upper bounds") from None
        if not math.isfinite(lower) or not math.isfinite(upper) or lower>=upper:
            raise ValueError("Normalization bounds must be finite and increasing")
        spec.update(lower=lower,upper=upper,aliases=list(aliases))
        if not isinstance(spec.get("unit"),str) or not spec["unit"]:
            raise ValueError("Declare the canonical unit, including an explicit unit for category scores")
        kind=spec.get("kind","numeric");spec["kind"]=kind
        mapping_name="units" if kind=="numeric" else "categories"
        if kind not in ("numeric","category"):raise ValueError("Supported text kinds are numeric and category")
        mapping=spec.get(mapping_name)
        if not isinstance(mapping,dict) or not mapping:raise ValueError("Declare "+mapping_name+" explicitly")
        converted={}
        for key,value in mapping.items():
            if not isinstance(key,str) or not key or isinstance(value,bool):raise ValueError("Invalid declared "+mapping_name)
            try:value=float(value)
            except (TypeError,ValueError):raise ValueError("Invalid declared "+mapping_name) from None
            if not math.isfinite(value) or (kind=="numeric" and value<=0) or (kind=="category" and not lower<=value<=upper):
                raise ValueError("Invalid declared "+mapping_name)
            if key.casefold() in converted:raise ValueError("Unit/category aliases must be unique ignoring case")
            converted[key.casefold()]=value
        spec[mapping_name]=converted
        result.append(spec)
    return result


def schema_digest(schema):
    canonical=_canonical_schema(schema)
    return hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _number(text):
    value=text.lower().replace(",","")
    try:return float(value)
    except ValueError:pass
    total=current=0;seen=False;previous=None
    for token in re.split(r"[\s-]+",value):
        if token=="and":
            if previous not in ("hundred","thousand"):return None
            continue
        if token in _SMALL:
            if previous in _SMALL or (previous in _TENS and _SMALL[token]>=10):return None
            current+=_SMALL[token];seen=True
        elif token in _TENS:
            if previous in _SMALL or previous in _TENS:return None
            current+=_TENS[token];seen=True
        elif token=="hundred":
            if not seen or previous not in _SMALL or current>=10:return None
            current*=100
        elif token=="thousand":
            if not seen or total:return None
            total+=current*1000;current=0
        else:return None
        previous=token
    return float(total+current) if seen else None


def _clauses(text):
    # Decimal points remain inside measurements. Each quote is an unchanged
    # source span, including its original spelling and punctuation.
    for match in re.finditer(r".+?(?:[;!?\n]|\.(?!\d)|$)",text,re.S):
        raw=match.group(0);leading=len(raw)-len(raw.lstrip());quote=raw.strip()
        if quote:yield match.start()+leading,match.start()+leading+len(quote),quote


def _alias_pattern(spec):
    return re.compile(r"(?<!\w)(?:"+"|".join(re.escape(alias) for alias in sorted(spec["aliases"],key=len,reverse=True))+r")(?!\w)",re.I)


def _unit_for(quote,match,spec):
    before,after=quote[:match.start()],quote[match.end():]
    for unit,factor in sorted(spec["units"].items(),key=lambda item:len(item[0]),reverse=True):
        escaped=re.escape(unit)
        suffix=re.match(r"^[\s-]*("+escaped+r")(?!\w)",after,re.I)
        prefix=re.search(r"(?<!\w)("+escaped+r")\s*$",before,re.I)
        if suffix:return suffix.group(1),factor
        if prefix:return prefix.group(1),factor
    return None,None


def _linked(quote,value_match,spec):
    """Require a supported local factual relation, rather than co-occurrence."""
    allowed=set("is are was were has lasts of at for comes to duration runtime life listed rated as measured advertised the a an in with uses made from not no never".split())
    allowed.update(word for unit in spec.get("units",{}) for word in re.findall(r"[a-z]+",unit))
    for alias in _alias_pattern(spec).finditer(quote):
        if alias.end()<=value_match.start():between=quote[alias.end():value_match.start()]
        elif value_match.end()<=alias.start():between=quote[value_match.end():alias.start()]
        else:continue
        if len(between)>48 or re.search(r"\d",between):continue
        words=re.findall(r"[A-Za-z]+",between.lower())
        if all(word in allowed for word in words):return True
    return False


def _mention(quote,span,spec):
    base={"source_quote":quote,"source_span":list(span),"source":"literal_item_text"}
    if _MISSING.search(quote):return [{**base,"status":"missing"}]
    if _APPROXIMATE.search(quote) or re.search(r"\d\s*[-–]\s*\d",quote):
        return [{**base,"status":"ambiguous"}]
    negative=bool(_NEGATED.search(quote))
    candidates=[]
    if spec["kind"]=="category":
        for category,value in spec["categories"].items():
            found=re.search(r"(?<!\w)"+re.escape(category)+r"(?!\w)",quote,re.I)
            if found and _linked(quote,found,spec):
                candidates.append({**base,"status":"negated" if negative else "resolved","raw_value":found.group(0),
                    "negated_value" if negative else "canonical_value":value,"raw_unit":None})
        return candidates or [{**base,"status":"negated" if negative else "unknown_category"}]
    for match in _NUMBER.finditer(quote):
        value=_number(match.group(0))
        if value is None or not _linked(quote,match,spec):continue
        unit,factor=_unit_for(quote,match,spec)
        if factor is None:continue
        candidates.append({**base,"status":"negated" if negative else "resolved","raw_value":match.group(0),"raw_unit":unit,
                           "negated_value" if negative else "canonical_value":value*factor})
    if not candidates:return [{**base,"status":"negated" if negative else "unsupported_or_missing_measurement"}]
    return candidates


def extract_record(item_id,text,schema,*,proposals=None):
    """Extract explicit facts and preserve unsupported/conflicting evidence.

    Optional model proposals are accepted only when an exact source quote
    independently parses to the same fact. They cannot override conflicts,
    supply missing measurements or create preference constraints.
    """
    if not isinstance(item_id,str) or not item_id or not isinstance(text,str):
        raise ValueError("item_id must be nonempty text and source text must be a string")
    specs=_canonical_schema(schema);facts=[]
    for spec in specs:
        pattern=_alias_pattern(spec);evidence=[]
        for begin,end,quote in _clauses(text):
            if pattern.search(quote):evidence.extend(_mention(quote,(begin,end),spec))
        resolved=[entry for entry in evidence if entry["status"]=="resolved"]
        distinct=[]
        for entry in resolved:
            if not any(math.isclose(entry["canonical_value"],value,rel_tol=1e-12,abs_tol=1e-12) for value in distinct):
                distinct.append(entry["canonical_value"])
        if len(distinct)>1:status="conflict"
        elif len(distinct)==1:
            # An unqualified positive value does not erase another ambiguous
            # or explicitly unavailable statement about the same attribute.
            unresolved=[entry for entry in evidence if entry["status"] not in ("resolved","negated")]
            contradiction=any(entry.get("negated_value") is not None and math.isclose(entry["negated_value"],distinct[0],rel_tol=1e-12,abs_tol=1e-12)
                              for entry in evidence if entry["status"]=="negated")
            status="conflict" if contradiction else "ambiguous" if unresolved else "resolved"
        elif evidence:
            states={entry["status"] for entry in evidence}
            status=next((key for key in ("ambiguous","missing","negated","unknown_category","unsupported_or_missing_measurement") if key in states),"unresolved")
        else:status="missing"
        selected=resolved[0] if status=="resolved" else {}
        value=selected.get("canonical_value")
        if value is not None and not spec["lower"]<=value<=spec["upper"]:
            status="out_of_bounds";selected={};value=None
        normalized=None
        if value is not None:
            normalized=(value-spec["lower"])/(spec["upper"]-spec["lower"])
            if spec["direction"]=="cost":normalized=1.-normalized
        facts.append({"attribute":spec["name"],"status":status,"raw_value":selected.get("raw_value"),
            "raw_unit":selected.get("raw_unit"),"canonical_value":value,"unit":spec["unit"],"direction":spec["direction"],
            "normalized_value":normalized,"source_quote":selected.get("source_quote"),"source_span":selected.get("source_span"),
            "confidence":1. if status=="resolved" else None,
            "confidence_semantics":"deterministic supported-rule match, not calibrated probability",
            "evidence":evidence,"factual_only":True})
    result={"item_id":item_id,"source_text":text,"facts":facts,"complete":all(fact["status"]=="resolved" for fact in facts),
        "unresolved_attributes":[fact["attribute"] for fact in facts if fact["status"]!="resolved"],
        "parser_revision":PARSER_REVISION,"schema_sha256":schema_digest(schema),"preference_constraints":[],
        "capability_scope":"explicit aliases and supported measurements/categories; not unrestricted prose comprehension"}
    result["model_proposal_validation"]=validate_model_proposals(result,proposals or [],schema)
    return result


def validate_model_proposals(extraction,proposals,schema):
    if not isinstance(proposals,(list,tuple)):raise ValueError("Model proposals must be a list")
    facts={fact["attribute"]:fact for fact in extraction["facts"]};validated=[]
    for proposal in proposals:
        reason=None
        if not isinstance(proposal,dict):
            validated.append({"accepted":False,"reason":"proposal_not_an_object"});continue
        name=proposal.get("attribute");quote=proposal.get("source_quote")
        if name not in facts:reason="unknown_attribute"
        elif not isinstance(quote,str) or not quote or quote not in extraction["source_text"]:reason="quote_not_in_source"
        elif facts[name]["status"]!="resolved":reason="record_fact_is_unresolved_or_conflicting"
        else:
            quote_result=extract_record(extraction["item_id"],quote,schema)
            literal=next(fact for fact in quote_result["facts"] if fact["attribute"]==name)
            proposed=proposal.get("canonical_value")
            if literal["status"]!="resolved":reason="quote_does_not_independently_support_fact"
            elif isinstance(proposed,bool) or not isinstance(proposed,(int,float)) or not math.isfinite(proposed):reason="invalid_proposed_value"
            elif not math.isclose(proposed,literal["canonical_value"],rel_tol=1e-12,abs_tol=1e-12):reason="proposed_value_disagrees_with_quote"
            elif proposal.get("unit",literal["unit"])!=literal["unit"]:reason="proposed_unit_disagrees_with_schema"
            elif proposal.get("direction",literal["direction"])!=literal["direction"]:reason="proposed_direction_disagrees_with_schema"
        validated.append({"attribute":name,"source_quote":quote,"accepted":reason is None,
                          "reason":"literal_quote_revalidated" if reason is None else reason})
    return validated


def normalize_records(extractions,schema):
    """Build one common benefit matrix only from complete validated records.

    Missing facts never become zero. Clarification, exclusion or a separately
    declared missing-data model must occur before either comparison method.
    """
    specs=_canonical_schema(schema);digest=schema_digest(schema);rows=[];ids=[]
    for extraction in extractions:
        if extraction.get("schema_sha256")!=digest or extraction.get("parser_revision")!=PARSER_REVISION:
            raise ValueError("Extraction schema/parser identity does not match the requested normalization")
        if not extraction.get("complete"):
            raise ValueError("Unresolved text facts for "+str(extraction.get("item_id"))+": "+", ".join(extraction.get("unresolved_attributes",[]))+"; no imputation was applied")
        facts={fact["attribute"]:fact for fact in extraction["facts"]}
        if extraction["item_id"] in ids:raise ValueError("Item IDs must be unique")
        fresh=extract_record(extraction["item_id"],extraction["source_text"],schema)
        supported_facts={fact["attribute"]:fact for fact in fresh["facts"]}
        row=[]
        for spec in specs:
            fact=facts.get(spec["name"],{})
            value=fact.get("normalized_value")
            if fact.get("status")!="resolved" or isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError("Only finite, resolved normalized facts can enter the utility matrix")
            # Reparse the original source: callers cannot promote a changed
            # normalized number or a model guess by editing a result field.
            supported=supported_facts[spec["name"]]
            if supported["status"]!="resolved" or not math.isclose(value,supported["normalized_value"],rel_tol=0.,abs_tol=1e-12):
                raise ValueError("Normalized fact no longer agrees with its original source evidence")
            if any(fact.get(key)!=supported.get(key) for key in ("source_quote","source_span","unit","direction","canonical_value")):
                raise ValueError("Fact provenance or canonical value no longer agrees with its original source evidence")
            row.append(value)
        rows.append(row);ids.append(extraction["item_id"])
    if not rows:raise ValueError("At least one complete text record is required")
    return {"item_ids":ids,"attribute_names":[spec["name"] for spec in specs],"matrix":np.asarray(rows,dtype=float),
            "normalization":specs,"schema_sha256":digest,"parser_revision":PARSER_REVISION,
            "category_assumption":"Declared scalar category scores are modeling assumptions, not inferred user utilities",
            "missing_value_policy":"reject unresolved records; no silent imputation"}
