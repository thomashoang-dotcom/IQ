"""Validated observed text for joint weight/power learning; no hidden labels."""
from __future__ import annotations
import re
import numpy as np
from .language import parse_initial_preferences


def parse_power_range(answer_text):
    """Read one explicitly answered global interval, never infer exact powers."""
    if not isinstance(answer_text,str):
        raise ValueError("The power-range answer must be text")
    number=r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    matches=re.findall(number,answer_text)
    if len(matches)!=2:
        raise ValueError("State exactly two positive endpoints for the global power interval")
    lower,upper=map(float,matches)
    if not np.isfinite([lower,upper]).all() or not 0<lower<upper:
        raise ValueError("The unknown-power interval requires finite 0 < lower < upper")
    return (lower,upper)


def parse_user_preferences(text,schema,backend="template",model_name=None):
    """Extract literal mass/curvature statements with optional LLM proposals.

    A generated proposal never becomes evidence without literal validation.
    Content-only provider failures can fall back to literal extraction, with a
    recorded diagnostic. Loading, hardware and context failures remain fatal.
    """
    schema=list(schema)
    kwargs={"backend":backend,"strict":backend!="template"}
    if model_name is not None:kwargs["model_name"]=model_name
    semantic_error=None
    try:
        parsed=parse_initial_preferences(text,schema,**kwargs)
    except Exception as exc:
        from .local_llm import LocalOutputValidationError
        if not isinstance(exc,LocalOutputValidationError):raise
        parsed=parse_initial_preferences(text,schema,backend="template")
        semantic_error=f"{type(exc).__name__}: {exc}"
    curvature=[]
    if schema:
        names="|".join(re.escape(name) for name in sorted(schema,key=len,reverse=True))
        pattern=re.compile(rf"(?<!\w)(?P<name>{names})\s+has\s+(?P<shape>diminishing|accelerating)\s+returns\s+across\s+its\s+normalized\s+scale(?!\w)",re.I)
        canonical={name.lower():name for name in schema}
        for segment in re.split(r"[;.!?\n]",str(text)):
            if re.search(r"\b(?:not|never|no|maybe|might|could|uncertain|unsure|if)\b",segment,re.I):continue
            for match in pattern.finditer(segment):
                entry={"attribute":canonical[match["name"].lower()],
                    "direction":"concave" if match["shape"].lower()=="diminishing" else "convex",
                    "quote":match.group(0),"source":"literal_user_text"}
                if entry not in curvature:curvature.append(entry)
    return {"input":str(text),"schema":schema,"constraints":parsed["constraints"],
        "curvature":curvature,"semantic_proposals":parsed.get("semantic_proposals",[]),
        "backend":parsed.get("backend"),"semantic_error":semantic_error,
        "interpretation":"normalized swing importance and ordinal curvature, not exact weights/powers"}


def apply_user_preferences(learner,parsed,attribute_names):
    indices={name:i for i,name in enumerate(attribute_names)}
    counts={"mass_orders":0,"mass_ratios":0,"curvature":0}
    for entry in parsed.get("constraints",[]):
        if entry["kind"]=="attribute_mass_order":
            learner.add_mass_order(indices[entry["more"]],indices[entry["less"]]);counts["mass_orders"]+=1
        elif entry["kind"]=="attribute_mass_ratio_interval":
            learner.add_mass_ratio(indices[entry["numerator"]],indices[entry["reference"]],entry["lower"],entry["upper"])
            counts["mass_ratios"]+=1
        else:raise ValueError("Unsupported literal preference constraint")
    for entry in parsed.get("curvature",[]):
        learner.add_curvature_evidence(indices[entry["attribute"]],entry["direction"]);counts["curvature"]+=1
    return counts


class JointGraphContext:
    """Sparse observable graph; weights and powers are separate model facts."""
    def __init__(self,catalog,seed=42,initial_preferences=None):
        from .scale_context import ScaleGraphContext
        self.context=ScaleGraphContext(catalog,seed=seed)
        self.graph_metadata=self.context.graph_metadata
        self.indices={name:i for i,name in enumerate(catalog.names)}
        self.initial_preferences=initial_preferences or {"constraints":[],"curvature":[]}

    def packet(self,learner,history,pair,remaining):
        width=learner.power_range[1]-learner.power_range[0]
        uncertainty=np.std(learner.particle_weights,axis=0)+learner.weights*np.std(learner.particle_powers,axis=0)/width
        packet=self.context.packet(learner.weights,uncertainty,history,pair,remaining)
        names=packet["relevant_attributes"]
        packet["estimated_powers"]={name:float(learner.powers[self.indices[name]]) for name in names}
        packet["power_uncertainty"]={name:float(np.std(learner.particle_powers[:,self.indices[name]])) for name in names}
        packet["elicited_power_range"]=list(learner.power_range)
        packet["validated_initial_preferences"]={"constraints":self.initial_preferences.get("constraints",[])[:6],
            "curvature":self.initial_preferences.get("curvature",[])[:4]}
        packet["parameter_scope"]="estimated weights and continuous powers; not confirmed user facts"
        return packet
