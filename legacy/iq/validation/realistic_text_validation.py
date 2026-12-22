"""Independent, bounded realistic-description extraction and downstream check.

The descriptions below were authored separately from the controlled catalog
serializer. Reference annotations are explicit test data, never constructed
by the extraction code. This CPU suite does not validate unrestricted prose,
an LLM extraction model, or high-dimensional text generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

import numpy as np
from utility_compare.text_ingestion import EXAMPLE_SCHEMA,PARSER_REVISION,extract_record,normalize_records,schema_digest

SCHEMA=EXAMPLE_SCHEMA


def _annotation(price=900.,battery=12.,weight=1.2,chassis=1.,*,statuses=None):
    """Manual reference values; unrelated to parser output or its regexes."""
    values={"price":price,"battery":battery,"weight":weight,"chassis":chassis}
    states={} if statuses is None else statuses
    return {name:{"status":states.get(name,"resolved"),"canonical_value":value if states.get(name,"resolved")=="resolved" else None}
            for name,value in values.items()}


REFERENCE_CASES=[
    {"item_id":"A","text":"The price is $900. Battery lasts twelve hours. It weighs 1200 grams. The chassis is aluminum.",
     "reference":_annotation(),"gold_normalized":[.6,2/3,.9,1.]},
    {"item_id":"B","text":"One thousand two hundred dollars is the price. Ten hours of battery life are quoted. Weight: 1.5 kilograms. A magnesium chassis is used.",
     "reference":_annotation(1200.,10.,1.5,.8),"gold_normalized":[.3,.5,.75,.8]},
    {"item_id":"C","text":"Priced at seven hundred fifty dollars; battery life: 480 minutes; mass is 1800 g; the body is plastic.",
     "reference":_annotation(750.,8.,1.8,0.),"gold_normalized":[.75,1/3,.6,0.]},
    {"item_id":"D","text":"Cost is USD 1100. The runtime is fourteen hours. Weighing 1.1 kg, this model has an aluminum case material.",
     "reference":_annotation(1100.,14.,1.1,1.),"gold_normalized":[.4,5/6,.95,1.]},
    {"item_id":"E","text":"Price: six hundred dollars. Battery life is six hours. Weight is two thousand five hundred grams. Plastic chassis.",
     "reference":_annotation(600.,6.,2.5,0.),"gold_normalized":[.9,1/6,.25,0.]},
    {"item_id":"F","text":"The cost comes to $1,000. Nine-hour battery life is listed. The weight is 1400 grams. The case material is magnesium.",
     "reference":_annotation(1000.,9.,1.4,.8),"gold_normalized":[.5,5/12,.8,.8]},
    {"item_id":"G","text":"The price is one thousand three hundred dollars; battery runtime is sixteen hours; it weighs one kilogram; aluminum body.",
     "reference":_annotation(1300.,16.,1.,1.),"gold_normalized":[.2,1.,1.,1.]},
    {"item_id":"H","text":"A price of eight hundred dollars is advertised. Battery duration is eleven hours. Weight is 2200 g. The chassis uses magnesium.",
     "reference":_annotation(800.,11.,2.2,.8),"gold_normalized":[.7,7/12,.4,.8]},
    {"item_id":"missing_price","text":"The price has not been provided. Battery lasts twelve hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"price":"missing"})},
    {"item_id":"negated_battery","text":"Price is $900. Battery life is not twelve hours. Weight is 1.2 kg. The chassis is aluminum.",
     "reference":_annotation(statuses={"battery":"negated"})},
    {"item_id":"approximate_battery","text":"Price is $900. Battery lasts around twelve hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"battery":"ambiguous"})},
    {"item_id":"conflicting_price","text":"Price is $900. A second quoted cost is $1,100. Battery lasts twelve hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"price":"conflict"})},
    {"item_id":"unknown_weight_unit","text":"Price is $900. Battery lasts twelve hours. Weight is fourteen stones. Aluminum chassis.",
     "reference":_annotation(statuses={"weight":"unsupported_or_missing_measurement"})},
    {"item_id":"unknown_category","text":"Price is $900. Battery lasts twelve hours. Weight is 1.2 kg. The chassis uses carbon fiber.",
     "reference":_annotation(statuses={"chassis":"unknown_category"})},
    {"item_id":"conflicting_battery","text":"Price is $900. Battery lasts eight hours. Battery life is twelve hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"battery":"conflict"})},
    {"item_id":"out_of_range","text":"Price is $2000. Battery lasts twelve hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"price":"out_of_bounds"})},
    {"item_id":"range_battery","text":"Price is $900. Battery life is 8-12 hours. Weight is 1.2 kg. Aluminum chassis.",
     "reference":_annotation(statuses={"battery":"ambiguous"})},
    {"item_id":"category_negation","text":"Price is $900. Battery lasts twelve hours. Weight is 1.2 kg. The chassis is not plastic.",
     "reference":_annotation(statuses={"chassis":"negated"})}
]


def _downstream(gold_matrix,parsed_matrix):
    from utility_compare.joint_learner import JointUtilityLearner
    from utility_compare.joint_evaluation import empirical_joint_membership,evaluate_joint_result,joint_scores
    from utility_compare.joint_certified_membership import certified_joint_membership
    seed=81873
    truth={"weights":np.array([.4,.3,.2,.1]),"powers":np.array([.73,1.31,.91,1.17]),"power_range":[.5,1.5]}
    # Evaluator truth produces a fixed response transcript only. It is never
    # supplied to extraction, either learner, or either certifier.
    actual=joint_scores(gold_matrix,truth["weights"],truth["powers"])
    all_pairs=list(itertools.combinations(range(len(gold_matrix)),2))
    rng=np.random.default_rng(seed)
    indices=rng.choice(len(all_pairs),size=14,replace=False)
    history=[]
    for index in indices:
        a,b=all_pairs[int(index)]
        history.append({"pair":[a,b],"choice":1 if actual[a]>=actual[b] else -1})
    results={};learners={}
    for track,X in (("gold",gold_matrix),("extracted",parsed_matrix)):
        learner=JointUtilityLearner(4,(.5,1.5),seed=seed,ensemble_size=2,fit_steps=40,ensemble_steps=8)
        for answer in history:
            a,b=answer["pair"];learner.observe(X[a],X[b],answer["choice"])
        empirical=empirical_joint_membership(X,learner,.05)
        certified=certified_joint_membership(X,(.5,1.5),.05,history,empirical_selected=empirical["selected"],
            point_scores=learner.predict(X),max_lp_candidates=len(X),time_limit_seconds=10.,anchor_count=4)
        # Both membership masks are independently evaluated against the gold
        # catalog, so an extraction error cannot redefine the correct target.
        catalog=SimpleNamespace(X=gold_matrix,X_numeric=gold_matrix,n=len(X),d=4,seed=seed)
        result={"power_range":[.5,1.5],"weights_estimate":learner.weights,"powers_estimate":learner.powers}
        measures={}
        for scope,mask in (("primary",certified["selected"]),("empirical",empirical["selected"])):
            metric=evaluate_joint_result({**result,"selected":mask,"membership_scope":certified["membership_scope"] if scope=="primary" else empirical["membership_scope"],
                "membership_certified":scope=="primary"},catalog,truth,.05)
            measures[scope]={key:metric.get(key) for key in ("formal_alpha","bounded_spill","coverage_valid","false_negative","precision","recall","set_size","returned_fraction","heldout_utility_rmse","weight_l1","power_rmse")}
            measures[scope]["selected_indices"]=np.flatnonzero(mask).tolist()
        results[track]=measures;learners[track]=learner
    return {"scope":"CPU downstream extraction-equivalence check using actual continuous learner and certifier; no language model",
        "seed":seed,"question_protocol":"one declared range response plus fourteen fixed comparison answers",
        "questions_total":15,"range_questions":1,"adaptive_questions":14,
        "selector":"fixed seeded transcript for identical downstream comparison; not an RL quality validation",
        "reference_values":"explicit evaluator-only synthetic utility, not recovered parameters",
        "weights_estimates_identical":bool(np.array_equal(learners["gold"].weights,learners["extracted"].weights)),
        "powers_estimates_identical":bool(np.array_equal(learners["gold"].powers,learners["extracted"].powers)),
        "weights_estimates_equivalent_at_1e_10":bool(np.allclose(learners["gold"].weights,learners["extracted"].weights,rtol=0.,atol=1e-10)),
        "powers_estimates_equivalent_at_1e_10":bool(np.allclose(learners["gold"].powers,learners["extracted"].powers,rtol=0.,atol=1e-10)),
        "primary_membership_identical":results["gold"]["primary"]["selected_indices"]==results["extracted"]["primary"]["selected_indices"],
        "empirical_membership_identical":results["gold"]["empirical"]["selected_indices"]==results["extracted"]["empirical"]["selected_indices"],
        "false_negative_change":results["extracted"]["primary"]["false_negative"]-results["gold"]["primary"]["false_negative"],
        "results":results}


def run_validation(output_path=None):
    start=time.perf_counter();rows=[];complete=[];gold=[]
    counts={"fields":0,"correct_fields":0,"unsafe_resolutions":0,"unit_conversion_errors":0,
            "direction_errors":0,"normalized_value_errors":0,"source_provenance_errors":0,
            "unresolved_expected":0,"unresolved_preserved":0}
    specs={spec["name"]:spec for spec in SCHEMA}
    extraction_start=time.perf_counter()
    for case in REFERENCE_CASES:
        actual=extract_record(case["item_id"],case["text"],SCHEMA)
        errors=[]
        for fact in actual["facts"]:
            name=fact["attribute"];reference=case["reference"][name];spec=specs[name]
            counts["fields"]+=1
            correct=fact["status"]==reference["status"]
            if reference["status"]=="resolved":
                if fact["status"]=="resolved":
                    numerical=abs(fact["canonical_value"]-reference["canonical_value"])<=1e-10
                    correct &= numerical
                    if not numerical or fact["unit"]!=spec["unit"]:counts["unit_conversion_errors"]+=1
                    expected=(reference["canonical_value"]-spec["lower"])/(spec["upper"]-spec["lower"])
                    if spec["direction"]=="cost":expected=1.-expected
                    if abs(fact["normalized_value"]-expected)>1e-12:counts["normalized_value_errors"]+=1;correct=False
                else:correct=False
            else:
                counts["unresolved_expected"]+=1
                if fact["status"]!="resolved" and fact["normalized_value"] is None:counts["unresolved_preserved"]+=1
                else:counts["unsafe_resolutions"]+=1
            if fact["direction"]!=spec["direction"]:counts["direction_errors"]+=1;correct=False
            for evidence in fact["evidence"]:
                begin,end=evidence["source_span"]
                if case["text"][begin:end]!=evidence["source_quote"]:counts["source_provenance_errors"]+=1;correct=False
            if correct:counts["correct_fields"]+=1
            else:errors.append(name)
        rows.append({"item_id":case["item_id"],"source_text":case["text"],"reference_annotation":case["reference"],
                     "extraction":actual,"incorrect_attributes":errors})
        if "gold_normalized" in case:
            complete.append(actual);gold.append(case["gold_normalized"])
    extraction_seconds=time.perf_counter()-extraction_start
    normalized=normalize_records(complete,SCHEMA);gold_matrix=np.asarray(gold,dtype=float)
    max_error=float(np.max(np.abs(normalized["matrix"]-gold_matrix)))
    downstream=_downstream(gold_matrix,normalized["matrix"])
    # Tiny normalization-roundoff changes are measured, not used to change
    # parser outputs. Compare estimates and masks with declared tolerances.
    passed=(counts["correct_fields"]==counts["fields"] and counts["unsafe_resolutions"]==0 and max_error<=1e-12
            and downstream["primary_membership_identical"] and downstream["empirical_membership_identical"])
    report={"track":"bounded_source_grounded_realistic_descriptions","parser_revision":PARSER_REVISION,
        "schema_sha256":schema_digest(SCHEMA),"schema":SCHEMA,
        "reference_annotation_origin":"manually specified independently of parser and controlled catalog serializer",
        "records":len(rows),"complete_downstream_records":len(complete),"unresolved_records_blocked_from_utility_matrix":len(rows)-len(complete),
        "metrics":{**counts,"field_accuracy":counts["correct_fields"]/counts["fields"],
                   "maximum_normalized_value_error_against_manual_reference":max_error},
        "extraction_seconds":extraction_seconds,"total_validation_seconds":time.perf_counter()-start,
        "text_status":"passed_supported_realistic_suite" if passed else "failed_supported_realistic_suite",
        "passed":passed,"downstream":downstream,"cases":rows,
        "general_prose_comprehension_established":False,"local_llm_exercised":False,
        "limitations":["Finite hand-authored English suite, with explicit aliases and integer number words; not unrestricted text understanding.",
            "Category scalar mappings, units, directions and bounds are declared modeling choices, not inferred preferences.",
            "Ambiguous, negated, unknown, conflicting or out-of-range measurements remain unresolved; no silent imputation.",
            "Downstream equivalence is checked only on complete records; blocked records need clarification within the user's turn budget or an explicit missing-data policy.",
            "Evaluated alpha here uses a declared synthetic utility; true alpha for real records without known user utility remains unavailable."]}
    report["source_sha256"]={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
        (("text_ingestion.py",ROOT/"utility_compare"/"text_ingestion.py"),("realistic_text_validation.py",Path(__file__)))}
    if output_path is not None:
        path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.name+".tmp");temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8");temp.replace(path)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("realistic_text_validation.json"))
    args=parser.parse_args(argv);report=run_validation(args.output)
    print(json.dumps({"output":str(args.output),"passed":report["passed"],"metrics":report["metrics"],"text_status":report["text_status"]},indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
