"""Separate measured execution, coverage, learning, selectivity and claims."""
from __future__ import annotations
import math
import pandas as pd


def _number(value):
    try:
        value=float(value)
        return value if math.isfinite(value) else None
    except (TypeError,ValueError):return None


def _true(value):
    if value is True:return True
    if isinstance(value,str):return value.strip().lower()=="true"
    return _number(value)==1.


def row_outcomes(row):
    """Do not mistake finite alpha or completed execution for discovery success."""
    r=dict(row)
    size,n=_number(r.get("set_size")),_number(r.get("n"))
    full=_true(r.get("returns_all")) or (size is not None and n is not None and size>=n)
    excluded=n-size if n is not None and size is not None else None
    envelope=_number(r.get("envelope_set_size"))
    r.update(execution_status="completed" if _true(r.get("completed")) and r.get("status")=="ok"
             else "time_limited" if r.get("status")=="time_limited" else str(r.get("status","unknown")),
             coverage_status="valid" if _true(r.get("coverage_valid")) else "invalid_or_unavailable",
             selectivity_status="uninformative_full_catalog" if full else "narrowed" if excluded is not None and excluded>0 else "unavailable",
             primary_excluded_count=excluded,
             exclusions_beyond_range_envelope=envelope-size if envelope is not None and size is not None else None,
             text_status=r.get("text_status","controlled_numeric_extraction_only"),
             alpha_is_model_certificate=False)
    if _true(r.get("joint_parameter_improved")):
        r["learning_status"]="parameter_error_improved_not_identifiability_proof"
    elif _number(r.get("joint_parameter_error")) is not None:r["learning_status"]="parameter_improvement_not_demonstrated"
    else:r["learning_status"]="not_evaluated"
    r["discovery_quality_passed"]=(r["coverage_status"]=="valid" and not full
        and excluded is not None and excluded>0
        and (envelope is None or (size is not None and size<envelope)))
    return r


def build_claims(frame):
    """One row per paired budget; shared new runs remain a single measurement."""
    rows=[]
    if frame.empty:return pd.DataFrame()
    for key,g in frame.groupby(["n","d","seed"],dropna=False,sort=True):
        new=g[g.method.eq("ContextJointUtility_estimated")]
        iod=g[g.method.eq("IOD_offgrid_paper_extension")]
        if new.empty:continue
        reference=row_outcomes(new.iloc[0].to_dict())
        for _,b in iod.iterrows():
            b=b.to_dict();a=_number(reference.get("formal_alpha"));ba=_number(b.get("formal_alpha"))
            t=_number(reference.get("system_run_seconds"));bt=_number(b.get("system_run_seconds"))
            comparable=(a is not None and ba is not None and _true(reference.get("coverage_valid")) and _true(b.get("coverage_valid")))
            complete=reference["execution_status"]=="completed" and b.get("status")=="ok" and _true(b.get("completed"))
            speed=bt/t if t is not None and bt is not None and t>0 and bt>0 else None
            q=_number(reference.get("questions_total"));bq=_number(b.get("questions_total"))
            alpha_ok=comparable and a<=ba+1e-10
            question_ok=q is not None and bq is not None and q<=15 and q<bq
            overall=(complete and alpha_ok and question_ok and reference["discovery_quality_passed"] and speed is not None and speed>1)
            rows.append(dict(zip(("n","d","seed"),key)))
            rows[-1].update(iod_adaptive_budget=b.get("iod_adaptive_budget"),new_formal_alpha=a,iod_formal_alpha=ba,
                new_seconds=t,iod_seconds=bt,speedup_iod_over_new=speed,new_questions=q,iod_questions=bq,
                comparison_scope="completed" if complete else "anytime_or_incomplete",
                alpha_goal_met=alpha_ok,question_goal_met=question_ok,
                selectivity_status=reference["selectivity_status"],discovery_quality_passed=reference["discovery_quality_passed"],
                runtime_goal_met=bool(speed is not None and speed>1),
                complete_numeric_comparison_goal_met=overall,
                text_superiority_established=False,
                overall_claim_status="numeric_goals_met_text_separate" if overall else "goals_not_all_met")
    return pd.DataFrame(rows)


def export_outcomes(directory):
    from pathlib import Path
    root=Path(directory);path=root/"all_budget_results.csv"
    if not path.is_file():return {}
    frame=pd.read_csv(path)
    enriched=pd.DataFrame([row_outcomes(r) for r in frame.to_dict("records")])
    enriched.to_csv(root/"results_with_outcomes.csv",index=False)
    claims=build_claims(enriched);claims.to_csv(root/"claims_by_budget.csv",index=False)
    unique=enriched[enriched.method.eq("ContextJointUtility_estimated")].drop_duplicates(["n","d","seed"])
    unique.to_csv(root/"new_unique_outcomes.csv",index=False)
    best=[]
    if len(claims):
        for key,g in claims.groupby(["n","d","seed"],sort=True):
            # Best completed baseline with coverage and alpha at least as good
            # as the new result; do not cherry-pick a slow high-budget run.
            valid=g[(g.comparison_scope=="completed") & g.iod_formal_alpha.notna()
                & g.new_formal_alpha.notna() & (g.iod_formal_alpha<=g.new_formal_alpha+1e-10)]
            if len(valid):best.append(valid.loc[valid.iod_seconds.idxmin()].to_dict())
        pd.DataFrame(best).to_csv(root/"best_matching_quality_iod_reference.csv",index=False)
    return {"unique_new_cases":len(unique),"paired_comparisons":len(claims),
        "uninformative_new_cases":int(unique.selectivity_status.eq("uninformative_full_catalog").sum()),
        "completed_numeric_goal_pairs":int(claims.complete_numeric_comparison_goal_met.sum()) if len(claims) else 0,
        "text_superiority_established":False,"note":"Outcome gates are measurements, not a guarantee of general superiority."}
