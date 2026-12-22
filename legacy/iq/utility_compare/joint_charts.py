"""Observed joint weight/power results, with honest uncertainty and set scopes.

The primary new answer uses the conservative continuous-feedback certificate.
Its finite ensemble remains a separately reported, uncertified diagnostic.
Full-catalog retention is exposed rather than presented as selective discovery.
The IOD grid mixture does not identify a unique power per coordinate.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

NEW_METHOD = "ContextJointUtility_estimated"
IOD_METHOD = "IOD_offgrid_paper_extension"
METHOD_LABELS = {NEW_METHOD:"New: certified continuous feedback", IOD_METHOD:"IOD off-grid paper extension"}
COLORS = {NEW_METHOD:"#16867C", IOD_METHOD:"#3F6FA0"}
METRICS = ("formal_alpha","precision","recall","set_size","returned_fraction",
           "system_run_seconds","questions_total","range_questions","adaptive_questions",
           "weight_l1","weight_rmse","power_mae","power_rmse","power_log_rmse",
           "prior_weight_l1","prior_power_mae","prior_power_rmse","point_regret","utility_rmse",
           "heldout_utility_rmse","heldout_utility_nrmse","heldout_preference_accuracy","prior_heldout_utility_rmse",
           "envelope_formal_alpha","envelope_precision","envelope_recall","envelope_set_size",
           "empirical_formal_alpha","empirical_bounded_spill","empirical_precision","empirical_recall",
           "empirical_false_negative","empirical_set_size","empirical_returned_fraction",
           "certificate_excluded_count","certificate_candidates_checked","certificate_unresolved_count",
           "certification_seconds","empirical_classification_seconds")


def _method_label(method,frame):
    """Honor stored set semantics when inspecting a CSV from an older run."""
    if method!=NEW_METHOD:return METHOD_LABELS[method]
    rows=frame.loc[frame.method.eq(NEW_METHOD)&_available(frame)]
    if "membership_scope" not in rows:return "New: reported answer (scope unavailable)"
    scopes=set(rows.membership_scope.dropna().astype(str))
    if scopes=={"continuous_range_feedback_outer"}:
        if "membership_certified" in rows and rows.membership_certified.notna().all() and _truthy(rows.membership_certified).all():
            return METHOD_LABELS[method]
        return "New: continuous feedback (certificate unverified)"
    if scopes=={"finite_ensemble_possible_not_certified"}:return "New: finite ensemble (uncertified)"
    return "New: reported answer (mixed/unknown scopes)"


def sample_statistics(values):
    x=np.asarray(values,dtype=float).reshape(-1)
    x=x[np.isfinite(x)]
    answer={"count":int(len(x)),"mean":np.nan,"std":np.nan,"sem":np.nan,
            "ci95_low":np.nan,"ci95_high":np.nan}
    if len(x):answer["mean"]=float(np.mean(x))
    if len(x)>1:
        answer["std"]=float(np.std(x,ddof=1))
        answer["sem"]=answer["std"]/np.sqrt(len(x))
        margin=float(t.ppf(.975,len(x)-1))*answer["sem"]
        answer["ci95_low"],answer["ci95_high"]=answer["mean"]-margin,answer["mean"]+margin
    return answer


def _truthy(values):
    return values.astype(str).str.strip().str.lower().isin(("true","1","1.0"))


def _available(frame):
    status=frame.status.fillna("").astype(str).str.lower()
    return status.isin(("ok","completed","success","time_limited")) | status.str.startswith("ok_")


def _completed(frame):
    result=_available(frame) & ~frame.status.fillna("").astype(str).str.lower().eq("time_limited")
    if "completed" in frame:result &= frame.completed.isna() | _truthy(frame.completed)
    return result


def _prepare(frame):
    missing={"n","d","seed","method","status"}-set(frame)
    if missing:raise ValueError("Joint result columns missing: "+", ".join(sorted(missing)))
    frame=frame.copy()
    if frame.duplicated(["n","d","seed","method"]).any():
        raise ValueError("Duplicate trial rows would inflate the independent sample size")
    if not set(frame.method).issubset(METHOD_LABELS):
        raise ValueError("Unknown method label; old fixed-dictionary results cannot be relabeled as joint learning")
    for key in ("n","d","seed"):
        values=pd.to_numeric(frame[key],errors="coerce")
        if not np.isfinite(values).all() or (values!=np.floor(values)).any():raise ValueError(key+" must contain finite integers")
        frame[key]=values.astype(int)
    if (frame.n<1).any() or (frame.d<1).any() or (frame.seed<0).any():raise ValueError("Invalid dataset dimensions/seed")
    if "utility_rmse" not in frame and "heldout_utility_rmse" in frame:
        frame["utility_rmse"]=frame["heldout_utility_rmse"]
    for metric in METRICS:
        frame[metric]=pd.to_numeric(frame[metric],errors="coerce") if metric in frame else np.nan
        frame.loc[~np.isfinite(frame[metric]),metric]=np.nan
    frame["returned_fraction"]=frame.set_size/frame.n
    frame["empirical_returned_fraction"]=frame.empirical_set_size/frame.n
    for column in ("coverage_valid","alpha_defined"):
        if column in frame:
            frame.loc[frame[column].notna() & ~_truthy(frame[column]),"formal_alpha"]=np.nan
    for column in ("false_negative","fn"):
        if column in frame:frame.loc[pd.to_numeric(frame[column],errors="coerce")>0,"formal_alpha"]=np.nan
    for prefix in ("empirical_","envelope_"):
        for column in (prefix+"coverage_valid",prefix+"alpha_defined"):
            if column in frame:
                frame.loc[frame[column].notna() & ~_truthy(frame[column]),prefix+"formal_alpha"]=np.nan
        for column in (prefix+"false_negative",prefix+"fn"):
            if column in frame:
                frame.loc[pd.to_numeric(frame[column],errors="coerce")>0,prefix+"formal_alpha"]=np.nan
    # An arbitrary exponent extracted from a grid mixture is not a native IOD
    # exponent estimate. Baseline power fields must be absent, not zero-filled.
    for metric in ("power_mae","power_rmse","power_log_rmse"):
        if frame.loc[frame.method.eq(IOD_METHOD),metric].notna().any():
            raise ValueError("IOD grid relaxation has no unique per-attribute power estimate")
    valid_new=frame.loc[frame.method.eq(NEW_METHOD)&_available(frame)]
    if (valid_new.questions_total.dropna()>15).any():raise ValueError("New learner exceeded the total 15-question cap")
    if "range_questions" in valid_new and (valid_new.range_questions.dropna()<1).any():
        raise ValueError("The elicited range question must be counted")
    counts=valid_new[["questions_total","range_questions","adaptive_questions"]].dropna()
    if len(counts) and not np.allclose(counts.questions_total,counts.range_questions+counts.adaptive_questions):
        raise ValueError("Total questions must include range and adaptive questions")
    return frame


def new_coverage_diagnostics(frame):
    """One row per actual new run, keeping certified/empirical sets distinct.

    A small empirical spill with missing targets never becomes formal alpha.
    Full-catalog and range-only fallback flags make vacuous coverage visible.
    Budget-sweep callers must deduplicate shared rows before calling this.
    """
    frame=_prepare(frame)
    result=frame.loc[frame.method.eq(NEW_METHOD)].copy()
    columns=["n","d","seed","status","completed","membership_scope","membership_certified",
        "formal_alpha","alpha_defined","coverage_valid","precision","recall","false_negative","set_size","returned_fraction",
        "empirical_membership_scope","empirical_formal_alpha","empirical_bounded_spill","empirical_alpha_defined",
        "empirical_coverage_valid","empirical_precision","empirical_recall","empirical_false_negative","empirical_set_size","empirical_returned_fraction",
        "envelope_formal_alpha","envelope_coverage_valid","envelope_precision","envelope_recall","envelope_set_size",
        "returns_all","certificate_fallback_reason","certificate_uses_feedback","certificate_excluded_count",
        "certificate_candidates_checked","certificate_unresolved_count","certificate_time_exhausted",
        "certification_seconds","empirical_classification_seconds","certificate_assumptions"]
    for column in columns:
        if column not in result:result[column]=np.nan
    result=result[columns]
    result["primary_excluded_count"]=result.n-result.set_size
    result["envelope_returned_fraction"]=result.envelope_set_size/result.n
    result["exclusions_beyond_range_envelope"]=result.envelope_set_size-result.set_size
    known=result.set_size.notna()
    full=pd.Series(pd.NA,index=result.index,dtype="boolean")
    full.loc[known]=result.loc[known,"set_size"].eq(result.loc[known,"n"])
    result["returns_all"]=full
    nonselective=full.fillna(False)
    result["coverage_selectivity_note"]="selectivity must be assessed with returned fraction and alpha"
    result.loc[nonselective,"coverage_selectivity_note"]="FULL CATALOG RETAINED: coverage does not establish selectivity"
    result.loc[~known,"coverage_selectivity_note"]="No returned-set measurement available"
    result["empirical_spill_note"]="empirical_bounded_spill is descriptive; formal alpha requires empirical coverage"
    return result.sort_values(["n","d","seed"],kind="stable").reset_index(drop=True)


def write_new_coverage_diagnostics(frame,output_dir):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    result=new_coverage_diagnostics(frame)
    path=output/"new_coverage_diagnostics.csv";temporary=path.with_suffix(".csv.tmp")
    result.to_csv(temporary,index=False);temporary.replace(path)
    return path


def _expected(group,expected_seeds=None):
    if expected_seeds is not None:return len(expected_seeds)
    values=pd.to_numeric(group.get("expected_runs",pd.Series(dtype=float)),errors="coerce").dropna()
    return int(values.max()) if len(values) else int(group.seed.nunique())


def summarize_joint_results(frame,expected_seeds=None):
    frame=_prepare(frame)
    if expected_seeds is not None:
        expected_seeds=list(expected_seeds)
        if not expected_seeds or len(set(expected_seeds))!=len(expected_seeds):raise ValueError("Expected seeds must be distinct")
        if not set(frame.seed).issubset(set(expected_seeds)):raise ValueError("Observed seed outside the experiment plan")
    records,pairs=[],[]
    for (n,d,method),group in frame.groupby(["n","d","method"],sort=True):
        expected=_expected(group,expected_seeds)
        counts={"expected_runs":expected,"attempted_runs":len(group),"available_runs":int(_available(group).sum()),
                "completed_runs":int(_completed(group).sum()),"failed_runs":int((~_available(group)).sum()),
                "anytime_runs":int((_available(group)&~_completed(group)).sum()),"missing_runs":max(0,expected-len(group))}
        for scope,mask in (("available_anytime",_available(group)),("completed_only",_completed(group))):
            for metric in METRICS:
                stats=sample_statistics(group.loc[mask,metric])
                records.append({"n":int(n),"d":int(d),"method":method,"scope":scope,"metric":metric,**stats,**counts})
    for (n,d),group in frame.groupby(["n","d"],sort=True):
        new=group.loc[group.method.eq(NEW_METHOD)].set_index("seed")
        old=group.loc[group.method.eq(IOD_METHOD)].set_index("seed")
        common=new.index.intersection(old.index).sort_values()
        if not len(common):continue
        first,second=new.reindex(common),old.reindex(common)
        for scope,mask in (("available_anytime",_available(first)&_available(second)),
                           ("completed_only",_completed(first)&_completed(second))):
            for metric in METRICS:
                stats=sample_statistics(first.loc[mask,metric]-second.loc[mask,metric])
                pairs.append({"n":int(n),"d":int(d),"scope":scope,"metric":metric,"difference":"new_minus_IOD",
                              **stats,"n_pairs":stats["count"],"expected_pairs":_expected(group,expected_seeds),
                              "matched_attempts":len(common),"unmatched_new":len(new.index.difference(old.index)),
                              "unmatched_IOD":len(old.index.difference(new.index))})
    return pd.DataFrame(records),pd.DataFrame(pairs)


def write_joint_summaries(csv_path,output_dir,expected_seeds=None):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(csv_path)
    method,paired=summarize_joint_results(raw,expected_seeds)
    if paired.empty:
        paired=pd.DataFrame(columns=["n","d","scope","metric","difference","mean","std","sem","ci95_low","ci95_high","count","n_pairs"])
    result=[]
    for name,frame in (("joint_method_summary.csv",method),("joint_paired_summary.csv",paired)):
        path=output/name;temporary=path.with_suffix(".csv.tmp")
        frame.to_csv(temporary,index=False);temporary.replace(path);result.append(path)
    write_new_coverage_diagnostics(raw,output)
    return result


def plot_joint_results(csv_path,output_dir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    frame=_prepare(pd.read_csv(csv_path))
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    if frame.empty:raise ValueError("No joint result rows to plot")
    single_run=bool(frame.groupby(["n","d","method"]).seed.nunique().eq(1).all())
    statistics_note=("Single measured run per size and method; no averages or confidence intervals. * Includes a valid anytime result."
                     if single_run else
                     "Means and 95% t intervals use finite independent seeds; no interval for n<2. * Includes a valid anytime result.")
    dimensions=sorted(frame.d.unique());tuple_counts=sorted(frame.n.unique())
    methods=[m for m in (NEW_METHOD,IOD_METHOD) if m in set(frame.method)]
    method_labels={method:_method_label(method,frame) for method in methods}
    valid=frame.loc[_available(frame)].copy()
    paths=[]

    def curve(ax,data,metric,label,color,scale=1.,style="-",marker="o"):
        points=[]
        for d in dimensions:
            group=data.loc[data.d.eq(d)]
            stats=sample_statistics(group[metric]*scale)
            if stats["count"]:points.append((d,stats,bool((~_completed(group)).any())))
        if not points:return False
        x=[p[0] for p in points];y=[p[1]["mean"] for p in points]
        partial=any(p[2] for p in points)
        ax.plot(x,y,color=color,linestyle=style,marker=marker,label=label+(" *" if partial else ""),lw=1.8)
        for d,s,part in points:
            if s["count"]>1:
                ax.errorbar([d],[s["mean"]],yerr=[[max(0.,s["mean"]-s["ci95_low"])],[max(0.,s["ci95_high"]-s["mean"])]],fmt="none",color=color,capsize=3)
            if part:ax.annotate("*",(d,s["mean"]),xytext=(4,5),textcoords="offset points",color=color)
        return True

    def finish_axis(ax,title,ylabel):
        ax.set_xscale("log");ax.set_xticks(dimensions,[f"{d:,}" for d in dimensions])
        ax.set(title=title,xlabel="Attributes",ylabel=ylabel);ax.grid(alpha=.2);ax.margins(y=.18)
        if ax.lines:ax.legend(fontsize=8,frameon=False)
        else:ax.text(.5,.5,"N/A",ha="center",transform=ax.transAxes,color="#667085")

    def save(fig,name,title,footer):
        fig.suptitle(title,fontsize=15)
        height=float(fig.get_size_inches()[1])
        fig.text(.025,.27/height,footer,fontsize=8.5)
        fig.text(.025,.08/height,statistics_note,fontsize=8.5)
        fig.tight_layout(rect=(0,.55/height,1,.95))
        path=output/name;fig.savefig(path,dpi=170,bbox_inches="tight",facecolor="white");plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(len(tuple_counts),2,figsize=(12,max(4.6,3.2*len(tuple_counts))),squeeze=False)
    for row,n in enumerate(tuple_counts):
        for col,(metric,title) in enumerate((("formal_alpha","Realized alpha (coverage-valid only)"),("system_run_seconds","Active system seconds"))):
            ax=axes[row,col]
            for method in methods:curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(method)],metric,method_labels[method],COLORS[method])
            finish_axis(ax,f"{n:,} tuples",title)
    save(fig,"joint_alpha_runtime.png","Joint unknown weights and powers: quality and active time",
         "Alpha uses coverage-valid runs only; see valid-alpha counts. Primary answer scope is labeled; setup is excluded.")

    fig,axes=plt.subplots(len(tuple_counts),2,figsize=(12,max(4.6,3.2*len(tuple_counts))),squeeze=False)
    for row,n in enumerate(tuple_counts):
        for col,(metric,prior,title) in enumerate((("weight_l1","prior_weight_l1","Weight L1 error"),("power_mae","prior_power_mae","Power mean absolute error"))):
            ax=axes[row,col]
            for method in methods:
                if method==IOD_METHOD and metric.startswith("power"):
                    ax.text(.03,.94,"IOD powers: N/A (grid mixture)",transform=ax.transAxes,va="top",fontsize=8,color=COLORS[method]);continue
                curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(method)],metric,method_labels[method],COLORS[method])
            curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(NEW_METHOD)],prior,"Prior reference","#333333",style="--",marker="x")
            finish_axis(ax,f"{n:,} tuples",title)
    save(fig,"joint_parameter_recovery.png","Weights and individual continuous powers are evaluated separately",
         "The prior is uniform weights and the elicited-range midpoint. IOD weight recovery is a diagnostic coefficient-mass estimate.")

    fig,axes=plt.subplots(len(tuple_counts),3,figsize=(15,max(4.6,3.2*len(tuple_counts))),squeeze=False)
    for row,n in enumerate(tuple_counts):
        for col,(metric,title) in enumerate((("precision","Precision (%)"),("recall","Recall (%)"),("returned_fraction","Returned catalog (%)"))):
            ax=axes[row,col]
            for method in methods:curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(method)],metric,method_labels[method],COLORS[method],scale=100.)
            envelope=valid.loc[valid.n.eq(n)&valid.method.eq(NEW_METHOD)].copy()
            envelope_metric={"precision":"envelope_precision","recall":"envelope_recall","returned_fraction":"envelope_fraction"}[metric]
            envelope["envelope_fraction"]=envelope.envelope_set_size/envelope.n
            if envelope[envelope_metric].notna().any():curve(ax,envelope,envelope_metric,"Safe range envelope","#8064A2",scale=100.,style=":",marker="x")
            empirical_metric={"precision":"empirical_precision","recall":"empirical_recall","returned_fraction":"empirical_returned_fraction"}[metric]
            if envelope[empirical_metric].notna().any():
                curve(ax,envelope,empirical_metric,"Empirical ensemble (uncertified)","#B36B22",scale=100.,style="--",marker="s")
            finish_axis(ax,f"{n:,} tuples",title)
            low,high=ax.get_ylim();ax.set_ylim(min(0.,low),max(105.,high));ax.set_yticks([0,25,50,75,100])
            if metric=="returned_fraction":
                known=envelope.set_size.notna()
                full=int((known&envelope.set_size.eq(envelope.n)).sum())
                if full:
                    ax.set_title(f"{n:,} tuples\nFull catalog retained: {full}/{int(known.sum())} new runs",fontsize=10)
    save(fig,"joint_membership.png","Membership coverage and selectivity",
         "Full recall can coexist with full-catalog retention. Empirical ensemble and range-only envelope remain separate from the primary answer.")

    fig,axes=plt.subplots(len(tuple_counts),2,figsize=(12,max(4.6,3.2*len(tuple_counts))),squeeze=False)
    for row,n in enumerate(tuple_counts):
        for col,(metric,title) in enumerate((("point_regret","Selected-item relative regret (%)"),("utility_rmse","Held-out utility RMSE"))):
            ax=axes[row,col]
            for method in methods:curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(method)],metric,method_labels[method],COLORS[method],scale=100. if metric=="point_regret" else 1.)
            if metric=="utility_rmse":
                curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(NEW_METHOD)],"prior_heldout_utility_rmse","Prior reference","#333333",style="--",marker="x")
            finish_axis(ax,f"{n:,} tuples",title)
    save(fig,"joint_prediction_quality.png","Utility prediction and selected-item quality",
         "Low selected-item regret does not establish complete weight/power recovery or a small alpha for the whole returned set.")

    fig,axes=plt.subplots(1,len(tuple_counts),figsize=(5.1*len(tuple_counts),4.9),squeeze=False)
    for ax,n in zip(axes[0],tuple_counts):
        for method in methods:curve(ax,valid.loc[valid.n.eq(n)&valid.method.eq(method)],"questions_total",method_labels[method],COLORS[method])
        finish_axis(ax,f"{n:,} tuples","Total questions (symlog)");ax.set_yscale("symlog",linthresh=20)
        top=ax.get_ylim()[1];ax.set_ylim(0,max(20.,top*1.5))
        ax.axhline(15,color="#667085",linestyle=":",lw=1)
    save(fig,"joint_question_burden.png","The new system's 15-question cap includes the range answer",
         "New: one range question plus at most fourteen adaptive comparisons. IOD: d+2 initialization questions plus its configured adaptive budget.")

    fig,axes=plt.subplots(1,len(methods),figsize=(5.3*len(methods),max(4.8,1.1*len(dimensions)+2.)),squeeze=False)
    for ax,method in zip(axes[0],methods):
        colors=np.full((len(dimensions),len(tuple_counts)),3.)
        labels={}
        for i,d in enumerate(dimensions):
            for j,n in enumerate(tuple_counts):
                group=frame.loc[frame.method.eq(method)&frame.n.eq(n)&frame.d.eq(d)]
                if group.empty:labels[i,j]="Not run";continue
                completed=int(_completed(group).sum());anytime=int((_available(group)&~_completed(group)).sum())
                valid_alpha=int((_available(group)&group.formal_alpha.notna()).sum())
                failed=int((~_available(group)).sum());planned=_expected(group)
                colors[i,j]=0 if completed==len(group) else 1 if anytime else 2
                labels[i,j]=f"{completed}/{planned} complete\n{valid_alpha}/{planned} valid alpha\n{anytime} anytime; {failed} failed"
        ax.imshow(colors,cmap=ListedColormap(["#ABD7BC","#F4D3A1","#E7ADAD","#EEEEEE"]),vmin=0,vmax=3,aspect="auto")
        ax.set(xticks=range(len(tuple_counts)),xticklabels=[f"{n:,}" for n in tuple_counts],yticks=range(len(dimensions)),
               yticklabels=[f"{d:,}" for d in dimensions],xlabel="Tuples",ylabel="Attributes",title=method_labels[method])
        for (i,j),label in labels.items():ax.text(j,i,label,ha="center",va="center",fontsize=9)
    save(fig,"joint_completion.png","Completion counts are separate from answer quality",
         "Completed means the run ended under its question protocol; it is not evidence of parameter recovery or a coverage certificate.")
    write_joint_summaries(csv_path,output.parent)
    return paths
