"""IOD's paper off-grid extension on an elicited, continuous power interval.

The observed interval defines the baseline's numerical grid, never the hidden
coordinate powers. Proposition 1 and Theorem 2 of the supplied IOD paper give
the approximation bound, relaxed comparison cuts and expanded possible set.
The public initialization constraints and query selector are retained, with
sparse storage and a bounded, certified pairwise outer classifier. This is not
the paper's completed on-grid experiment or an exact joint-membership solver.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import time

import numpy as np
from scipy import sparse

from .iod_adapter import load_iod
from .iod_lp import linprog, SparseCoefficientPolytope, ScaleDeadline, _build_numeric_features


METHOD = "IOD_offgrid_paper_extension"
MEMBERSHIP_SCOPE = "certified_pairwise_outer_offgrid"
RATIO_EDGES = (0., .25, .5, .75, 1.)


def observed_power_grid(power_range, grid_size=5):
    """Return an endpoint grid and a uniform bound using only an observed range."""
    interval = np.asarray(power_range, dtype=float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or not 0 < interval[0] < interval[1]:
        raise ValueError("power_range must be an elicited positive, increasing two-value interval")
    if isinstance(grid_size, (bool, np.bool_)) or int(grid_size) != grid_size or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    grid = np.linspace(interval[0], interval[1], int(grid_size), dtype=np.float64)
    delta = float(np.max(np.diff(grid))) / 2.
    # Every true exponent and every nearest grid exponent is >= the observed
    # positive lower endpoint. No hidden exponent is consulted for this bound.
    eta = delta / (np.e * float(interval[0]))
    return grid, delta, eta


def simulate_iod_initial_feedback(weights, power_range, ratio_edges=RATIO_EDGES):
    """Evaluator-only simulator of the documented d+2 initial responses.

    This emits only the observed global range, mass ranking and coarse ratio
    intervals. Exact weights and coordinate-specific powers are not emitted.
    The online baseline accepts this feedback, not the truth dictionary.
    """
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 1 or len(weights) < 2 or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("simulation weights must be a positive normalized vector")
    observed_power_grid(power_range)
    edges = np.asarray(ratio_edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0 or edges[-1] != 1
            or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
        raise ValueError("ratio edges must increase strictly from zero to one")
    order = np.argsort(-weights, kind="stable")
    reference = int(order[0])
    ratios = weights / weights[reference]
    bins = np.minimum(np.searchsorted(edges, ratios, side="right")-1, len(edges)-2)
    lower, upper = edges[bins].copy(), edges[bins+1].copy()
    lower[reference] = upper[reference] = 1.
    return {"mass_order": order.tolist(), "reference": reference,
        "ratio_lower": lower.tolist(), "ratio_upper": upper.tolist(),
        "power_range": np.asarray(power_range, dtype=float).tolist(),
        "questions_total": len(weights)+2,
        "protocol": "one global range + one swing vocabulary baseline + d attribute swing responses",
        "ratio_edges": edges.tolist(), "exact_weights_disclosed": False,
        "coordinate_powers_disclosed": False}


def _validated_feedback(feedback, d, power_range):
    if not isinstance(feedback, dict):
        raise ValueError("initial_feedback must contain observed answers")
    order = np.asarray(feedback.get("mass_order"))
    if order.shape != (d,) or order.dtype.kind not in "iu" or set(order.tolist()) != set(range(d)):
        raise ValueError("mass_order must be a complete attribute permutation")
    reference = feedback.get("reference", int(order[0]))
    if (isinstance(reference, (bool, np.bool_)) or not isinstance(reference, (int, np.integer))
            or int(reference) != int(order[0])):
        raise ValueError("reference must be the highest-ranked observed attribute")
    lower = np.asarray(feedback.get("ratio_lower"), dtype=float)
    upper = np.asarray(feedback.get("ratio_upper"), dtype=float)
    if (lower.shape != (d,) or upper.shape != (d,) or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower < 0) or np.any(upper > 1)
            or np.any(lower > upper) or not lower[reference] <= 1 <= upper[reference]):
        raise ValueError("observed ratio intervals must be valid bounds relative to the reference")
    if feedback.get("questions_total", d+2) != d+2:
        raise ValueError("IOD initialization must account for d+2 observed questions")
    if "power_range" in feedback and not np.array_equal(np.asarray(feedback["power_range"],dtype=float), power_range):
        raise ValueError("explicit power_range differs from the observed initialization answer")
    return order.astype(int), int(reference), lower, upper


def _mass_row(d, L, first, first_value, second, second_value):
    columns = np.r_[np.arange(first*L,(first+1)*L),np.arange(second*L,(second+1)*L)]
    values = np.r_[np.full(L,first_value),np.full(L,second_value)]
    return sparse.csr_matrix((values,(np.zeros(2*L,dtype=int),columns)),shape=(1,d*L))


def _initial_region(d, L, order, reference, lower, upper, deadline):
    region = SparseCoefficientPolytope(d,L,deadline=deadline)
    for more,less in zip(order[:-1],order[1:]):
        region.add_le(_mass_row(d,L,int(less),1.,int(more),-1.),0.)
    for attribute in range(d):
        if attribute == reference:
            continue
        region.add_le(_mass_row(d,L,attribute,1.,reference,-float(upper[attribute])),0.)
        region.add_le(_mass_row(d,L,attribute,-1.,reference,float(lower[attribute])),0.)
    region.feasible_point()
    return region


def _dual_certificate(c, A, b, result):
    """Lower bound from a reconstructed dual-feasible point, not primal fun."""
    if len(b):
        values = getattr(getattr(result,"ineqlin",None),"marginals",None)
        y = np.zeros(len(b)) if values is None else np.asarray(values,dtype=float)
        if y.shape != (len(b),) or not np.isfinite(y).all():
            return None
        y = np.minimum(y,0.)
        bound = float(np.min(c-np.asarray(A.T@y).reshape(-1)) + b@y)
        maximum = float(np.max(np.abs(A.data))) if A.nnz else 0.
        magnitude = max(1.,float(np.max(abs(c))),float(abs(y).sum())*maximum,
                        float(abs(y).sum())*float(np.max(abs(b))))
    else:
        bound,magnitude = float(np.min(c)),max(1.,float(np.max(abs(c))))
    return (bound,1e-8*magnitude) if np.isfinite(bound) and np.isfinite(magnitude) else None


def offgrid_outer_membership(Phi, region, epsilon, c_eta, *, max_lp_candidates=32,
                            time_limit_seconds=15., batch_rows=64, anchor_count=6):
    """Retain a certified superset of the paper's expanded joint outer set.

    A candidate is excluded only when a valid lower-bound certificate proves
    that one real anchor beats it for every coefficient vector by more than
    c_eta. Unchecked and unresolved candidates remain selected. This bounded
    pairwise outer approximation is not exact joint-witness classification.
    """
    start=time.perf_counter()
    if (not np.isfinite(epsilon) or epsilon<0 or not np.isfinite(c_eta) or c_eta<0
            or isinstance(max_lp_candidates,bool) or int(max_lp_candidates)!=max_lp_candidates
            or max_lp_candidates<0 or not np.isfinite(time_limit_seconds) or time_limit_seconds<0
            or int(batch_rows)!=batch_rows or batch_rows<1 or int(anchor_count)!=anchor_count or anchor_count<1):
        raise ValueError("invalid off-grid membership configuration")
    if len(Phi.shape)!=2 or Phi.shape[1]!=region.K or Phi.shape[0]<1:
        raise ValueError("features do not match the off-grid coefficient region")
    if not region.contains(region.estimate):
        raise ValueError("membership requires a feasible diagnostic grid estimate")
    A,b=region.arrays();n=len(Phi)
    upper,lower,scores=np.empty(n),np.empty(n),np.empty(n)
    for begin in range(0,n,int(batch_rows)):
        end=min(n,begin+int(batch_rows));block=np.asarray(Phi[begin:end])
        if not np.isfinite(block).all() or np.any(block<0):raise ValueError("features must be finite nonnegative")
        upper[begin:end],lower[begin:end]=block.max(1),block.min(1)
        scores[begin:end]=block@region.estimate
    guard=1e-8
    selected=(1+epsilon)*upper+c_eta>=float(lower.max())-guard
    point_witness=(1+epsilon)*scores+c_eta>=float(scores.max())-guard
    selected[point_witness]=True
    statuses=np.full(n,"retained_outer_unchecked",dtype=object)
    statuses[~selected]="excluded_simplex_envelope"
    statuses[point_witness]="retained_grid_point_witness"
    anchors=np.argsort(-scores,kind="stable")[:min(n,int(anchor_count))]
    anchor_rows=[np.asarray(Phi[int(i)]) for i in anchors]
    checked=calls=unresolved=0;time_exhausted=False
    for index in np.argsort(scores,kind="stable"):
        if not selected[index] or point_witness[index]:continue
        if checked>=max_lp_candidates:break
        if time.perf_counter()-start>=time_limit_seconds:
            time_exhausted=True;break
        checked+=1;statuses[index]="retained_outer_after_checks"
        for anchor in anchor_rows:
            remaining=time_limit_seconds-(time.perf_counter()-start)
            if remaining<=0:time_exhausted=True;break
            c=anchor-(1+epsilon)*np.asarray(Phi[int(index)])
            calls+=1
            try:
                result=linprog(c,A_ub=A if len(b) else None,b_ub=b if len(b) else None,
                    A_eq=sparse.csr_matrix(np.ones((1,region.K))),b_eq=[1.],bounds=(0.,None),
                    method="highs",options={"time_limit":max(1e-4,remaining)})
            except (RuntimeError,ValueError,MemoryError):
                unresolved+=1;statuses[index]="retained_unresolved_solver_error";continue
            certificate=_dual_certificate(c,A,b,result)
            if certificate is not None and certificate[0]>c_eta+certificate[1]:
                selected[index]=False;statuses[index]="excluded_offgrid_dual_certificate";break
            if not result.success:
                unresolved+=1;statuses[index]="retained_unresolved_lp"
    return {"selected":selected,"statuses":statuses.tolist(),"seconds":time.perf_counter()-start,
        "scope":MEMBERSHIP_SCOPE,"exact_membership":False,"c_eta":float(c_eta),
        "candidates_checked":checked,"lp_calls":calls,"unresolved":unresolved,
        "time_exhausted":time_exhausted,"unverified_count":int(np.sum(statuses=="retained_outer_unchecked")),
        "coverage_condition":"true powers lie in the observed range and feedback is truthful; Proposition 1/Theorem 2"}


def grid_scores(X, theta, power_grid, batch_rows=64):
    """Predict utility with diagnostic mixture coefficients, without exponent decoding."""
    X=np.asarray(X);atoms=np.asarray(power_grid,dtype=float);theta=np.asarray(theta,dtype=float)
    if (X.ndim!=2 or atoms.ndim!=1 or len(atoms)<1 or not np.isfinite(atoms).all() or np.any(atoms<=0)
            or theta.shape!=(X.shape[1]*len(atoms),) or not np.isfinite(theta).all()
            or int(batch_rows)!=batch_rows or batch_rows<1):raise ValueError("grid model dimensions or values differ")
    result=np.empty(len(X))
    for start in range(0,len(X),int(batch_rows)):
        end=min(len(X),start+int(batch_rows))
        block=X[start:end]
        if not np.isfinite(block).all() or np.any(block<0) or np.any(block>1):raise ValueError("numeric values must lie in [0,1]")
        result[start:end]=np.power(block[:,:,None],atoms[None,None,:]).reshape(end-start,-1)@theta
    return result


def run_offgrid_iod(X_numeric, initial_feedback, compare, power_range=None, *,
                    adaptive_questions=15, epsilon=.05, seed=42, grid_size=5,
                    pair_pool_size=8, time_limit_seconds=120., membership_lp_candidates=32,
                    membership_lp_seconds=15., feature_path=None, batch_rows=64):
    """Run IOD's approximation-aware extension using observed feedback only."""
    wall=time.perf_counter();X=np.asarray(X_numeric)
    if not isinstance(initial_feedback,dict):raise ValueError("initial_feedback must contain observed answers")
    if X.ndim!=2 or X.shape[0]<2 or X.shape[1]<2:raise ValueError("IOD requires at least two tuples and attributes")
    # Validate block size before using it as a range step. This also keeps
    # malformed scalar inputs from escaping as TypeError/OverflowError.
    for value,name,minimum in [(adaptive_questions,"adaptive_questions",0),(seed,"seed",0),
                              (pair_pool_size,"pair_pool_size",2),(batch_rows,"batch_rows",1)]:
        try:
            integer=int(value)
        except (TypeError,ValueError,OverflowError):
            raise ValueError(name+" is invalid") from None
        if isinstance(value,(bool,np.bool_)) or integer!=value or integer<minimum:
            raise ValueError(name+" is invalid")
    for start in range(0,len(X),int(batch_rows)):
        block=X[start:start+int(batch_rows)]
        if not np.isfinite(block).all() or np.any(block<0) or np.any(block>1):raise ValueError("numeric catalog must lie in [0,1]")
    if not callable(compare):raise ValueError("compare must be an observed feedback callback")
    if not np.isfinite(time_limit_seconds) or time_limit_seconds<0 or not np.isfinite(epsilon) or epsilon<0:
        raise ValueError("time limit and epsilon must be finite and nonnegative")
    power_range=initial_feedback.get("power_range") if power_range is None else power_range
    grid,delta,eta=observed_power_grid(power_range,grid_size)
    d,L=X.shape[1],len(grid)
    order,reference,ratio_lower,ratio_upper=_validated_feedback(initial_feedback,d,np.asarray(power_range,dtype=float))
    c_eta=(2+float(epsilon))*eta
    if feature_path is None:feature_path=Path(tempfile.mkdtemp(prefix="iod_offgrid_"))/"Phi_numeric.npy"
    feature_start=time.perf_counter();Phi=_build_numeric_features(X,grid,feature_path,batch_rows=int(batch_rows))
    feature_seconds=time.perf_counter()-feature_start
    namespace=load_iod(download=False)
    mandatory=d+2
    base={"method":METHOD,"mandatory_required":mandatory,"mandatory_questions":mandatory,
        "requested_adaptive_questions":int(adaptive_questions),"requested_questions_total":mandatory+int(adaptive_questions),
        "grid_size":L,"power_grid":grid,"power_range":np.asarray(power_range,dtype=float),
        "delta":delta,"eta":eta,"comparison_slack":2*eta,"c_eta":c_eta,
        "pair_pool_size":int(pair_pool_size),"public_default_pair_pool_size":20,
        "feature_path":str(Path(feature_path).resolve()),"feature_build_seconds":feature_seconds,
        "exact_membership":False,"membership_scope":MEMBERSHIP_SCOPE,
        "membership_certified":False,
        "certification_condition":"truthful initialization/comparisons and true powers inside the elicited interval",
        "power_estimate":None,"powers_estimate":None,"power_recovery_status":"not_a_coordinate_power_estimator",
        "diagnostic_weights_native":False,
        "provenance":{**namespace["__iod_provenance__"],"paper_sections":["III.B Proposition 1","III.B Theorem 2","IV.A"],
            "variant":"paper off-grid comparison margins and expanded outer set; bounded pairwise LP classifier",
            "dictionary_source":"endpoint-spaced grid from the observed global range only",
            "selector":"unchanged public select_pair_question and _anchor_pool",
            "coefficient_estimate":"mean of recent feasible grid LP witnesses; diagnostic, not coordinate exponent recovery"}}
    interaction_start=time.perf_counter();deadline=interaction_start+float(time_limit_seconds)
    region=None;trace=[];observed=applied=0;status="ok";completed=True;reason="adaptive_budget_exhausted"
    try:
        if time.perf_counter()>=deadline:raise ScaleDeadline("initialization deadline")
        region=_initial_region(d,L,order,reference,ratio_lower,ratio_upper,deadline)
        asked=set()
        for round_number in range(1,int(adaptive_questions)+1):
            question=namespace["select_pair_question"](Phi,region,pool_size=int(pair_pool_size),
                asked=asked,seed=int(seed)+104729*round_number)
            if question is None:reason="native_selector_no_question";break
            previous=region.clone()
            a,b=int(question.a),int(question.b)
            choice=compare(a,b)
            if isinstance(choice,dict):choice=choice.get("choice")
            if isinstance(choice,(bool,np.bool_)) or choice not in (-1,0,1):raise ValueError("feedback must be -1, 0 or 1")
            observed+=1
            entry={"round":round_number,"a":a,"b":b,"pair":[a,b],"choice":int(choice),
                "lower":float(question.lower),"upper":float(question.upper),"width":float(question.width),
                "constraint_applied":False,"offgrid_margin":2*eta}
            trace.append(entry)
            difference=np.asarray(Phi[a]-Phi[b])
            if choice==0:
                region.add_le(difference,2*eta);region.add_le(-difference,2*eta)
            else:region.add_le(-int(choice)*difference,2*eta)
            try:region.feasible_point()
            except ScaleDeadline:
                previous.lp_calls,previous.lp_seconds=region.lp_calls,region.lp_seconds
                region=previous;raise
            entry["constraint_applied"]=True;applied+=1;asked.add(tuple(sorted((a,b))))
    except ScaleDeadline:
        status="time_limited";completed=False;reason="interaction_deadline"
    interaction_seconds=time.perf_counter()-interaction_start
    if region is None:
        Phi._mmap.close()
        return {**base,"status":"time_limited_initialization","completed":False,"stopping_reason":"initialization_deadline",
            "questions_total":mandatory,"pairwise_questions":observed,"applied_pairwise_questions":applied,
            "selected":None,"theta":None,"grid_theta":None,"grid_coefficients":None,"diagnostic_weights":None,"point_scores":None,
            "trace":trace,"interaction_seconds":interaction_seconds,"classification_seconds":None,
            "system_run_seconds":time.perf_counter()-wall,"end_to_end_seconds":time.perf_counter()-wall}
    witnesses=[point for point in region.recent_solutions if region.contains(point)]
    if not witnesses:raise RuntimeError("IOD has no saved feasible grid witness after initialization")
    estimate=np.mean(witnesses,axis=0)
    if not region.contains(estimate):raise RuntimeError("IOD diagnostic mean is not feasible")
    region.estimate=estimate
    membership=offgrid_outer_membership(Phi,region,float(epsilon),c_eta,
        max_lp_candidates=membership_lp_candidates,time_limit_seconds=membership_lp_seconds,batch_rows=int(batch_rows))
    point_scores=np.empty(len(X))
    for begin in range(0,len(X),int(batch_rows)):
        end=min(len(X),begin+int(batch_rows));point_scores[begin:end]=Phi[begin:end]@estimate
    A,b=region.arrays()
    result={**base,"status":status,"completed":completed,"stopping_reason":reason,
        "membership_certified":True,
        "questions_total":mandatory+observed,"pairwise_questions":observed,"applied_pairwise_questions":applied,
        "selected":membership["selected"],"theta":estimate,"grid_theta":estimate,"grid_coefficients":estimate,
        "diagnostic_weights":estimate.reshape(d,L).sum(axis=1),"point_scores":point_scores,
        "membership":membership,"trace":trace,"interaction_seconds":interaction_seconds,
        "classification_seconds":membership["seconds"],"constraint_rows":A.shape[0],"constraint_nnz":A.nnz,
        "lp_calls":region.lp_calls,"lp_seconds":region.lp_seconds}
    Phi._mmap.close()
    result["system_run_seconds"]=result["end_to_end_seconds"]=time.perf_counter()-wall
    return result
