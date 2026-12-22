"""Evaluator-only joint-parameter metrics and honestly scoped set classifiers.

The unknown-power learner fits U(x)=sum_i w_i*x_i**p_i. A finite ensemble is
useful for acquisition and an empirical candidate set; it is not the complete
continuous feasible family and supplies no coverage certificate. A separate
range/simplex envelope is certified for the broader declared model, ignoring
feedback. Hidden utility parameters are accepted only by the evaluator below.
"""
from __future__ import annotations

import time
import numpy as np


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _epsilon(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    return float(value)


def _range(value):
    bounds=np.asarray(value,dtype=float)
    if bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[0] <= 0 or bounds[1] < bounds[0]:
        raise ValueError("power_range must be finite positive [lower,upper] with lower <= upper")
    return tuple(map(float,bounds))


def _matrix(X):
    X=np.asarray(X)
    if X.ndim!=2 or not X.shape[0] or not X.shape[1]:
        raise ValueError("X must have nonempty (n,d) shape")
    return X


def _block(block):
    block=np.asarray(block,dtype=float)
    if not np.isfinite(block).all() or np.any(block<0) or np.any(block>1):
        raise ValueError("Utility inputs must be finite normalized values in [0,1]")
    return block


def _weights(value,d,name="weights"):
    array=np.asarray(value,dtype=float)
    if (array.shape!=(d,) or not np.isfinite(array).all() or np.any(array<0)
            or not np.isclose(array.sum(),1.,rtol=0.,atol=1e-8)):
        raise ValueError(f"{name} must be a finite nonnegative simplex vector of length d")
    return array


def _powers(value,d,power_range=None,name="powers"):
    array=np.asarray(value,dtype=float)
    if array.shape!=(d,) or not np.isfinite(array).all() or np.any(array<=0):
        raise ValueError(f"{name} must contain d finite positive continuous powers")
    if power_range is not None:
        lower,upper=_range(power_range)
        if np.any(array<lower) or np.any(array>upper):
            raise ValueError(f"{name} lies outside the user-elicited power range; no clipping was applied")
    return array


def joint_scores(X,weights,powers,batch_rows=64):
    """Blocked exact scoring without a finite power dictionary or d-by-d data."""
    X=_matrix(X);batch_rows=_integer(batch_rows,"batch_rows")
    weights=_weights(weights,X.shape[1]);powers=_powers(powers,X.shape[1])
    scores=np.empty(len(X),dtype=float)
    for start in range(0,len(X),batch_rows):
        block=_block(X[start:start+batch_rows])
        scores[start:start+len(block)]=np.power(block,powers[None,:]) @ weights
    return scores


def _membership_mask(value,n):
    if isinstance(value,set):value=sorted(value)
    values=np.asarray(value)
    if values.dtype.kind=="b":
        if values.shape!=(n,):raise ValueError("Boolean membership mask must have shape (n,)")
        return values.copy()
    if values.ndim!=1:raise ValueError("Membership must be a Boolean mask or one-dimensional integer indices")
    result=np.zeros(n,dtype=bool)
    if not values.size:return result
    if values.dtype.kind not in "iu" or np.any(values<0) or np.any(values>=n):
        raise ValueError("Membership indices must be integers inside the catalog")
    result[values.astype(int)]=True
    return result


def certified_range_envelope(X,power_range,epsilon,batch_rows=64):
    """Certified outer envelope for all simplex weights and powers in the range.

    For every admissible model, max_q min_i q_i**upper is a lower bound on its
    optimum and max_i x_i**lower is an upper bound on an item's utility. Items
    that cannot clear the tolerance even under those bounds are excluded.
    This certificate deliberately ignores feedback and may remain very broad.
    """
    started=time.perf_counter()
    X=_matrix(X);lower,upper=_range(power_range)
    epsilon=_epsilon(epsilon);batch_rows=_integer(batch_rows,"batch_rows")
    lower_scores=np.empty(len(X));upper_scores=np.empty(len(X))
    for start in range(0,len(X),batch_rows):
        block=_block(X[start:start+batch_rows])
        lower_scores[start:start+len(block)]=np.power(block,upper).min(axis=1)
        upper_scores[start:start+len(block)]=np.power(block,lower).max(axis=1)
    lower_optimum=float(lower_scores.max())
    selected=(1.+epsilon)*upper_scores >= lower_optimum-1e-12
    return {"selected":selected,"membership_scope":"certified_range_simplex_envelope",
            "scope":"certified_range_simplex_envelope","membership_certified":True,
            "certified":True,"exact_membership":False,
            "uses_feedback":False,"power_range":[lower,upper],
            "certificate_assumptions":"Normalized benefit data, nonnegative simplex weights, and every true power in the elicited positive range",
            "lower_bound_on_optimum":lower_optimum,"excluded_count":int((~selected).sum()),
            "seconds":time.perf_counter()-started}


def empirical_joint_membership(X,learner,epsilon,batch_rows=64,*,include_envelope=True):
    """Union of near-optimal items supported by a finite fitted ensemble.

    Only observable inputs and fitted parameters are accepted. The actual
    hidden utility is never supplied. The point fit is included as one model.
    A separately labeled certified envelope may be returned for comparison;
    the empirical union is never relabeled as an exact/certified outer set.
    """
    started=time.perf_counter();X=_matrix(X)
    epsilon=_epsilon(epsilon);batch_rows=_integer(batch_rows,"batch_rows")
    d=X.shape[1];power_range=_range(learner.power_range)
    point_w=_weights(learner.weights,d,"estimated weights")
    point_p=_powers(learner.powers,d,power_range,"estimated powers")
    ensemble_w=np.asarray(learner.particle_weights,dtype=float)
    ensemble_p=np.asarray(learner.particle_powers,dtype=float)
    if ensemble_w.ndim!=2 or ensemble_w.shape[1]!=d or not len(ensemble_w) or ensemble_p.shape!=ensemble_w.shape:
        raise ValueError("The fitted parameter ensemble must contain matching nonempty (E,d) weight/power arrays")
    for w,p in zip(ensemble_w,ensemble_p):
        _weights(w,d,"ensemble weights");_powers(p,d,power_range,"ensemble powers")
    models_w=np.vstack([point_w,ensemble_w]);models_p=np.vstack([point_p,ensemble_p])
    scores=np.empty((len(models_w),len(X)),dtype=float)
    for start in range(0,len(X),batch_rows):
        block=_block(X[start:start+batch_rows])
        for model,(w,p) in enumerate(zip(models_w,models_p)):
            scores[model,start:start+len(block)]=np.power(block,p[None,:]) @ w
    near=(1.+epsilon)*scores >= scores.max(axis=1,keepdims=True)-1e-12
    selected=near.any(axis=0)
    empirical_seconds=time.perf_counter()-started
    result={"selected":selected,"point_selected":near[0],"point_scores":scores[0],
        "membership_scope":"finite_ensemble_possible_not_certified",
        "scope":"finite_ensemble_possible_not_certified","membership_certified":False,
        "certified":False,"exact_membership":False,"ensemble_size":len(ensemble_w),
        "models_evaluated":len(models_w),"power_range":list(power_range),
        "empirical_seconds":empirical_seconds,
        "limitation":"The finite acquisition ensemble is not the complete continuous feasible model family or a calibrated posterior"}
    if include_envelope:
        envelope=certified_range_envelope(X,power_range,epsilon,batch_rows)
        result.update(certified_envelope_selected=envelope["selected"],envelope=envelope)
    result["seconds"]=time.perf_counter()-started
    return result


def _grid_parameters(result,d,power_range):
    theta=result.get("grid_theta")
    grid=result.get("power_grid")
    if theta is None and grid is None:return None
    grid=np.asarray(grid,dtype=float)
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or np.any(grid<=0) or len(np.unique(grid))!=len(grid):
        raise ValueError("Baseline power_grid must contain distinct finite positive atoms")
    lower,upper=power_range
    if np.any(grid<lower) or np.any(grid>upper):
        raise ValueError("Baseline grid lies outside its elicited range")
    theta=np.asarray(theta,dtype=float)
    if (theta.shape!=(d*len(grid),) or not np.isfinite(theta).all() or np.any(theta<0)
            or not np.isclose(theta.sum(),1.,rtol=0.,atol=1e-8)):
        raise ValueError("Baseline grid_theta must be a full normalized nonnegative coefficient vector")
    return theta.reshape(d,len(grid)),grid


def _grid_scores(X,parameters,batch_rows):
    theta,grid=parameters;X=_matrix(X)
    scores=np.empty(len(X),dtype=float)
    for start in range(0,len(X),batch_rows):
        block=_block(X[start:start+batch_rows]);value=np.zeros(len(block))
        # One (batch,d) atom at a time avoids a large (batch,d,L) tensor.
        for index,power in enumerate(grid):value+=np.power(block,power) @ theta[:,index]
        scores[start:start+len(block)]=value
    return scores


def _preference_accuracy(actual,predicted,*,max_pairs=65536,seed=80392,return_details=False):
    """Exact small-catalog accuracy or a bounded uniform pair estimate.

    Large catalogs draw ordered distinct endpoints uniformly with replacement;
    each unordered pair therefore has the same probability, without rejection
    or data-dependent selection. Truth ties are omitted from the accuracy and
    predicted ties receive half credit. The pair cap bounds time and temporary
    memory independently of the number of catalog pairs.
    """
    actual,predicted=np.asarray(actual,dtype=float),np.asarray(predicted,dtype=float)
    if actual.ndim!=1 or predicted.shape!=actual.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Preference accuracy requires matching finite score vectors")
    max_pairs=_integer(max_pairs,"max_pairs");seed=_integer(seed,"seed",0)
    n=len(actual);total_pairs=n*(n-1)//2
    exact=total_pairs<=max_pairs
    if exact:
        left,right=np.triu_indices(n,1)
    else:
        rng=np.random.default_rng(seed)
        left=rng.integers(0,n,size=max_pairs)
        right=rng.integers(0,n-1,size=max_pairs)
        right+=right>=left
    truth=actual[left]-actual[right];estimate=predicted[left]-predicted[right]
    informative=np.abs(truth)>1e-12
    credits=np.where(np.abs(estimate)<=1e-12,.5,(np.sign(truth)==np.sign(estimate)).astype(float))
    accuracy=float(credits[informative].mean()) if informative.any() else None
    details={"scope":"exact_all_pairs" if exact else "uniform_distinct_endpoint_pairs_with_replacement",
             "exact":exact,"total_pairs":total_pairs,"pairs_evaluated":len(left),
             "informative_pairs":int(informative.sum()),"pair_cap":max_pairs,
             "sampling_seed":None if exact else seed}
    return (accuracy,details) if return_details else accuracy


def evaluate_joint_result(result,catalog,truth,epsilon,batch_rows=64):
    """Measure weights, continuous powers, predictions and returned membership.

    This is an evaluator: hidden weights/powers and held-out utilities are never
    returned to the online question selector. A paper-grid IOD relaxation does
    not output unique continuous powers; those error fields remain None rather
    than being fabricated from an argmax or an average of grid atom values.
    """
    epsilon=_epsilon(epsilon);batch_rows=_integer(batch_rows,"batch_rows")
    if result.get("selected") is None:
        return {"evaluation_available":False,"formal_alpha":None,"alpha_defined":False,
                "coverage_valid":None,"power_estimate_available":False}
    X=_matrix(catalog.X_numeric if hasattr(catalog,"X_numeric") else catalog.X)
    n,d=X.shape
    if int(catalog.n)!=n or int(catalog.d)!=d:raise ValueError("Catalog dimensions disagree with the numerical evaluator input")
    power_range=_range(truth["power_range"])
    true_w=_weights(truth["weights"],d,"true weights")
    true_p=_powers(truth["powers"],d,power_range,"true powers")
    if result.get("power_range") is not None and _range(result["power_range"])!=power_range:
        raise ValueError("Estimated and true utilities must refer to the same user-elicited power range")
    actual=joint_scores(X,true_w,true_p,batch_rows)
    optimum=float(actual.max());gold=(1.+epsilon)*actual >= optimum-1e-12
    selected=_membership_mask(result["selected"],n)
    tp=int(np.sum(selected&gold));fp=int(np.sum(selected&~gold));fn=int(np.sum(~selected&gold));tn=int(np.sum(~selected&~gold))
    extra=selected&~gold
    spill=max(0.,float(np.max(optimum-(1.+epsilon)*actual[extra]))) if extra.any() else 0.
    valid=fn==0
    metrics={"evaluation_available":True,"formal_alpha":spill if valid else None,
        "alpha_defined":valid,"alpha_status":"coverage_valid_evaluated_spill" if valid else "invalid_missing_true_member",
        "coverage_valid":valid,"bounded_spill":spill,
        "alpha_spill_relative":spill/optimum if valid and optimum>0 else (0. if valid else None),
        "membership_scope":result.get("membership_scope",result.get("scope","unknown")),
        "membership_certified":bool(result.get("membership_certified",result.get("certified",False))),
        "exact_membership":bool(result.get("exact_membership",False)),
        "alpha_is_model_certificate":False,
        "true_positive":tp,"false_positive":fp,"false_negative":fn,"true_negative":tn,
        "tp":tp,"fp":fp,"fn":fn,"tn":tn,"true_set_size":int(gold.sum()),
        "set_size":int(selected.sum()),"returned_fraction":float(selected.mean()),
        "precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
        "jaccard":tp/max(1,tp+fp+fn),"symmetric_difference":(fp+fn)/max(1,int(gold.sum())),
        "optimum_utility":optimum,"power_lower":power_range[0],"power_upper":power_range[1]}
    prior_w=np.full(d,1./d);prior_p=np.full(d,np.mean(power_range))
    prior_w_error=prior_w-true_w;prior_p_error=prior_p-true_p
    prior_w_l1=float(abs(prior_w_error).sum());prior_p_rmse=float(np.sqrt(np.mean(prior_p_error**2)))
    metrics.update(prior_weight_l1=prior_w_l1,prior_weight_rmse=float(np.sqrt(np.mean(prior_w_error**2))),
        prior_power_mae=float(np.mean(abs(prior_p_error))),prior_power_rmse=prior_p_rmse,
        prior_description="Uniform simplex weights and midpoint of the same user-elicited range")
    estimate_w=result.get("weights_estimate")
    estimate_p=result.get("powers_estimate")
    grid_parameters=_grid_parameters(result,d,power_range)
    diagnostic=result.get("diagnostic_weights")
    if estimate_w is None and diagnostic is not None:
        estimate_w=diagnostic;weight_scope="baseline_grid_mass_diagnostic"
    else:weight_scope="joint_attribute_weight_estimate"
    if estimate_w is None and grid_parameters is not None:
        estimate_w=grid_parameters[0].sum(axis=1);weight_scope="baseline_grid_mass_diagnostic"
    if estimate_w is not None:
        estimate_w=_weights(estimate_w,d,"estimated weights")
        if grid_parameters is not None and not np.allclose(estimate_w,grid_parameters[0].sum(axis=1),rtol=0.,atol=1e-8):
            raise ValueError("Baseline diagnostic weights disagree with its grid coefficients")
        error=estimate_w-true_w
        w_l1=float(abs(error).sum());w_rmse=float(np.sqrt(np.mean(error**2)))
        metrics.update(weight_l1=w_l1,weight_rmse=w_rmse,
            weight_relative_l2=float(np.linalg.norm(error)/max(np.linalg.norm(true_w),1e-15)),
            coefficient_l1=w_l1,coefficient_rmse=w_rmse,coefficient_parameterization="attribute weights, not power-atom coefficients",
            weight_estimate_scope=weight_scope,weight_l1_improved=w_l1<prior_w_l1-1e-12,
            weight_l1_gain=prior_w_l1-w_l1,weights_changed_from_prior_l1=float(abs(estimate_w-prior_w).sum()))
    else:
        metrics.update(weight_l1=None,weight_rmse=None,weight_relative_l2=None,
            coefficient_l1=None,coefficient_rmse=None,weight_estimate_scope="unavailable",weight_l1_improved=None)
    metrics.update(power_estimate_available=estimate_p is not None,power_mae=None,power_rmse=None,
        power_max_error=None,power_log_rmse=None,power_range_normalized_rmse=None,
        power_rmse_improved=None,power_rmse_gain=None,powers_changed_from_prior_rmse=None,
        joint_parameter_error=None,prior_joint_parameter_error=None,joint_parameter_improved=None,
        both_parameter_errors_improved=None)
    if estimate_p is not None:
        if estimate_w is None:raise ValueError("A continuous utility estimate requires weights together with powers")
        estimate_p=_powers(estimate_p,d,power_range,"estimated powers")
        error=estimate_p-true_p;p_rmse=float(np.sqrt(np.mean(error**2)))
        width=power_range[1]-power_range[0]
        normalized=p_rmse/width if width>0 else 0.
        prior_normalized=prior_p_rmse/width if width>0 else 0.
        joint=float(metrics["weight_l1"]+normalized)
        prior_joint=prior_w_l1+prior_normalized
        metrics.update(power_mae=float(abs(error).mean()),power_rmse=p_rmse,
            power_max_error=float(abs(error).max()),power_log_rmse=float(np.sqrt(np.mean((np.log(estimate_p)-np.log(true_p))**2))),
            power_range_normalized_rmse=normalized,power_rmse_improved=p_rmse<prior_p_rmse-1e-12,
            power_rmse_gain=prior_p_rmse-p_rmse,powers_changed_from_prior_rmse=float(np.sqrt(np.mean((estimate_p-prior_p)**2))),
            joint_parameter_error=joint,prior_joint_parameter_error=prior_joint,
            joint_parameter_improved=joint<prior_joint-1e-12,
            both_parameter_errors_improved=bool(metrics["weight_l1_improved"] and p_rmse<prior_p_rmse-1e-12))
        predictor=lambda values:joint_scores(values,estimate_w,estimate_p,batch_rows)
    elif grid_parameters is not None:
        predictor=lambda values:_grid_scores(values,grid_parameters,batch_rows)
        metrics["power_estimate_scope"]="not_defined_for_finite_atom_mixture; no fabricated argmax power"
    else:predictor=None
    if predictor is None:
        metrics.update(point_regret=None,point_tuple=None,catalog_utility_rmse=None,
            heldout_utility_rmse=None,heldout_utility_nrmse=None,heldout_preference_accuracy=None,
            marginal_curve_rmse=None,relative_marginal_curve_l2=None)
        return metrics
    # These are input-value probes for EVALUATION, not candidate exponent
    # values. Compare actual weighted marginals w_i*z**p_i directly; a zero
    # estimated attribute mass remains a zero marginal, never an invented
    # normalized shape. Relative Frobenius error stays informative at large d.
    probes=np.linspace(0.,1.,33,dtype=float)
    true_curves=true_w[:,None]*np.power(probes[None,:],true_p[:,None])
    prior_curves=prior_w[:,None]*np.power(probes[None,:],prior_p[:,None])
    if estimate_p is not None:
        estimated_curves=estimate_w[:,None]*np.power(probes[None,:],estimate_p[:,None])
    else:
        theta,power_grid=grid_parameters
        estimated_curves=theta @ np.power(probes[None,:],power_grid[:,None])
    curve_error=estimated_curves-true_curves
    prior_curve_error=prior_curves-true_curves
    truth_norm=max(float(np.linalg.norm(true_curves)),1e-15)
    curve_rmse=float(np.sqrt(np.mean(curve_error**2)))
    prior_curve_rmse=float(np.sqrt(np.mean(prior_curve_error**2)))
    metrics.update(marginal_curve_rmse=curve_rmse,
        relative_marginal_curve_l2=float(np.linalg.norm(curve_error)/truth_norm),
        prior_marginal_curve_rmse=prior_curve_rmse,
        prior_relative_marginal_curve_l2=float(np.linalg.norm(prior_curve_error)/truth_norm),
        marginal_curve_rmse_improved=curve_rmse<prior_curve_rmse-1e-12,
        marginal_curve_probe_count=len(probes),
        marginal_curve_probe_domain="33 evaluation-only input values z in [0,1]; not a power dictionary",
        marginal_curve_definition="weighted attribute curves w_i*z**p_i; baseline sum_k theta_i,k*z**grid_k")
    predicted=predictor(X)
    if result.get("point_scores") is not None:
        supplied=np.asarray(result["point_scores"],dtype=float)
        if supplied.shape!=(n,) or not np.isfinite(supplied).all() or not np.allclose(supplied,predicted,rtol=0.,atol=1e-8):
            raise ValueError("Saved point scores disagree with the reported learned utility")
    chosen=int(np.argmax(predicted))
    prior_catalog=joint_scores(X,prior_w,prior_p,batch_rows)
    catalog_accuracy,catalog_accuracy_details=_preference_accuracy(actual,predicted,return_details=True)
    metrics.update(point_tuple=chosen,point_regret=float((optimum-actual[chosen])/max(optimum,1e-15)),
        catalog_utility_rmse=float(np.sqrt(np.mean((predicted-actual)**2))),
        prior_catalog_utility_rmse=float(np.sqrt(np.mean((prior_catalog-actual)**2))),
        catalog_preference_accuracy=catalog_accuracy,
        catalog_preference_accuracy_scope=catalog_accuracy_details["scope"],
        catalog_preference_accuracy_pairs=catalog_accuracy_details["pairs_evaluated"],
        catalog_preference_accuracy_informative_pairs=catalog_accuracy_details["informative_pairs"],
        catalog_preference_accuracy_total_pairs=catalog_accuracy_details["total_pairs"],
        catalog_preference_accuracy_seed=catalog_accuracy_details["sampling_seed"])
    # Independent probes expose parameter/function errors even when a highly
    # correlated catalog makes many different utilities behaviorally similar.
    seed=int(getattr(catalog,"seed",0));rng=np.random.default_rng(np.random.SeedSequence([seed,80391]))
    heldout=rng.random((128,d))
    true_heldout=joint_scores(heldout,true_w,true_p,batch_rows)
    estimated_heldout=predictor(heldout);prior_heldout=joint_scores(heldout,prior_w,prior_p,batch_rows)
    rmse=float(np.sqrt(np.mean((estimated_heldout-true_heldout)**2)))
    prior_rmse=float(np.sqrt(np.mean((prior_heldout-true_heldout)**2)))
    heldout_accuracy,heldout_accuracy_details=_preference_accuracy(true_heldout,estimated_heldout,return_details=True)
    metrics.update(heldout_utility_rmse=rmse,
        heldout_utility_nrmse=rmse/max(float(np.ptp(true_heldout)),1e-12),
        heldout_preference_accuracy=heldout_accuracy,
        heldout_preference_accuracy_scope=heldout_accuracy_details["scope"],
        heldout_preference_accuracy_pairs=heldout_accuracy_details["pairs_evaluated"],
        prior_heldout_utility_rmse=prior_rmse,utility_rmse_improved=rmse<prior_rmse-1e-12,
        heldout_distribution="independent Uniform[0,1] probes, not the queried catalog",
        heldout_items=len(heldout))
    return metrics
