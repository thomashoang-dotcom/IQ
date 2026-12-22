"""Joint weight and continuous-power inference from observable feedback.

Utility is U(x)=sum_i w_i*x_i**p_i. Weights are normalized, and powers are
continuous inside a user-elicited interval; no finite power dictionary exists.
The point estimate is a regularized likelihood fit. The randomized-prior,
Bayesian-bootstrap ensemble is an acquisition approximation, NOT a calibrated
posterior, exact feasible region, or membership certificate. Preference-only
data do not in general identify arbitrary individual parameters uniquely.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

LEARNER_REVISION = "hierarchical-dimension-consistent-prior-v2"


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _row(value, d, name="record"):
    array = np.asarray(value, dtype=float)
    if array.shape != (d,) or not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
        raise ValueError(f"{name} must contain {d} finite normalized values in [0,1]")
    return array.copy()


def _logs(values):
    result = np.zeros_like(values, dtype=float)
    np.log(values, out=result, where=values > 0)
    return result


class JointUtilityLearner:
    """Full raw-dimension learner with two separately trainable parameter sets.

    ``power_range`` is REQUIRED observed range feedback, never a hidden user's
    exact powers. A degenerate interval is permitted only with the explicit
    ``allow_known_power`` ablation. Sigmoid coordinates keep every point and
    ensemble member inside that interval. The numerical +/-20 power-logit
    guard is recorded and does not create candidate exponent values.

    Priors may contain ``weights`` and ``powers`` vectors plus positive
    ``weight_logit_std``, ``power_logit_std`` and ``power_global_std``. These must be population or
    stated-preference priors, not hidden evaluation labels. Defaults are uniform
    weights and the midpoint of the elicited interval. Comparisons contribute a
    tempered logistic sign loss even when the current sign is right; strongly
    separated comparisons can correctly have negligible gradient. The defaults
    were calibrated on independent synthetic users, not evaluation seeds.
    """

    learner_revision = LEARNER_REVISION

    def __init__(self, d, power_range, *, seed=42, ensemble_size=8, prior=None,
                 fit_steps=80, ensemble_steps=12, temperature=100.,
                 regularization=.1, semantic_strength=.25,
                 allow_known_power=False, ensemble_workers=1):
        self.d = _integer(d, "d")
        self.ensemble_size = _integer(ensemble_size, "ensemble_size")
        self.ensemble_workers = _integer(ensemble_workers, "ensemble_workers")
        self.fit_steps = _integer(fit_steps, "fit_steps")
        self.ensemble_steps = _integer(ensemble_steps, "ensemble_steps")
        self.seed = _integer(seed, "seed", 0)
        values = np.asarray(power_range, dtype=float)
        if (values.shape != (2,) or not np.isfinite(values).all() or values[0] <= 0
                or values[1] < values[0] or (values[1] == values[0] and not allow_known_power)):
            raise ValueError("power_range must be an elicited positive continuous interval lo < hi; equal bounds require the explicit known-power ablation")
        self.power_range = tuple(map(float, values))
        self.known_power_ablation = bool(values[1] == values[0])
        for value, name, strict in ((temperature,"temperature",True),
                                   (regularization,"regularization",False),
                                   (semantic_strength,"semantic_strength",False)):
            if not np.isfinite(value) or value < 0 or (strict and value == 0):
                raise ValueError(f"{name} must be finite and {'positive' if strict else 'nonnegative'}")
        self.temperature = float(temperature)
        self.regularization = float(regularization)
        self.semantic_strength = float(semantic_strength)
        prior = {} if prior is None else dict(prior)
        unknown = set(prior)-{"weights","powers","weight_logit_std","power_logit_std","power_global_std"}
        if unknown:
            raise ValueError("Unknown prior fields: "+", ".join(sorted(unknown)))
        w = np.asarray(prior.get("weights", np.full(self.d,1/self.d)), dtype=float)
        p = np.asarray(prior.get("powers", np.full(self.d,values.mean())), dtype=float)
        if (w.shape != (self.d,) or not np.isfinite(w).all() or np.any(w <= 0)
                or not np.isclose(w.sum(),1.,rtol=1e-8,atol=1e-10)):
            raise ValueError("Prior weights must be a strictly positive normalized d-vector")
        if (p.shape != (self.d,) or not np.isfinite(p).all()
                or np.any(p < values[0]) or np.any(p > values[1])):
            raise ValueError("Prior powers must be a d-vector inside the observed range")
        self.prior_scales = np.asarray([prior.get("weight_logit_std",1.),prior.get("power_logit_std",1.)],dtype=float)
        if not np.isfinite(self.prior_scales).all() or np.any(self.prior_scales <= 0):
            raise ValueError("Prior logit standard deviations must be positive")
        self.power_global_std=float(prior.get("power_global_std",1.))
        if not np.isfinite(self.power_global_std) or self.power_global_std <= 0:
            raise ValueError("Prior global power-logit standard deviation must be positive")
        z = np.log(w); z -= z.mean()
        if self.known_power_ablation:
            r = np.zeros(self.d)
        else:
            fraction = np.clip((p-values[0])/(values[1]-values[0]),expit(-20.),expit(20.))
            r = np.log(fraction)-np.log1p(-fraction)
        self._prior = np.r_[z,r]
        self._params = self._prior.copy()
        self.rng = np.random.default_rng(self.seed)
        perturbation = self.rng.normal(size=(self.ensemble_size,2,self.d))*self.prior_scales[None,:,None]
        perturbation[:,0] -= perturbation[:,0].mean(axis=1,keepdims=True)
        # Shared curvature uncertainty must not vanish like 1/sqrt(d). Every
        # individual power remains free, with centered raw-attribute deviations.
        perturbation[:,1] -= perturbation[:,1].mean(axis=1,keepdims=True)
        perturbation[:,1] += self.rng.normal(size=(self.ensemble_size,1))*self.power_global_std
        self._ensemble_priors = self._prior[None,:]+perturbation.reshape(self.ensemble_size,2*self.d)
        self._ensemble_priors[:,self.d:] = np.clip(self._ensemble_priors[:,self.d:],-20.,20.)
        self._ensemble_params = self._ensemble_priors.copy()
        self.observations = []
        self.mass_orders = []
        self.mass_ratios = []
        self.curvature_evidence = []
        self.last_fit = {"success":True,"method":"declared prior, before feedback",
                         "observations":0,"power_range":list(self.power_range)}
        self._publish()

    def _decode(self, params):
        params = np.asarray(params,dtype=float)
        if params.shape != (2*self.d,) or not np.isfinite(params).all():
            raise ValueError("Joint parameter vector must be finite and have length 2*d")
        w = softmax(params[:self.d])
        probability = expit(params[self.d:])
        lo,hi = self.power_range
        p = lo+(hi-lo)*probability
        derivative = (hi-lo)*probability*(1-probability)
        return w,p,derivative

    def _publish(self):
        self.weights,self.powers,_ = self._decode(self._params)
        decoded = [self._decode(params) for params in self._ensemble_params]
        self.particle_weights = np.asarray([item[0] for item in decoded])
        self.particle_powers = np.asarray([item[1] for item in decoded])
        self.estimate = np.r_[self.weights,self.powers]
        self.particles = np.concatenate([self.particle_weights,self.particle_powers],axis=1)

    @property
    def observation_count(self):
        return len(self.observations)

    def _index(self, index):
        if isinstance(index,(bool,np.bool_)) or int(index) != index or not 0 <= index < self.d:
            raise ValueError("Attribute index is outside the model")
        return int(index)

    def add_mass_order(self, more_idx, less_idx):
        more,less = self._index(more_idx),self._index(less_idx)
        if more == less:
            raise ValueError("Mass order requires different attributes")
        self.mass_orders.append((more,less))

    def add_mass_ratio(self, numerator, reference, lower, upper):
        i,j = self._index(numerator),self._index(reference)
        if (i == j or not np.isfinite([lower,upper]).all() or lower < 0
                or upper <= 0 or lower > upper):
            raise ValueError("Mass ratio requires different indices and finite 0 <= lower <= upper, upper > 0")
        self.mass_ratios.append((i,j,float(lower),float(upper)))

    def add_curvature_evidence(self, index, direction):
        index = self._index(index)
        names={"concave":-1,"diminishing":-1,"diminishing_returns":-1,
               "convex":1,"increasing":1,"increasing_returns":1}
        direction = names.get(direction,direction) if isinstance(direction,str) else direction
        if isinstance(direction,(bool,np.bool_)) or direction not in (-1,1):
            raise ValueError("Curvature direction must be concave/-1 or convex/+1")
        lo,hi = self.power_range
        if (direction == -1 and lo >= 1) or (direction == 1 and hi <= 1):
            raise ValueError("Curvature evidence contradicts the elicited power interval")
        self.curvature_evidence.append((index,int(direction)))

    def initialize_mass_feedback(self, order, ratio_lower=None, ratio_upper=None, reference=None):
        """Initialize from observable full-rank/bin feedback, not exact weights.

        Storage is O(d). Mid-bin ratios supply a warm start only; the original
        population prior remains unchanged. The subsequent fit remains a soft
        nonlinear likelihood adaptation rather than a certified IOD polytope.
        """
        order = np.asarray(order)
        if order.shape != (self.d,) or order.dtype.kind not in "iu" or set(order.tolist()) != set(range(self.d)):
            raise ValueError("Mass order must be a permutation of all attributes")
        reference = int(order[0]) if reference is None else self._index(reference)
        if (ratio_lower is None) != (ratio_upper is None):
            raise ValueError("Both ratio interval endpoints are required")
        if ratio_lower is not None:
            lower,upper = np.asarray(ratio_lower,dtype=float),np.asarray(ratio_upper,dtype=float)
            if (lower.shape != (self.d,) or upper.shape != (self.d,)
                    or not np.isfinite(lower).all() or not np.isfinite(upper).all()
                    or np.any(lower < 0) or np.any(upper <= 0) or np.any(lower > upper)):
                raise ValueError("Ratio endpoint vectors must be valid d-vectors")
        for more,less in zip(order[:-1],order[1:]):self.add_mass_order(int(more),int(less))
        if ratio_lower is not None:
            for i in range(self.d):
                if i != reference:self.add_mass_ratio(i,reference,float(lower[i]),float(upper[i]))
            midpoint=(lower+upper)/2;midpoint[reference]=1.
            z=np.log(np.maximum(midpoint,1e-12));z-=z.mean()
            self._params[:self.d]=z
            self._ensemble_params[:,:self.d]=z[None,:]+self._ensemble_priors[:,:self.d]-self._prior[:self.d]
            self._publish()
        self.last_fit={"success":True,"method":"observable mass feedback warm start; fit not yet called",
                       "observations":len(self.observations),"power_range":list(self.power_range)}
        return self

    def _data(self):
        if not self.observations:
            empty=np.empty((0,self.d));return empty,empty,np.empty(0)
        a=np.asarray([x[0] for x in self.observations]);b=np.asarray([x[1] for x in self.observations])
        choices=np.asarray([x[2] for x in self.observations],dtype=float)
        return a,b,choices

    def _objective(self, params, prior=None, observation_weights=None):
        """Return regularized negative log likelihood and exact analytic gradient."""
        w,p,dp=self._decode(params)
        a,b,choice=self._data();count=len(choice)
        gradient=np.zeros(2*self.d);loss=0.
        if count:
            fa=np.power(a,p[None,:]);fb=np.power(b,p[None,:]);difference=fa-fb
            gap=difference @ w;logits=self.temperature*gap;target=(choice+1.)/2
            ow=np.ones(count) if observation_weights is None else np.asarray(observation_weights,dtype=float)
            if ow.shape != (count,) or not np.isfinite(ow).all() or np.any(ow < 0) or ow.sum() <= 0:
                raise ValueError("Observation weights must be finite nonnegative, with positive sum")
            ow=ow/ow.sum()
            loss=float(ow @ (np.logaddexp(0.,logits)-target*logits))
            slope=ow*self.temperature*(expit(logits)-target)
            gradient[:self.d]=w*(difference.T @ slope-float(slope @ gap))
            gradient[self.d:]=w*dp*((fa*_logs(a)-fb*_logs(b)).T @ slope)
        z=np.asarray(params[:self.d]);r=np.asarray(params[self.d:])
        semantic_loss=0.;gz=np.zeros(self.d);gr=np.zeros(self.d)
        semantic_count=len(self.mass_orders)+len(self.mass_ratios)+len(self.curvature_evidence)
        if self.mass_orders:
            orders=np.asarray(self.mass_orders,dtype=int);more,less=orders.T
            gap=z[more]-z[less]
            semantic_loss+=float(np.logaddexp(0.,-gap).sum())
            s=-expit(-gap)
            np.add.at(gz,more,s);np.add.at(gz,less,-s)
        if self.mass_ratios:
            ratios=np.asarray(self.mass_ratios,dtype=float)
            first,second=ratios[:,:2].astype(int).T
            lower,upper=ratios[:,2:].T
            gap=z[first]-z[second]
            high=np.maximum(0.,gap-np.log(upper))
            log_lower=np.zeros_like(lower);np.log(lower,out=log_lower,where=lower>0)
            low=np.where(lower>0,np.maximum(0.,log_lower-gap),0.)
            semantic_loss+=float((high @ high+low @ low)/2)
            np.add.at(gz,first,high-low);np.add.at(gz,second,low-high)
        if self.curvature_evidence:
            evidence=np.asarray(self.curvature_evidence,dtype=int);indices,directions=evidence.T
            signed=directions*(p[indices]-1.)
            semantic_loss+=float(np.logaddexp(0.,-signed).sum())
            np.add.at(gr,indices,-directions*expit(-signed)*dp[indices])
        if semantic_count:
            # Each observed statement has fixed precision. Dividing by the
            # number of statements would discard IOD's additional elicitation.
            factor=self.semantic_strength
            loss+=factor*semantic_loss;gradient[:self.d]+=factor*gz;gradient[self.d:]+=factor*gr
        prior=self._prior if prior is None else np.asarray(prior,dtype=float)
        centered_z=z-z.mean();prior_z=prior[:self.d]-prior[:self.d].mean()
        dw=(centered_z-prior_z)/self.prior_scales[0]
        delta_r=r-prior[self.d:]
        global_r=float(delta_r.mean())
        centered_r=delta_r-global_r
        dr=centered_r/self.prior_scales[1]
        # Dimension-consistent Gaussian shrinkage: coordinate precision does
        # not weaken as raw d grows. A separately penalized global power mean
        # can still adapt from shared evidence; this is a prior, not a reduced
        # parameterization or a fixed truth grouping.
        factor=self.regularization
        loss+=float(factor*.5*(dw @ dw+dr @ dr+(global_r/self.power_global_std)**2))
        gradient[:self.d]+=factor*dw/self.prior_scales[0]
        gradient[self.d:]+=factor*(centered_r/self.prior_scales[1]**2
                                   +global_r/(self.d*self.power_global_std**2))
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise RuntimeError("Joint utility objective became nonfinite")
        return loss,gradient

    def _minimize(self, start, prior, observation_weights, steps):
        initial=self._objective(start,prior,observation_weights)[0]
        result=minimize(lambda value:self._objective(value,prior,observation_weights),start,
            jac=True,method="L-BFGS-B",bounds=[(None,None)]*self.d+[(-20.,20.)]*self.d,
            options={"maxiter":steps,"ftol":1e-11,"gtol":1e-8,"maxls":30,"maxcor":8})
        final,gradient=self._objective(result.x,prior,observation_weights)
        if (not np.isfinite(result.x).all() or not np.isfinite(result.fun)
                or not np.isfinite(final) or not np.isfinite(gradient).all()
                or final > initial+1e-7):
            raise RuntimeError("Joint optimization failed to produce a finite improving fit")
        improvement=float(initial-final)
        termination=("converged" if result.success else "iteration_or_evaluation_limit" if result.status==1
                     else "optimizer_stopped_without_convergence")
        return np.asarray(result.x),{"converged":bool(result.success),"iterations":int(result.nit),
            "message":str(result.message),"initial_objective":float(initial),"objective":float(final),
            "gradient_norm":float(np.linalg.norm(gradient)),"optimizer_status":int(result.status),
            "termination_reason":termination,"iteration_limit":int(steps),"finite":True,
            "nonincreasing_objective":bool(final<=initial+1e-7),"objective_improvement":improvement,
            "relative_objective_improvement":improvement/max(1.,abs(float(initial))),
            "made_objective_progress":bool(improvement>max(1e-12,1e-10*abs(float(initial))))}

    def _observable_fit_diagnostics(self, previous):
        """Observable feedback fit and prior movement, never hidden recovery labels."""
        prior_w,prior_p,_=self._decode(self._prior)
        delta_p=self.powers-previous[self.d:]
        diagnostics={"weight_l1_change":float(abs(self.weights-previous[:self.d]).sum()),
            "power_rmse_change":float(np.sqrt(np.mean(delta_p**2))),
            "global_power_mean_change":float(delta_p.mean()),
            "individual_power_residual_change_rmse":float(np.sqrt(np.mean((delta_p-delta_p.mean())**2))),
            "weight_l1_distance_from_declared_prior":float(abs(self.weights-prior_w).sum()),
            "power_rmse_distance_from_declared_prior":float(np.sqrt(np.mean((self.powers-prior_p)**2))),
            "full_raw_attribute_dimensions":self.d,"free_weight_coordinates":self.d,
            "free_continuous_power_coordinates":self.d,
            "scope":"Observable fitting/movement diagnostics; neither parameter recovery nor coverage evidence"}
        if not self.observations:
            diagnostics.update(feedback_log_loss_before=None,feedback_log_loss_after=None,
                newest_observation=None)
            return diagnostics
        a,b,choices=self._data()
        old_gap=(np.power(a,previous[self.d:])@previous[:self.d]
                 -np.power(b,previous[self.d:])@previous[:self.d])
        new_gap=self.predict(a)-self.predict(b)
        target=(choices+1.)/2
        old_logits=self.temperature*old_gap;new_logits=self.temperature*new_gap
        old_loss=np.logaddexp(0.,old_logits)-target*old_logits
        new_loss=np.logaddexp(0.,new_logits)-target*new_logits
        informative=choices!=0
        diagnostics.update(feedback_log_loss_before=float(old_loss.mean()),
            feedback_log_loss_after=float(new_loss.mean()),
            observed_preference_accuracy_before=float(np.mean(np.sign(old_gap[informative])==choices[informative])) if informative.any() else None,
            observed_preference_accuracy_after=float(np.mean(np.sign(new_gap[informative])==choices[informative])) if informative.any() else None,
            newest_observation={"choice":int(choices[-1]),"predicted_gap_before":float(old_gap[-1]),
                "predicted_gap_after":float(new_gap[-1]),"signed_margin_before":float(choices[-1]*old_gap[-1]),
                "signed_margin_after":float(choices[-1]*new_gap[-1]),
                "surrogate_log_loss_before":float(old_loss[-1]),"surrogate_log_loss_after":float(new_loss[-1])})
        return diagnostics

    def fit(self):
        previous=self.estimate.copy()
        previous_observations=int(self.last_fit.get("observations",0))
        try:
            from threadpoolctl import threadpool_limits
            context=threadpool_limits(limits=1,user_api="blas")
        except ImportError:context=nullcontext()
        with context:
            point,diagnostic=self._minimize(self._params,self._prior,None,self.fit_steps)
            # Draw the bootstrap stream before launching workers. Optimization
            # reads the current observations/priors without mutating them, and
            # each member owns its parameter vector. Scheduling cannot change
            # either RNG consumption or the published ensemble order.
            bootstraps=[self.rng.exponential(size=len(self.observations))
                        if self.observations else None for _ in self._ensemble_params]
            jobs=list(zip(self._ensemble_params,self._ensemble_priors,bootstraps))
            effective_workers=min(self.ensemble_workers,len(jobs))

            def fit_member(job):
                start,prior,bootstrap=job
                return self._minimize(start,prior,bootstrap,self.ensemble_steps)

            # BLAS is bounded once around the whole fit, rather than changing
            # its process-wide thread settings inside individual pool tasks.
            if effective_workers > 1:
                with ThreadPoolExecutor(max_workers=effective_workers,
                                        thread_name_prefix="joint-ensemble") as executor:
                    fitted=list(executor.map(fit_member,jobs))
            else:
                fitted=[fit_member(job) for job in jobs]
            ensemble,ensemble_diagnostics=zip(*fitted)
        self._params=point;self._ensemble_params=np.asarray(ensemble);self._publish()
        if self.observations:
            a,b,choices=self._data()
            gaps=self.predict(a)-self.predict(b)
            informative=choices!=0
            accuracy=float(np.mean(np.sign(gaps[informative])==choices[informative])) if informative.any() else None
        else:accuracy=None
        self.last_fit={"success":True,"method":"joint continuous-power regularized pairwise likelihood",
            "success_semantics":"Finite nonincreasing optimization accepted; not convergence, identifiability or recovery",
            "fit_status":"optimizer_converged" if diagnostic["converged"] else "finite_nonconverged_fit",
            "point_optimizer_converged":bool(diagnostic["converged"]),
            "finite_progress_validated":True,
            "weight_dimension":self.d,"power_dimension":self.d,"power_range":list(self.power_range),
            "power_parameterization":"elicited_range_sigmoid","finite_power_dictionary":False,
            "prior_revision":"hierarchical-dimension-consistent-prior-v2",
            "temperature":self.temperature,"regularization":self.regularization,
            "semantic_strength":self.semantic_strength,
            "feedback_likelihood":"tempered logistic sign surrogate; probabilities are not elicited user confidence",
            "prior_precision":"per-coordinate sum; no division by raw dimension",
            "power_prior":"learnable global mean plus full raw-attribute deviations",
            "power_global_std":self.power_global_std,
            "power_logit_numerical_guard":[-20.,20.],"known_power_ablation":self.known_power_ablation,
            "observations":len(self.observations),"semantic_evidence":len(self.mass_orders)+len(self.mass_ratios)+len(self.curvature_evidence),
            "observations_added_since_previous_fit":max(0,len(self.observations)-previous_observations),
            "point":diagnostic,"ensemble_nonconverged":sum(not x["converged"] for x in ensemble_diagnostics),
            "ensemble_workers_requested":self.ensemble_workers,"ensemble_workers_used":effective_workers,
            "weight_l1_change":float(abs(self.estimate[:self.d]-previous[:self.d]).sum()),
            "power_l2_change":float(np.linalg.norm(self.estimate[self.d:]-previous[self.d:])),
            "observed_preference_accuracy":accuracy,
            "learning_diagnostics":self._observable_fit_diagnostics(previous),
            "identifiability_note":"Finite sign replies generally do not identify arbitrary individual weights and powers; movement is not recovery",
            "ensemble_note":"randomized-prior Bayesian-bootstrap MAP fits; not calibrated posterior or certificate"}
        return self.estimate.copy()

    def observe(self, xa, xb, choice, *, fit=True):
        return self.observe_many([xa],[xb],[choice],fit=fit)

    def observe_many(self, xa, xb, choices, *, fit=True):
        a,b=np.asarray(xa,dtype=float),np.asarray(xb,dtype=float)
        y=np.asarray(choices)
        if a.ndim!=2 or a.shape[1]!=self.d or b.shape!=a.shape or y.shape!=(len(a),) or not len(a):
            raise ValueError("Paired observations must be matching (q,d) arrays and q choices")
        if (not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a<0) or np.any(a>1)
                or np.any(b<0) or np.any(b>1) or y.dtype.kind=="b" or not np.isin(y,[-1,0,1]).all()):
            raise ValueError("Observations must be normalized finite rows and choices -1,0,1")
        old=len(self.observations)
        state=(self._params.copy(),self._ensemble_params.copy(),copy.deepcopy(self.last_fit),copy.deepcopy(self.rng.bit_generator.state))
        try:
            self.observations.extend((aa.copy(),bb.copy(),int(c)) for aa,bb,c in zip(a,b,y))
            if fit:self.fit()
        except Exception:
            del self.observations[old:]
            self._params,self._ensemble_params,self.last_fit,rng_state=state
            self.rng.bit_generator.state=rng_state;self._publish()
            raise
        return self.estimate.copy()

    def predict(self, X, batch_rows=256):
        return self._predict(X,self.weights[None,:],self.powers[None,:],batch_rows)[0]

    def predict_particles(self, X, batch_rows=256):
        return self._predict(X,self.particle_weights,self.particle_powers,batch_rows)

    def _predict(self, X, weights, powers, batch_rows):
        batch_rows=_integer(batch_rows,"batch_rows")
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.d:
            raise ValueError("Prediction records must have shape (n,d)")
        out=np.empty((len(weights),len(X)))
        for start in range(0,len(X),batch_rows):
            block=X[start:start+batch_rows]
            if not np.isfinite(block).all() or np.any(block<0) or np.any(block>1):
                raise ValueError("Prediction records must be finite normalized values in [0,1]")
            for i,(w,p) in enumerate(zip(weights,powers)):
                out[i,start:start+len(block)]=np.power(block,p[None,:]) @ w
        return out

    def uncertainty(self):
        return np.r_[self.particle_weights.std(axis=0),self.particle_powers.std(axis=0)]

    def mass_uncertainty(self):
        return self.particle_weights.std(axis=0)

    def power_uncertainty(self):
        return self.particle_powers.std(axis=0)
