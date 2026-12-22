"""Evaluate already frozen decisions. No oracle is passed to an acquisition policy."""
import hashlib, json, base64
from pathlib import Path
from time import perf_counter
from functools import lru_cache
import numpy as np
from rental_runner import evaluate_membership, membership_mask, near_optimal, derived_seed, score_digest
from v4_rental_reporting import submit_point
from utility_compare.joint_data import score_values
import catalogs, ample_engine, iq_engine, archive_check

EPS = .05
TOL = 1e-12
BUDGETS = (5,8,10,12,15)
POLICY = Path(__file__).resolve().with_name("iq_policy.json")
POLICY_SHA = "fc1d3b238f4b2b3db404417cd4cbf1ab2a54bc5b5db08e7729aa16946f53b6b2"
METHODS = ("IQ-Full","AMPLe","IQ-Linear","IQ-Shared")

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def input_key(p):
    # Every scoring session is paired within this exact observed/reference identity.
    key = [score_digest(v) for v in (p.catalog.X,p.oracle.gold_X,p.oracle.weights,p.oracle.powers,p.oracle.scores)]
    key += [list(map(str,p.catalog.ids)), list(p.catalog.names), p.opening.text, list(p.opening.schema),
            p.range_answer,sorted((k,int(v)) for k,v in p.seeds.items() if v is not None)]
    return hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()

def check_catalog(s,p):
    c,o = p.catalog,p.oracle
    check(c.X.shape == o.gold_X.shape == (s["n"],s["d"]), "Catalog shape mismatch")
    check(len(set(map(str,c.ids))) == s["n"], "Duplicate IDs")
    for a in [c.X,o.gold_X,o.powers,o.weights,o.scores]:
        check(np.all(np.isfinite(a)), "Nonfinite feature or oracle")
    check(np.all((0<=c.X)&(c.X<=1)) and np.all((0<=o.gold_X)&(o.gold_X<=1)), "Out of range features")
    check(np.all((o.powers>=.5)&(o.powers<=1.5)) and np.min(o.weights)>=0 and abs(o.weights.sum()-1)<=1e-10,"Invalid simulated user")
    if s['trusted']:
        check(np.array_equal(c.X,o.gold_X), "Trusted input differs from oracle features")
    check(np.allclose(score_values(o.gold_X,o.weights,o.powers),o.scores,atol=1e-10,rtol=0),"Oracle disagreement")
    if s['truth']=='linear':
        check(np.all(o.powers==1), "Wrong linear case")
    return input_key(p)

def frozen_inputs(s,p,key):
    return dict(case=s,key=key,ids=p.catalog.ids,names=p.catalog.names,features=p.catalog.X,
                reference_features=None if np.array_equal(p.catalog.X,p.oracle.gold_X) else p.oracle.gold_X,
                evaluator_only=dict(weights=p.oracle.weights,powers=p.oracle.powers,scores=p.oracle.scores),
                seeds=p.seeds,opening=vars(p.opening),range_answer=p.range_answer,
                metadata=p.metadata,setup_seconds=p.setup_seconds)

def masks_digest(indices):
    return hashlib.sha256(np.sort(np.asarray(indices,dtype='<i8')).tobytes()).hexdigest()

def packed_indices(indices,n):
    mask=membership_mask(indices,n)
    return base64.b64encode(np.packbits(mask,bitorder='little').tobytes()).decode('ascii')

def metrics(truth,selected):
    m=evaluate_membership(truth,selected,EPS)
    m['tp']=m['true_targets']-m['missed_targets']
    m['fp']=m['returned']-m['tp']
    m['recall']=m['tp']/m['true_targets']
    m['f1']=2*m['tp']/(m['true_targets']+m['returned'])
    m['top10_can_cover']=m['true_targets']<=10
    m['returned_all']=m['returned']==len(truth)
    m['excluded']=len(truth)-m['returned']
    return m

@lru_cache(maxsize=1)
def heldout():
    return catalogs.nyc_holdout()

def probes(s,p):
    # External sales are held back from all fitted models. Uniform probes are diagnostics.
    if s['dataset']=='nyc':
        x=heldout()
        label="NYC_2023"
    else:
        rng=np.random.default_rng(derived_seed('holdout-IQ5',s['city'],s['seed'],s['d']))
        x=rng.random((512,s['d']))
        label="uniform"
    return x, score_values(x,p.oracle.weights,p.oracle.powers),label

def learning(snap,p,probe):
    w,u=map(np.asarray,(snap["weights"],snap["powers"]))
    ow,op=p.oracle.weights,p.oracle.powers
    check(w.shape==ow.shape and u.shape==op.shape and w.min()>=-1e-12 and abs(w.sum()-1)<1e-8,"Non-simplex")
    check(np.all((.5<=u)&(u<=1.5)), "Fitted exponent beyond elicited interval")
    x,truth,label=probe
    resid=score_values(x,w,u)-truth
    fit=snap.get("fit") or {}
    return dict(weight_l1=float(abs(w-ow).sum()),weight_rmse=np.mean((w-ow)**2)**.5,
                power_mae=np.mean(abs(u-op)),power_rmse=np.mean((u-op)**2)**.5,
                prior_power_rmse=np.mean((1.-op)**2)**.5,
                heldout_rmse=np.mean(resid**2)**.5,heldout_pair_rmse=np.mean((resid[::2]-resid[1::2])**2)**.5,
                probe=label,probe_n=len(x),point_converged=fit.get('point_optimizer_converged'),
                ensemble_nonconverged=fit.get('ensemble_nonconverged'))

def curvature_signal(spec, p):
    # Evaluator only. The active policies cannot see counterfactual answers.
    gold=p.oracle.gold_X
    real=p.oracle.scores
    linear=score_values(gold,p.oracle.weights,np.ones(spec['d']))
    actual=near_optimal(real,EPS)
    counter=near_optimal(linear,EPS)
    if spec["truth"]=="linear":
        check(np.array_equal(actual,counter),"Wrong linear benchmark")
    def probe(log):
        tol=0. if spec['dataset']=='nyc' else 1e-12
        diff=np.array([linear[r['i']]-linear[r['j']] for r in log])
        delta=np.array([real[r['i']]-real[r['j']] for r in log])
        def sign(x):return np.where(np.abs(x)<=tol,0,np.sign(x))
        return dict(target_changed=bool(np.any(actual!=counter)),
                    target_jaccard=float(np.sum(actual&counter)/np.sum(actual|counter)),
                    changed_answers=int(np.sum(sign(diff)!=sign(delta))),
                    strict_reversals=int(np.sum(sign(diff)*sign(delta)<0)),
                    linear_targets=int(counter.sum()))
    return probe

def measure_outputs(spec,p,snap,method,k,ledger,probe):
    """Run each decoder on a frozen score vector and then use the evaluator."""
    n=spec['n']
    scores=np.asarray(snap['scores'])
    check(scores.shape==(n,) and np.isfinite(scores).all(),"Invalid score vector")
    check(np.allclose(scores,score_values(p.catalog.X,snap['weights'],snap['powers']),atol=1e-9,rtol=0),"Score/parameter mismatch")
    decisions=submit_point(scores,p.catalog.ids)
    pt,top=decisions['point_epsilon_set'][0],decisions['top10'][0]
    def extract(key):
        a=snap.get(key)
        return np.flatnonzero(membership_mask(a,n)).tolist() if a is not None else None
    emp=extract('empirical_selected')
    check(emp is not None and set(pt).issubset(set(emp)), "Point fit missing from empirical union")
    otc=extract('certified_selected')
    matched=float(snap["online_seconds"])
    check(np.isfinite(matched) and matched>=0, "Invalid clock")
    outputs={'point':(pt,matched+decisions['point_epsilon_set'][1],decisions['point_epsilon_set'][1]),
             'top10':(top,matched+decisions['top10'][1],decisions['top10'][1]),
             'empirical':(emp,matched+snap['empirical_seconds'],snap['empirical_seconds'])}
    if method=='IQ-Full':
        check((otc is not None)==bool(spec['trusted']),"Incorrect conditional certificate eligibility")
    if otc is not None:
        check(spec['trusted'] and method=="IQ-Full","Certificate attached to an ineligible case")
        base=matched+snap['empirical_seconds']  # native proof already computes the envelope
        for key,sel,extra in [('outer',otc,snap['certification_seconds']),
                              ('cuts_removed',extract('no_feedback_selected'),snap['no_feedback_seconds'])]:
            outputs[key]=(sel,base+extra,extra)
        outputs['range_only_envelope']=(extract('envelope_selected'),snap['envelope_seconds'],snap['envelope_seconds'])
        tick=perf_counter()
        ret=np.arange(n,dtype=np.int64)
        cost=perf_counter()-tick
        outputs['return_all']=(ret,cost,cost)
    t=p.oracle.scores
    opt=float(t.max())
    rec=top[0]
    topmatch=dict(top1_id=str(p.catalog.ids[rec]),top1_exact=t[rec]>=opt-TOL,
                  top1_hit=bool(near_optimal(t,EPS)[rec]),regret=(opt-t[rec])/opt if opt>0 else 0.)
    common=dict(charged_turns=k,comparisons=snap['comparisons'],range_questions=snap['range_questions'],
                ties=sum(a['answer']==0 for a in ledger),abstentions=0,clarifications=0,
                volunteered=p.opening.count,epsilon=EPS,**topmatch,**learning(snap,p,probe))
    rows=[]; packed={}
    for key,(ids,active,extra) in outputs.items():
        check(ids is not None,"Missing output")
        proof=(snap.get('certificate') if key=='outer' else snap.get('no_feedback_certificate') if key=='cuts_removed' else None) or {}
        v=dict(output=key,online_seconds=active,output_seconds=extra,**common,
               **metrics(t,ids),set_sha256=masks_digest(ids),
               cert_timeout=proof.get("time_exhausted"),cert_used_cuts=proof.get("uses_feedback"),
               cert_fallback=proof.get("certificate_fallback_reason"))
        v.update(effective_responses={'range_only_envelope':1,'return_all':0}.get(key,k))
        v["conditional_violation"]=key in ('outer','range_only_envelope','cuts_removed') and not v['coverage_valid']
        if key in ('range_only_envelope','return_all'):
            # These independent controls have no fitted scorer or recommendation.
            for name in (*topmatch, 'power_rmse','power_mae','weight_l1','weight_rmse','heldout_rmse','heldout_pair_rmse','point_converged','ensemble_nonconverged'):
                v[name]=None
        rows.append(v)
        packed[key]=packed_indices(ids,n)
    parity=None
    if (spec.get('phase')!='C' and spec['protocol'] in ('serial','nyc') and spec['opening']=='neutral'
            and ((method=='AMPLe' and k in (14,15)) or (method=='IQ-Full' and k==15))):
        parity=archive_check.compare(spec['case_id'],method,k,ledger,scores,top,pt,emp,otc)
    meta={key:v for key,v in snap.items() if not key.endswith('_selected')}
    return dict(rows=rows,snapshot=meta,packed=packed,ranked10=top,archive=parity)

def run_method(s,p,method,epoch,backend='template',model=None):
    feedback=p.oracle.new_feedback()
    seed=p.seeds['learner']
    start=perf_counter()
    if method=='AMPLe':
        raw=ample_engine.run_ample(p.catalog,feedback,seed=seed,epsilon=EPS)
        keys=ample_engine.CHECKPOINTS
    else:
        keys=BUDGETS if backend=='template' else (15,)
        raw=iq_engine.run_iq(p.catalog,feedback,checkpoint=POLICY,seed=seed,variant=method,
             opening_text=p.opening.text,opening_schema=p.opening.schema,range_answer=p.range_answer,
             trusted_features=s['trusted'],epsilon=EPS,backend=backend,model_name=model,budgets=keys,
             certify=(method=="IQ-Full"))
    elapsed=perf_counter()-start
    log=feedback.log
    check(tuple(sorted(raw['snapshots']))==keys, "Missing prefix")
    r=int(method!='AMPLe')
    check(len(log)==15-r and len(raw["history"])==len(log),"Incomplete or over-budget trajectory")
    for actual,trace in zip(log,raw['history'],strict=True):
        pair=trace['pair'] if 'pair' in trace else (trace['i'],trace['j'])
        check(tuple(pair)==(actual["i"],actual["j"]) and trace.get("choice",trace.get("answer"))==actual["answer"], "Mismatched history")
    done={}
    pr=probes(s,p)
    curvature=curvature_signal(s,p)
    for k in keys:
        snap=raw['snapshots'][k]
        check((snap['charged_turns'],snap['comparisons'],snap['range_questions'])==(k,k-r,r),"Incorrect budget")
        if method in ('AMPLe','IQ-Linear'):
            check(np.all(np.asarray(snap['powers'])==1), "Linear restriction violated")
        if method=='IQ-Shared':
            check(np.ptp(snap['powers'])<1e-12, "Shared exponent restriction violated")
        done[str(k)]=measure_outputs(s,p,snap,method,k,log[:k-r],pr)
        signal=curvature(log[:k-r])
        for row in done[str(k)]['rows']:
            if row['output']=='point':row.update(signal)
    return dict(method=method,backend=backend,epoch=epoch,seed=seed,trajectory_wall_s=elapsed,
                snapshots=done,transcript=log,history=raw['history'],diagnostics=raw['diagnostics'])
