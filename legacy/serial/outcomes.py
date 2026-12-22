"""Paired summaries generated solely from verified decision ledgers."""
import csv, gzip, json, math, time, os
import numpy as np
import pandas as pd
from journal import atomic,restore,read,write
from measure import METHODS,BUDGETS,EPS,TOL,check

G=['protocol','dataset','city','truth','regime']
DETAIL=['input_mode','n','d']
ID=['case_id','profile_id','weight_id','seed','input_key']+G+DETAIL+['opening','trusted']
STAT=['precision','recall','f1','true_targets','missed_targets','returned','returned_fraction','regret','top1_exact','top1_hit','heldout_rmse','heldout_pair_rmse','weight_l1','weight_rmse','power_rmse','power_mae','prior_power_rmse','online_seconds','point_converged','ensemble_nonconverged','conditional_violation']
REPORT_NAMES=['A_vs15','A_equal_turns','A_equal_AB','B_model_pairs','B_models','certifier_pairs','C_runtime_pairs','C_runtime_summary']

def csvout(d,name,df):
    atomic(d/(name+'.csv'),df.to_csv(index=False,na_rep='').encode())

def c_pair(s,c):
    a,b=c['qwen'],c['bypass']
    x,y=a['snapshots']['15'],b['snapshots']['15']
    result={**s,'epoch':a['epoch'],'order':c['order'],'input_key':c['input_key']}
    check(a['epoch']==b['epoch'],'Mixed C epochs')
    for key,pair,cut in [('qwen',a,x),('bypass',b,y)]:
        d=pair['diagnostics']
        sts=d['stage_times']
        result.update({key+'_'+name:v for name,v in dict(
            seconds=cut['rows'][0]['online_seconds'],opening_s=sts['preference_parsing_seconds'],
            native_s=d['native_seconds'],summary_s=sts['summary_seconds'],
            opening_calls=d['opening_generation_calls'],summary_calls=d['summary_generation_calls'],
            input_tokens=d['model_usage']['input_tokens'],output_tokens=d['model_usage']['output_tokens'],
            applied=sum(d['applied_preferences'].values()),skipped=d['opening_bypassed'],
            model_status=d['model_status'],summary_backend=d['summary_backend']).items()})
    # Only compare evaluated alpha on the same covered point output.
    left,right=x['rows'][0],y['rows'][0]
    check(left['output']==right['output']=='point','Unexpected runtime endpoint')
    result['joint']=bool(left['coverage_valid'] and right['coverage_valid'])
    for tag,pt in [('qwen',left),('bypass',right)]:
        for field in ('precision','recall','returned','missed_targets','coverage_valid','regret'):
            result[tag+'_'+field]=pt[field]
        result[tag+'_alpha']=pt['alpha'] if result['joint'] else None
    err=float(np.max(np.abs(np.asarray(x['snapshot']['scores'])-np.asarray(y['snapshot']['scores']))))
    result.update(max_abs_error=err,scores_match=err<=1e-10,trace_match=a['transcript']==b['transcript'],
                  top10_match=x['ranked10']==y['ranked10'],evidence_match=_evidence(a)==_evidence(b),
                  prompt_status=(result['bypass_skipped']==(s['opening']=='neutral')),
                  saved_s=result['qwen_seconds']-result['bypass_seconds'],
                  point_speed_ratio=result['qwen_seconds']/max(1e-12,result['bypass_seconds']))
    for out in ('point','empirical','outer','range_only_envelope','cuts_removed'):
        result[out+'_match']=(x['packed'][out]==y['packed'].get(out)) if out in x['packed'] else None
    result['decision_parity']=all(result[k] for k in ('scores_match','trace_match','top10_match','evidence_match','point_match','empirical_match','prompt_status')) and result['outer_match'] is not False
    return result

def _evidence(a):
    d=a['diagnostics'];p=d['parsed_preferences']
    return [d['applied_preferences'],p.get('constraints'),p.get('curvature')]

def collect(root,plan,identity):
    rows=[]; timing=[]; parity=[]; runtime=[]; pending=[]; trajectory=[]
    for s in plan:
        is_c=s.get('phase')=='C'
        folder=root/'raw'/s['case_id']
        key=None
        for label in (['C'] if is_c else METHODS):
            f=folder/(label+'.json.gz')
            status='complete' if f.is_file() else 'pending'
            fail=folder/(label+'.failure.json')
            if status=='pending' and fail.exists():status='failed'
            pending.append({**s,'method':label,'state':status,'error':read(fail)['error'] if status=='failed' else ''})
            if status!='complete':continue
            raw=restore(f,identity)
            if key is None:key=raw['input_key']
            check(key==raw['input_key'],'Attempted to pair different catalogs')
            if is_c:runtime.append(c_pair(s,raw))
            arms=[raw['qwen'],raw['bypass']] if is_c else [raw['arm']]
            for arm in arms:
                diag=arm['diagnostics']
                fields={**s,'input_key':key,'method':arm['method'],'backend':arm['backend'],'epoch':arm['epoch'],'phase':'C' if is_c else 'AB'}
                trajectory.append({**fields,'range_questions':int(arm['method']!='AMPLe'),'pair_count':len(arm['transcript']),
                    'runtime_all_prefixes_s':arm['trajectory_wall_s'],'native_15_s':diag['native_seconds'],
                    'model_calls':diag.get('model_usage',{}).get('generation_calls',0),
                    'summary_s':diag.get('stage_times',{}).get('summary_seconds',0),
                    'applied_judgments':sum(diag.get('applied_preferences',{}).values()),
                    'model_status':diag.get('model_status'),'wording_fallbacks':diag.get('wording_fallback_count'),
                    'graph':json.dumps(diag.get('graph'),sort_keys=True)[:850]})
                for k,snap in arm['snapshots'].items():
                    vals=snap['snapshot']
                    timing.append({**fields,'turns':int(k),**vals.get('stage_times',{}),
                        **{n:t for n,t in vals.items() if n.endswith('_seconds') or n=='answer_seconds_excluded'}})
                    if snap['archive']:parity.append({**fields,'turns':int(k),**snap['archive']})
                    rows.extend({**fields,**row} for row in snap['rows'])
    return tuple(pd.DataFrame(r) for r in (rows,timing,parity,runtime,pending,trajectory))

def pair_tables(d):
    """Pair by immutable case and output, with references fixed before seeing coverage."""
    main=d[d.output.isin(['point','top10','empirical'])]
    q=main[main.method=='IQ-Full'].copy()
    pieces=[]
    def add(left,right,kind):
        if left.empty or right.empty:return
        keys=['case_id','input_key']
        if kind!='certifier':keys+=['output']
        extra=['epoch','comparisons','charged_turns','coverage_valid','alpha','set_sha256',*STAT]
        a=left[ID+['output']+extra].rename(columns={k:'iq_'+k for k in extra})
        b=right[keys+['method']+extra].rename(columns={**{k:'ref_'+k for k in extra},'method':'ref'})
        a['target_turns']=15 if kind=='vs15' else a.iq_comparisons if kind=='equal_AB' else a.iq_charged_turns
        w=a.merge(b,left_on=keys+['target_turns'],right_on=keys+['ref_charged_turns'],how='inner',validate='many_to_one')
        w=w.rename(columns={'iq_charged_turns':'iq_turns','ref_charged_turns':'ref_turns'}).drop(columns='target_turns')
        w['view']=kind
        w['same_epoch']=w.iq_epoch==w.ref_epoch
        w['joint']=w.iq_coverage_valid & w.ref_coverage_valid
        for arm in ['iq','ref']:
            w.loc[~w.joint,arm+'_alpha']=np.nan
            w.loc[~w.same_epoch,arm+'_online_seconds']=np.nan
        check((w.iq_alpha.notna()==w.joint).all() and (w.ref_alpha.notna()==w.joint).all(),'Invalid joint alpha')
        delta=w.iq_alpha-w.ref_alpha
        for k,v in [('lower',delta< -TOL),('tied',delta.abs()<=TOL),('higher',delta>TOL)]:w[k]=v
        w['alpha_delta']=delta
        w['no_worse']=w.joint & (delta<=TOL) & (w.iq_precision>=w.ref_precision-TOL) & (w.iq_recall>=w.ref_recall-TOL)
        for name in ('precision','recall','returned','regret','heldout_rmse','online_seconds'):
            w[name+'_delta']=w['iq_'+name]-w['ref_'+name]
        w['charged_saving']=w.ref_turns-w.iq_turns
        w['charged_saving_pct']=100*w.charged_saving/w.ref_turns
        if kind=='certifier':
            w['ref_effective_responses']=w['ref'].map({'return_all':0,'range_only_envelope':1}).fillna(w.ref_turns).astype(int)
            w['charged_saving']=w['charged_saving_pct']=np.nan
        pieces.append(w)
    amp=main[main.method=='AMPLe']
    orig=q[q.protocol!='stress']
    for kind in ('vs15','equal_turns','equal_AB'):add(orig,amp,kind)
    for method in ['AMPLe','IQ-Shared','IQ-Linear']:add(q,main[main.method==method],'models')
    for out in ['cuts_removed','range_only_envelope','return_all']:
        add(d[d.output=='outer'],d[d.output==out].assign(method=out),'certifier')
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()

def summarize(pair,detail=False):
    if pair.empty:return pd.DataFrame()
    keys=G+(DETAIL if detail else [])+['output','iq_turns','ref','ref_turns','view']
    stats=dict(eligible=('case_id','size'),profiles=('profile_id','nunique'),weight_blocks=('weight_id','nunique'),
               same_epoch_pairs=('same_epoch','sum'),joint=('joint','sum'),joint_no_worse=('no_worse','sum'),iq_lower=('lower','sum'),
               tied=('tied','sum'),iq_higher=('higher','sum'),mean_paired_alpha_delta=('alpha_delta','mean'),
               charged_saving_pct=('charged_saving_pct','mean'))
    for tag in ['iq','ref']:
        stats[tag+'_full']=(tag+'_coverage_valid','sum')
        stats[tag+'_misses']=(tag+'_missed_targets','sum')
        for m in ['comparisons','precision','recall','f1','returned','true_targets','returned_fraction','alpha',
                  'regret','top1_hit','online_seconds','heldout_rmse','power_rmse','weight_l1']:
            title={'online_seconds':'seconds','returned_fraction':'fraction'}.get(m,m)
            stats[tag+'_'+title]=(tag+'_'+m,'mean')
    t=pair.groupby(keys,dropna=False).agg(**stats).reset_index()
    check((t.joint==t.iq_lower+t.tied+t.iq_higher).all(),"Broken joint denominators")
    return t

def model_summary(data):
    keys=G+['output','method','charged_turns']
    dd=data[data.output.isin(['point','top10','empirical'])]
    return dd.groupby(keys,dropna=False).agg(cases=('case_id','size'),full=('coverage_valid','sum'),
         misses=('missed_targets','sum'),profiles=('profile_id','nunique'),**{m:(m,'mean') for m in STAT}).reset_index()

def build(root,manifest,charts=True):
    from pathlib import Path
    root=Path(root); folder=root/'report';folder.mkdir(parents=True,exist_ok=True)
    rows,times,parity,c,status,trajectory=collect(root,manifest['cases']+manifest['c_cases'],manifest['identity'])
    for name,df in [('all_outputs',rows),('stage_times',times),('archive_parity',parity),
                    ('C_runtime_pairs',c),('completion',status),('trajectories',trajectory)]:
        csvout(folder,name,df.drop(columns=['alpha'],errors='ignore') if name=='all_outputs' else df)
    a=b=cc=summary=pd.DataFrame()
    if not rows.empty:
        d=rows[rows.phase=='AB'].copy()
        for col in STAT+['alpha']:d[col]=pd.to_numeric(d[col],errors='coerce')
        if not d.empty:
            b=model_summary(d)
            diag=d[d.output=='point'].copy()
            diag['target_changed']=diag.target_changed.astype('int64')
            diag['any_changed_answer']=diag.changed_answers>0
            diag['any_strict_reversal']=diag.strict_reversals>0
            signal=diag.groupby(G+['method','charged_turns'],dropna=False).agg(
                cases=('case_id','size'),target_changes=('target_changed','sum'),
                mean_target_jaccard=('target_jaccard','mean'),cases_with_changed_reply=('any_changed_answer','sum'),
                cases_with_reversal=('any_strict_reversal','sum'),mean_reversals=('strict_reversals','mean')).reset_index()
            csvout(folder,'B_curvature_signal',signal)
            pairs=pair_tables(d)
            if not pairs.empty:
                summary=summarize(pairs)
                csvout(folder,'paired_cases',pairs)
                csvout(folder,'by_input_and_size',summarize(pairs,True))
                for view,name in [('vs15','A_vs15'),('equal_turns','A_equal_turns'),('equal_AB','A_equal_AB'),
                                  ('models','B_model_pairs'),('certifier','certifier_pairs')]:
                    sub=summary[summary.view==view].copy()
                    if view=='vs15':
                        a=sub
                        primary=a[(a.output=='point')&a.iq_turns.isin([5,8,10,12])]
                        csvout(folder,'START_HERE',primary)
                    csvout(folder,name,sub)
        csvout(folder,'B_models',b)
        csvout(folder,'conditional_controls',d[~d.output.isin(['point','top10','empirical'])].drop(columns=['alpha']))
    if not c.empty:
        cc=c.groupby(G+['opening'],dropna=False).agg(pairs=('case_id','size'),parity=('decision_parity','sum'),
          joint=('joint','sum'),baseline_precision=('qwen_precision','mean'),bypass_precision=('bypass_precision','mean'),
          baseline_recall=('qwen_recall','mean'),bypass_recall=('bypass_recall','mean'),
          baseline_alpha=('qwen_alpha','mean'),bypass_alpha=('bypass_alpha','mean'),
          skipped=('bypass_skipped','sum'),baseline_mean_s=('qwen_seconds','mean'),bypass_mean_s=('bypass_seconds','mean'),
          median_saved_s=('saved_s','median'),max_score_error=('max_abs_error','max'),mean_baseline_calls=('qwen_opening_calls','mean'),
          mean_bypass_calls=('bypass_opening_calls','mean'),baseline_summary_s=('qwen_summary_s','mean'),
          bypass_summary_s=('bypass_summary_s','mean')).reset_index()
    csvout(folder,'C_runtime_summary',cc)
    violations=int(rows.conditional_violation.sum()) if len(rows) else 0
    diffs=int((parity.archive_match==False).sum()) if len(parity) else 0
    counts=dict(planned_checkpoints=len(status),completed=int((status.state=='complete').sum()),
        failed=int((status.state=='failed').sum()),pending=int((status.state=='pending').sum()),
        archived_endpoint_checks=len(parity),archive_differences=diffs,conditional_violations=violations,
        runtime_pairs=len(c),runtime_mismatches=int((~c.decision_parity).sum()) if len(c) else 0)
    counts['complete']=counts['completed']==len(status)
    write(folder/'status.json',counts)
    if charts and (not a.empty or not b.empty or not c.empty):
        import figures
        figures.plot(folder,a,b,c)
    print('Verified report:',counts,flush=True)
    return counts
