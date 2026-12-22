"""Standalone and inline HTML scorecards for one native NYC results export."""
from collections import defaultdict
from html import escape
import hashlib
import math
import re
from statistics import mean

METHODS = ("IQ", "AMPLe", "EA", "AA")
ALL = (*METHODS, "IOD")
EMPTY = "—"
TOL = 1e-12
KINDS = ("interaction_cases", "recommendation_cases", "set_cases", "timing_cases", "paired_cases")
OUT = {
    "certified_outer": "Certified outer set", "empirical_set": "Empirical union",
    "point_set": "Point threshold", "top10": "Top-10", "no_feedback_outer": "IQ no-cut replay",
    "range_envelope": "IQ range envelope", "return_all": "Return all",
}
# title, output, comparison method, right output, checkpoint, protocol
PAIRS = [
    ("Top-10 · AMPLe-15", "top10", "AMPLe", "top10", "final", "equal_charged_turns"),
    ("Top-10 · EA", "top10", "EA", "top10", "final", "top10_adapter"),
    ("Top-10 · AA", "top10", "AA", "top10", "final", "top10_adapter"),
    ("Point · AMPLe-14", "point_set", "AMPLe", "point_set", "14", "equal_binary_count"),
    ("Point · AMPLe-15", "point_set", "AMPLe", "point_set", "final", "equal_charged_turns"),
    ("Empirical · AMPLe-15", "empirical_set", "AMPLe", "empirical_set", "final", "equal_charged_turns"),
    ("Outer · IOD", "certified_outer", "IOD", "certified_outer", "final", "outer_set"),
    *[(name, "certified_outer", "IQ", key, "final", "certifier_control") for key,name in
      [("no_feedback_outer","Outer · IQ no-cut replay"),("range_envelope","Outer · IQ range envelope"),("return_all","Outer · return all")]]
]
CLOCKS = [
    ("Full method call", "method_wall_s"), ("Warm to outer set", "online_outer_s"),
    ("Warm to point set", "online_point_s"), ("Warm to Top-10", "online_top10_s"),
    ("Native item inference", "online_recommendation_s"), ("Empirical output through union", "online_empirical_s"),
    ("Incremental empirical stage", "empirical_s"), ("IQ certification stage", "certification_s"),
    ("IQ no-cut replay stage", "no_feedback_control_s"), ("New offline training on this call", "offline_training_seconds_this_call"),
]

def _e(x):
    return escape(str(x), quote=True)

def _valid(x):
    if x is None: return False
    return str(x).strip().lower() not in ("", "nan", "<na>", "none", "null", "nat")

def _num(x):
    if not _valid(x): return None
    try: number=float(x)
    except (TypeError,ValueError): return None
    return number if math.isfinite(number) else None

def _flag(x):
    if x is True or str(x).strip().lower() in ("true","1","1.0"): return True
    if x is False or str(x).strip().lower() in ("false","0","0.0"): return False
    return None

def _f(x,d=3):
    v=_num(x)
    if v is None: return EMPTY
    return f"{v:,.{d}f}"

def _avg(rows,key,d=3,scale=1):
    vals=[_num(r.get(key)) for r in rows]
    vals=[v for v in vals if v is not None]
    return _f(mean(vals)*scale,d) if vals else EMPTY

def _count(rows,key):
    flags=[_flag(r.get(key)) for r in rows]
    flags=[s for s in flags if s is not None]
    return f"{sum(flags)}/{len(flags)}" if flags else EMPTY

def _total(rows,key):
    vals=[_num(r.get(key)) for r in rows]
    vals=[v for v in vals if v is not None]
    return _f(sum(vals),0) if vals else EMPTY

def _records(frame):
    if frame is None: return []
    if hasattr(frame,"to_dict"): return frame.to_dict(orient="records")
    return list(frame)

def execution_context(manifest, execution):
    """Identify clock semantics from the manifest; preserve unavailable fields."""
    cfg=manifest.get('config') or {}
    env=manifest.get('environment') or {}
    schedule=manifest.get('schedule') or {}
    invocation=execution.get('invocation') or {}
    hardware=str(manifest.get('hardware_scope') or '')
    mode=schedule.get('mode') or cfg.get('execution_mode')
    if not mode and 'serial' in hardware.lower(): mode='serial'
    if not mode and ('parallel' in hardware.lower() or 'concurrent' in hardware.lower()): mode='parallel'
    clock={
        'parallel':'shared-hardware concurrent wall time',
        'serial':'serial method wall time'
    }.get(mode,'unspecified scheduling scope')
    return dict(execution_mode=mode, clock_scope=clock, hardware_scope=hardware,
                max_workers=schedule.get('max_workers',cfg.get('max_workers',env.get('workers'))),
                numeric_threads_per_worker=schedule.get('numeric_threads_per_worker',env.get('numeric_threads')),
                process_start=schedule.get('process_start'), launch_id=manifest.get('launch_id'),
                invocation_elapsed_scope=invocation.get('elapsed_scope'), configured_iq_backend=cfg.get('iq_backend'),
                holdout_count=cfg.get('holdout_count'),
                invocation_id=invocation.get('id'), invocation_mode=invocation.get('mode'),
                invocation_outcome=invocation.get('outcome'), invocation_started_utc=invocation.get('started_utc'),
                invocation_ended_utc=invocation.get('ended_utc'), invocation_wall_s=invocation.get('elapsed_wall_s'),
                fresh_method_results=invocation.get('fresh_method_results'), reused_method_results=invocation.get('reused_method_results'),
                measured_intervals=invocation.get('measured_intervals'), peak_active_methods=invocation.get('peak_active_methods'))

def _run_details(tables,manifest,ctx):
    concurrent=ctx['execution_mode']=='parallel'
    pieces=[]
    if concurrent:
        pieces.append('<p class="sb-alert"><strong>Concurrent run on shared hardware.</strong> Method and endpoint times include scheduling and resource contention. '
                      'Use these observations to describe this launch. Isolated per-method latency and speedups require a separate serial comparison.</p>')
    elif ctx['execution_mode']=='serial':
        pieces.append('<p class="sb-note">This run used serial method scheduling. Endpoint comparisons use the common recorded boundaries.</p>')
    else:
        pieces.append('<p class="sb-note">The manifest does not specify whether method executions overlapped. Clock scope is unconfirmed.</p>')
    inv=[]
    for k,label in [('invocation_id','Invocation'),('invocation_mode','Mode'),('invocation_outcome','Outcome'),('invocation_started_utc','Started UTC'),
                    ('invocation_ended_utc','Ended UTC'),('invocation_wall_s','Elapsed wall seconds'),('invocation_elapsed_scope','Elapsed time boundary'),('fresh_method_results','New method results'),
                    ('reused_method_results','Reused method results'),('measured_intervals','Fresh intervals'),('peak_active_methods','Peak overlapping methods')]:
        if _valid(ctx[k]): inv.append((label,_f(ctx[k],3) if k=='invocation_wall_s' else ctx[k]))
    if inv:
        summary=[]
        for k,label in [('fresh_method_results','fresh'),('reused_method_results','reused'),('peak_active_methods','peak active')]:
            if _num(ctx[k]) is not None:summary.append(_f(ctx[k],0)+' '+label)
        if _num(ctx['invocation_wall_s']) is not None:summary.append(_f(ctx['invocation_wall_s'],2)+' s elapsed')
        if summary:pieces.append('<p><strong>Latest launch.</strong> '+_e(' · '.join(summary))+'.</p>')
        if _valid(ctx['invocation_elapsed_scope']):pieces.append('<p class="sb-note">Launch clock: '+_e(ctx['invocation_elapsed_scope'])+'</p>')
        pieces.append('<details><summary>Latest invocation and clock provenance</summary>'+_table('invocation',['Recorded field','Value'],inv)+'</details>')
    backends=_records(tables.get('case_status'))
    iq=[r for r in backends if r.get('method')=='IQ']
    modes=sorted({str(r['wording_mode']) for r in iq if _valid(r.get('wording_mode'))})
    receipts=sorted({str(r['iq_backend']) for r in iq if _valid(r.get('iq_backend'))})
    generations=[_num(r.get('model_generation_calls')) for r in iq]
    generations=[v for v in generations if v is not None]
    info=[]
    if receipts:info.append('recorded IQ backend '+', '.join(receipts))
    if modes:info.append('wording mode '+', '.join(modes))
    if generations:info.append(f'{_f(sum(generations),0)} recorded model generation calls across {len(generations)} IQ receipts')
    if info:pieces.append('<p class="sb-note">'+_e(' · '.join(info))+'.</p>')
    if _num(ctx['holdout_count'])==0:
        pieces.append('<p class="sb-note">This configuration reserves zero holdout parcels. Held-out utility and pair-gap errors are unavailable.</p>')
    else:
        measured=_records(tables.get('heldout_learning'))
        counts=sorted({_norm(r['heldout_n']) for r in measured if _num(r.get('heldout_n')) is not None and _num(r.get('heldout_n'))>0})
        sources=sorted({str(r['holdout_source']) for r in measured if _valid(r.get('holdout_source'))})
        if counts:
            qualifier='; source: '+', '.join(sources) if sources else ''
            pieces.append('<p class="sb-note">Held-out measurements use '+_e(', '.join(counts))+' parcels per recorded case'+_e(qualifier)+'.</p>')
    return ''.join(pieces)

def _table(tag,headers,rows,keys=None):
    """Cells are text; row-level HTML attributes never interpolate raw source markup."""
    out=[f'<div class="sb-scroll"><table data-table="{_e(tag)}"><thead><tr>']
    out.extend(f'<th scope="col">{_e(x)}</th>' for x in headers)
    out.append('</tr></thead><tbody>')
    for idx,row in enumerate(rows):
        attr=f' data-key="{_e(keys[idx])}"' if keys else ''
        out.append(f'<tr{attr}><th scope="row">{_e(row[0])}</th>')
        out.extend(f'<td>{_e(v)}</td>' for v in row[1:])
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)

def _filter(rows,**conds):
    return [r for r in rows if all(str(r.get(k))==str(v) for k,v in conds.items())]

def _present(rows):
    return [r for r in rows if r.get('status') in ('completed','partial')]

def _yes(x):
    return {True:'Yes',False:'No',None:EMPTY}[_flag(x)]

def _norm(x):
    v=_num(x)
    if v is not None and v.is_integer(): return str(int(v))
    return str(x).strip() if _valid(x) else ''

def _indexed(rows):
    by={}
    for r in rows:
        cid=r.get('case_id')
        if not _valid(cid): continue
        if cid in by: raise ValueError(f"Found repeated measurement for case {cid!r}")
        by[cid]=r
    return by

def _pair_rows(raw,spec):
    _,out,comp,right,ck,protocol=spec
    rows=[r for r in raw if r.get('iq_output')==out and r.get('comparator')==comp
          and r.get('comparator_output')==right and str(r.get('checkpoint'))==ck and r.get('protocol')==protocol]
    return list(_indexed(rows).values())

def _eligible(rows):
    return [r for r in rows if _flag(r.get('eligible')) is True]

def _joint(rows):
    return [r for r in _eligible(rows) if _flag(r.get('joint_coverage')) is True
            and _num(r.get('iq_alpha')) is not None and _num(r.get('comparator_alpha')) is not None]

def _common(raw):
    """Intersect the three official eligible Top-10 pair sets at the case level."""
    maps=[_indexed(_eligible(_pair_rows(raw,spec))) for spec in PAIRS[:3]]
    eligible=set.intersection(*(set(m) for m in maps))
    values=[[] for _ in METHODS]
    for cid in sorted(eligible):
        group=[m[cid] for m in maps]
        if not all(_joint([g]) for g in group): continue
        iq=[_num(g['iq_alpha']) for g in group]
        if max(iq)-min(iq)>TOL: raise ValueError(f"Conflicting IQ scores across comparisons for {cid}")
        for col,value in zip(values,[iq[0]]+[_num(g['comparator_alpha']) for g in group]): col.append(value)
    return len(eligible),len(values[0]),values

def _common_table(t,planned):
    rows=[];keys=[]
    effort=[_filter(t['interaction_cases'],method=m,checkpoint='final') for m in METHODS]
    rec=[_present(_filter(t['recommendation_cases'],method=m,checkpoint='final')) for m in METHODS]
    sets=[_present(_filter(t['set_cases'],method=m,checkpoint='final',output='top10')) for m in METHODS]
    def add(key,label,vals):
        rows.append([label,*vals]);keys.append(key)
    add('status','Completed / partial / failed',[
        ' / '.join(str(sum(r.get('status')==s for r in q)) for s in ('completed','partial','failed')) for q in effort])
    add('missing','Missing or unavailable / planned',[
        f"{len(planned-set(r['case_id'] for r in q if r.get('status') in ('completed','partial','failed')))}/{len(planned)}"
        for q in effort])
    add('exact','Exact first item / scored',[_count(g,'exact') for g in rec])
    add('near','Near-optimal first item / scored',[_count(g,'hit') for g in rec])
    add('regret','Mean relative first-item regret',[_avg(g,'relative_regret',5) for g in rec])
    for key,lab in [('charged_turns','Mean charged turns'),('comparisons','Mean A/B answers'),('range_responses','Mean range responses'),
                    ('initialization_responses','Mean initialization responses, including range'),('adaptive_comparisons','Mean adaptive comparisons'),
                    ('ties','Answer ties, total'),('abstentions','Abstentions, total'),('clarifications','Clarifications, total'),
                    ('opening_judgments','Volunteered judgments, total')]:
        operation=_total if key in ('ties','abstentions','clarifications','opening_judgments') else _avg
        vals=[operation(_present(g),key) if operation==_total else operation(_present(g),key,2) for g in effort]
        add(key,lab,vals)
    for key,lab,mode in [('returned','Top-10 size, mean','mean'),('returned_fraction','Top-10 share of catalog (%)','pct'),
                          ('precision','Top-10 precision (%)','pct'),('recall','Top-10 recall (%)','pct'),
                          ('full_coverage','Top-10 fully covered / scored','count'),('false_negatives','Missed target occurrences, total','sum'),
                          ('topk_can_cover','Target count ≤ 10 / scored','count')]:
        funcs={'mean':lambda g:_avg(g,key,1),'pct':lambda g:_avg(g,key,2,100),'count':lambda g:_count(g,key),'sum':lambda g:_total(g,key)}
        add(key,lab,[funcs[mode](g) for g in sets])
    eligible,joint,values=_common(t['paired_cases'])
    add('common_joint','Four-way Top-10 joint / eligible',[f"{joint}/{eligible}"]*4)
    add('common_alpha','Mean α on identical four-way subset',[_f(mean(v),5) if v else EMPTY for v in values])
    return _table('common',['Measurement',*METHODS],rows,keys)

def _paired_table(pairs,specs,tag):
    rows=[]
    for spec in specs:
        raw=_pair_rows(pairs,spec); eligible=_eligible(raw);joint=_joint(raw)
        order=[0,0,0]
        for r in joint:
            delta=float(r['iq_alpha'])-float(r['comparator_alpha'])
            order[1 if abs(delta)<=TOL else (0 if delta<0 else 2)]+=1
        def both(key,d=1,factor=1):
            return ' / '.join(_avg(eligible,side+'_'+key,d,factor) for side in ('iq','comparator'))
        own_cov=' / '.join(str(sum(_flag(r.get(side+'_full_coverage')) is True for r in eligible)) for side in ('iq','comparator')) if eligible else EMPTY
        alphas=' / '.join(_avg(joint,side+'_alpha',5) for side in ('iq','comparator')) if joint else EMPTY
        missed=' / '.join(_total(eligible,side+'_false_negatives') for side in ('iq','comparator')) if eligible else EMPTY
        rows.append([spec[0],len(eligible),sum(_flag(r.get('both_completed')) is False for r in eligible),
                     own_cov,f'{len(joint)}/{len(eligible)}',alphas,'/'.join(map(str,order)) if joint else EMPTY,
                     both('precision',2,100),both('recall',2,100),both('returned',1),
                     both('returned_fraction',2,100),missed])
    return _table(tag,['IQ vs comparator','Eligible','Incl. partial','Fully covered IQ / peer','Joint / eligible','Mean α IQ / peer',
        'IQ α lower/tie/higher','Precision (%)','Recall (%)','Mean rows','Returned (%)','Target misses'],rows)

def _timing_table(t):
    raw=_filter(t['timing_cases'],checkpoint='final')
    rows=[]
    for name,ep in CLOCKS:
        row=[name]
        for m in ALL:
            g=_filter(raw,method=m,endpoint=ep)
            # Keep one physical stage per canonical endpoint.
            _indexed(g)
            vs=[r for r in g if _num(r.get('seconds')) is not None]
            row.append(f"{_avg(vs,'seconds',5)} ({len(vs)})" if vs else EMPTY)
        rows.append(row)
    return _table('clocks',['Seconds (cases)',*ALL],rows)

def _matched_clocks(pairs):
    rows=[]
    for spec in [PAIRS[0],PAIRS[1],PAIRS[2],PAIRS[3],PAIRS[4],PAIRS[5],PAIRS[6]]:
        group=_eligible(_pair_rows(pairs,spec))
        valid=[r for r in group if _flag(r.get('timing_eligible')) is True and _valid(r.get('matched_timing_scope'))
               and _num(r.get('iq_seconds')) is not None and _num(r.get('comparator_seconds')) is not None]
        scopes=sorted({str(r['matched_timing_scope']) for r in valid})
        if not scopes:
            rows.append([spec[0],f'0/{len(group)}',EMPTY,EMPTY,'No matched clock']);continue
        for s in scopes:
            timed=_filter(valid,matched_timing_scope=s)
            rows.append([spec[0],f'{len(timed)}/{len(group)}',_avg(timed,'iq_seconds',5),_avg(timed,'comparator_seconds',5),s.replace('_',' ')])
    return _table('matched-clocks',['IQ vs comparator','Timed / eligible','Mean IQ (s)','Mean peer (s)','Common endpoint'],rows)
def _seeds(t,planned,receipts):
    by_case=defaultdict(lambda:{k:[] for k in KINDS})
    for name in KINDS:
        for row in t[name]: by_case[row['case_id']][name].append(row)
    out=[]
    for cid in sorted(planned):
        case=by_case[cid]; effort=case['interaction_cases']; sets=case['set_cases']
        seed=next((_norm(r.get('seed')) for r in effort+sets if _valid(r.get('seed'))),None)
        out.append(f'<details class="sb-seed"><summary>{_e("Profile seed "+seed+" · " if seed else "")}{_e(cid)}</summary>')
        native=[]
        for m,ck in [(m,'final') for m in ALL]+[('AMPLe','14')]:
            actor=m if ck=='final' else 'AMPLe-14'
            intent=_filter(effort,method=m,checkpoint=ck)
            item=_filter(case['recommendation_cases'],method=m,checkpoint=ck)
            it=item[0] if item else {};ac=intent[0] if intent else {}
            nat=('Set only' if m=='IOD' else EMPTY) if not it else _f(it.get('recommended_index'),0)
            native.append([actor,ac.get('status') or 'Unavailable',nat,_f(it.get('recommendation_score'),6),
                           _f(it.get('optimum'),6),_yes(it.get('exact')),_yes(it.get('hit')),_f(it.get('relative_regret'),6),
                           _f(ac.get('charged_turns'),0),_f(ac.get('comparisons'),0),_f(ac.get('range_responses'),0),
                           _f(ac.get('initialization_responses'),0),_f(ac.get('ties'),0),_f(ac.get('abstentions'),0),
                           _f(ac.get('clarifications'),0),_f(ac.get('opening_judgments'),0),str(ac.get('stopping_reason')) if _valid(ac.get('stopping_reason')) else EMPTY])
        out.append(_table('seed-native',['Method / checkpoint','Status','First-item row','Actual utility','Optimum','Exact','Near-optimal','Rel. regret',
                                        'Turns','A/B','Range','Init. incl. range','Ties','Abstain','Clarify','Volunteered','Stop'],native))
        sm=[]
        for g in sorted(sets,key=lambda a:(ALL.index(a['method']) if a.get('method') in ALL else 10,str(a.get('checkpoint')),str(a.get('output')))):
            outkey=g.get('output')
            actor=g['method'] if str(g.get('checkpoint'))=='final' else str(g['method'])+'-'+str(g.get('checkpoint'))
            sm.append([actor,OUT.get(outkey,outkey),_f(g.get('target_count'),0),_f(g.get('returned'),0),
                       _f((_num(g.get('returned_fraction')) or 0)*100,2) if _num(g.get('returned_fraction')) is not None else EMPTY,
                       _f(g.get('hits'),0),_f(g.get('false_negatives'),0),_f(g.get('false_positives'),0),
                       _avg([g],'precision',2,100),_avg([g],'recall',2,100),_yes(g.get('full_coverage')),_yes(g.get('topk_can_cover'))])
        if sm: out.append(_table('seed-sets',['Method','Submitted set','True targets','Returned','Returned (%)','Hits','Missed','Extra','Precision (%)','Recall (%)','All covered','Top-10 feasible'],sm))
        if case['paired_cases']:
            details=[]
            for spec in PAIRS:
                g=_pair_rows(case['paired_cases'],spec)
                if not g: continue
                row=g[0];ok=_eligible(g);joint=_joint(g);reason=row.get('ineligible_reason')
                timed=_flag(row.get('timing_eligible')) is True and _valid(row.get('matched_timing_scope'))
                details.append([spec[0],_yes(row.get('eligible')),('Yes' if joint else 'No') if ok else EMPTY,
                                _avg(joint,'iq_alpha',6),_avg(joint,'comparator_alpha',6),
                                row.get('alpha_order') if joint else EMPTY,
                                _f(row.get('iq_seconds'),5) if timed else EMPTY,_f(row.get('comparator_seconds'),5) if timed else EMPTY,
                                str(reason) if _valid(reason) else ('Missed target' if ok and _flag(row.get('joint_coverage')) is False else ('Unavailable joint α' if ok and not joint else EMPTY))])
            out.append(_table('seed-pairs',['IQ vs comparator','Eligible','Joint','IQ α','Peer α','IQ α order','Matched IQ (s)','Matched peer (s)','Eligibility note'],details))
        case_receipts=[r for r in receipts if r.get('case_id')==cid]
        if any(_valid(r.get('execution_mode')) or _valid(r.get('invocation_origin')) for r in case_receipts):
            cols=[('method','Method'),('invocation_origin','Latest launch'),('measurement_origin','Measurement source'),('execution_mode','Measured schedule'),
                  ('process_id','Process ID'),('started_utc','Start UTC'),('ended_utc','End UTC'),('elapsed_wall_s','Receipt wall (s)'),
                  ('iq_backend','IQ backend'),('wording_mode','Wording'),('model_generation_calls','Model calls')]
            data=[[(_f(r[k],5) if k=='elapsed_wall_s' else _norm(r[k])) if _valid(r.get(k)) else EMPTY for k,_ in cols] for r in case_receipts]
            out.append('<details><summary>Fresh, resumed and reused measurement receipts</summary>'+_table('seed-receipts',[lbl for _,lbl in cols],data)+'</details>')
        if case['timing_cases']:
            out.append('<details><summary>Recorded clocks by method and stage</summary>')
            times=[]
            for g in sorted(case['timing_cases'],key=lambda a:(str(a.get('method')),str(a.get('checkpoint')),str(a.get('stage')))):
                scope=next((str(g.get(k)) for k in ('timing_scope_id','stage_description') if _valid(g.get(k))),EMPTY)
                times.append([g.get('method'),str(g.get('checkpoint')),g.get('stage'),_f(g.get('seconds'),6),scope])
            out.append(_table('seed-clocks',['Method','Checkpoint','Recorded stage','Seconds','Clock scope'],times))
            out.append('</details>')
        out.append('</details>')
    return ''.join(out) if out else '<p class="sb-note">No case records in this setting.</p>'

STYLE="""
.iqsb{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#183044;background:#fff;line-height:1.48;font-size:14px;text-align:left;margin:0 auto;padding:1.3rem;max-width:1260px;box-sizing:border-box}
.iqsb *{box-sizing:border-box}.iqsb a{color:#005e64;text-decoration:underline;text-underline-offset:.16em}
.iqsb h1,.iqsb h2,.iqsb h3,.iqsb h4{font-family:Georgia,"Times New Roman",serif;line-height:1.2;color:#173753;font-weight:700;text-align:left}
.iqsb h1{font-size:clamp(27px,4vw,44px);margin:0 0 .55rem}.iqsb h2{font-size:28px;margin:.5rem 0}.iqsb h3{font-size:21px;margin:1.5rem 0 .45rem}
.iqsb p{margin:.35em 0 .85em;text-align:left}.iqsb .sb-lede{font-size:16px;max-width:95ch}.iqsb .sb-note{color:#485e6a;font-size:13px;max-width:105ch}
.iqsb .sb-meta,.iqsb nav{display:flex;align-items:center;gap:.45rem .9rem;flex-wrap:wrap}.iqsb .sb-meta{padding:.8rem 0;color:#324f5c}
.iqsb .sb-meta span{border-left:3px solid #91bab9;padding-left:.57rem}.iqsb nav{padding:.8rem 0 1.15rem}
.iqsb nav a{border:1px solid #a9c4c6;border-radius:4px;padding:.25rem .58rem;text-decoration:none;color:#14505b}.iqsb nav a:hover,.iqsb nav a:focus{background:#e4f0f0}
.iqsb .sb-setting{border-top:3px solid #326c78;margin:1.5rem 0;padding-top:.8rem;scroll-margin-top:1rem}
.iqsb .sb-setting-head{display:flex;justify-content:space-between;align-items:baseline;gap:1rem}.iqsb .sb-setting-head a{font-size:12px}
.iqsb details{margin:.65rem 0;padding:.65rem .8rem;border:1px solid #b9cccf;background:#fcfdfd;border-radius:3px}
.iqsb details details{background:#fff}.iqsb summary{cursor:pointer;color:#165161;font-weight:650}.iqsb .sb-scroll{overflow-x:auto;max-width:100%;margin:.45rem 0 1.05rem}
.iqsb table{border-collapse:collapse;width:100%;font-size:12.9px;font-variant-numeric:tabular-nums;color:#173044;line-height:1.36}
.iqsb th,.iqsb td{padding:.42rem .48rem;border:0;border-bottom:1px solid #dae4e6;text-align:right;background:none;vertical-align:middle}
.iqsb th:first-child,.iqsb td:first-child{text-align:left}.iqsb thead th{color:#fff;background:#254b69;text-align:right;font-weight:650}.iqsb thead th:first-child{text-align:left}
.iqsb tbody th{font-weight:550}.iqsb tbody tr:nth-child(even){background:#f1f6f6}.iqsb tbody tr:nth-child(odd){background:white}.iqsb tbody tr:hover{background:#e8f1f3}
.iqsb table[data-table="common"] td{width:14%}.iqsb table[data-table="pairs"] td,.iqsb table[data-table="controls"] td{white-space:nowrap}
.iqsb table[data-table="pairs"],.iqsb table[data-table="controls"],.iqsb table[data-table="seed-native"],.iqsb table[data-table="seed-sets"]{min-width:860px}
.iqsb .sb-code{font-family:ui-monospace,monospace;overflow-wrap:anywhere}.iqsb .sb-alert{padding:.65rem .8rem;background:#fff5e7;border-left:3px solid #a85a22}
@media print{.iqsb{font-size:9.5pt;padding:0}.iqsb .sb-scroll{overflow:visible}.iqsb nav,.iqsb .sb-setting-head a{display:none}.iqsb .sb-setting{break-before:page}.iqsb table{font-size:8.5pt}.iqsb tbody tr,.iqsb h3{break-inside:avoid}}
"""
def render_scorebook(tables,manifest,execution):
    """Render raw native CSV tables as HTML without loading learners or contacting a service."""
    manifest=manifest or {};execution=execution or {};config=manifest.get('config') or {}
    run=str(manifest.get('run_id') or execution.get('run_id') or '')
    if manifest.get('run_id') and execution.get('run_id') and str(execution['run_id'])!=run:
        raise ValueError('Manifest and execution summary belong to different runs.')
    ctx=execution_context(manifest,execution)
    receipts=_records((tables or {}).get('case_status'))
    prefix='iqsb-'+hashlib.sha256(run.encode()).hexdigest()[:11]
    ids=set(manifest.get('planned_cases') or [])
    groups=defaultdict(lambda:{k:[] for k in KINDS});cases_by_group=defaultdict(set)
    identity=defaultdict(dict);case_setting={};other=0
    # Distinct catalog seeds/hashes, openings and input modes do not share an alpha mean.
    keys=('dataset','n','family','epsilon','d','input_mode','opening','catalog_seed','catalog_hash')
    for name in KINDS:
        for r in _records((tables or {}).get(name)):
            if not isinstance(r,dict) or not _valid(r.get('case_id')): continue
            cid=str(r['case_id'])
            if run and _valid(r.get('run_id')) and str(r['run_id'])!=run: other+=1;continue
            if ids and cid not in ids: other+=1;continue
            vals=tuple(_norm(r.get(k)) for k in keys)
            if cid in case_setting and vals!=case_setting[cid]:
                raise ValueError(f'Inconsistent catalog/condition for case {cid}')
            for k in ('profile_id','user_id','seed','trial','runtime_id'):
                if not _valid(r.get(k)): continue
                v=_norm(r[k])
                if k in identity[cid] and identity[cid][k]!=v: raise ValueError(f'Conflicting {k} for case {cid}')
                identity[cid][k]=v
            case_setting[cid]=vals;groups[vals][name].append(r);cases_by_group[vals].add(cid)
    # Single scheduled scale condition per n/family in this notebook. An unmeasured
    # case may be attributed only when its case ID identifies one unambiguous setting.
    unassigned=[]
    for cid in sorted(ids-set(case_setting)):
        match=re.fullmatch(r'nyc24-n(\d+)-p[^-]+-(linear|nonlinear)',cid)
        if not match: unassigned.append(cid);continue
        n,fam=match.groups()
        choices=[g for g in groups if g[1]==n and g[2]==fam]
        if not choices:
            choices=[(str(manifest.get('dataset') or ''),n,fam,_norm(config.get('epsilon')),'','','',_norm(config.get('catalog_seed')),'')]
        if len(choices)!=1: unassigned.append(cid);continue
        g=choices[0];groups[g];cases_by_group[g].add(cid)
    # A nonstandard export with no schedule can still be read one observed setting at a time.
    group_keys=sorted(groups,key=lambda k:(k[0],_num(k[1]) or 0,k[2],k[3:]))
    header='<header><h1>NYC property sales scorebook</h1>'
    body=[f'<main class="iqsb" id="{prefix}-index">',header,
          '<p class="sb-lede">Compare IQ, AMPLe, EA and AA within each catalog size and simulated utility family. IOD adds a separate comparison of certified outer sets.</p>']
    meta=[]
    if run: meta.append('Run '+run)
    for k,label in [('evaluated_cases','evaluated cases'),('planned_cases','planned cases'),('recorded_method_results','recorded method results')]:
        if _num(execution.get(k)) is not None: meta.append(f'{_f(execution[k],0)} {label}')
    env=manifest.get('environment') or {}
    if env.get('cpu'):meta.append(str(env['cpu']))
    if _valid(ctx['max_workers']):meta.append('Worker limit '+_norm(ctx['max_workers']))
    if _valid(ctx['numeric_threads_per_worker']):meta.append('Numeric threads per worker '+_norm(ctx['numeric_threads_per_worker']))
    if env.get('gpu'):meta.append(str(env['gpu']))
    if manifest.get('hardware_scope'):meta.append(str(manifest['hardware_scope']))
    if config.get('sizes'):meta.append('Catalog rows '+', '.join(_f(n,0) for n in config['sizes']))
    if _valid(config.get('iq_backend')):meta.append('IQ wording: '+str(config['iq_backend']))
    body.append('<div class="sb-meta">'+''.join('<span>'+_e(s)+'</span>' for s in meta)+'</div></header>')
    body.append(_run_details(tables or {},manifest,ctx))
    if other:body.append(f'<p class="sb-alert">This view excludes {other} rows belonging to another run or an unplanned case.</p>')
    if unassigned:body.append('<p class="sb-alert">Scheduled cases without an identifiable setting: '+_e(', '.join(unassigned))+'.</p>')
    if not group_keys:
        body.append('<p class="sb-alert">No case-level measurements or identifiable scheduled settings were supplied. Scores are unavailable.</p>')
    anchors={g:f"{prefix}-s{i+1}" for i,g in enumerate(group_keys)}
    def group_name(g):
        return f'{_f(g[1],0)} rows · {g[2] or "unknown family"}'
    if group_keys:
        summary=[]
        for g in group_keys:
            eligible,joint,columns=_common(groups[g]['paired_cases'])
            means=[mean(c) if c else None for c in columns]
            lowest=EMPTY
            if joint:
                best=min(means)
                lowest=', '.join(m for m,v in zip(METHODS,means) if abs(v-best)<=TOL)
            summary.append([_f(g[1],0),g[2],f'{joint}/{eligible}',*[_f(x,5) for x in means],lowest])
        body.append('<h2>Top-10 across all settings</h2><p class="sb-note">Each row compares mean evaluated α on exactly the same cases for all four methods. '
                    'Lower values indicate smaller worst additive shortfall among the extra parcels returned. The joint count shows how many eligible cases remain after requiring every list to cover all targets. '
                    'An eligible case can still have a missed target. The last column identifies the smallest unrounded mean within the joint subset.</p>')
        body.append(_table('overview',['Catalog rows','Utility family','Joint / eligible',*METHODS,'Lowest mean α'],summary))
    body.append('<nav aria-label="Catalog settings">'+''.join(f'<a href="#{anchors[g]}">{_e(group_name(g))}</a>' for g in group_keys)+'</nav>')
    body.append('<details><summary>Metrics, protocol and denominators</summary>'
                '<p>For ε and catalog optimum M, a near-optimal parcel has (1 + ε)U(x) ≥ M, with the archived numerical guard. '
                'Relative first-item regret is (M − U(x))/M. Precision and recall measure overlap with the true threshold set; '
                'their displayed means use each scored case once. The missed count sums target occurrences across cases.</p>'
                '<p>Evaluated α is the largest positive M − (1 + ε)U(x) among returned extras, and is zero for a covering answer with no spill. '
                'A missing true target leaves α undefined. An eligible pair has both required outputs and meets its protocol’s recorded budget requirements. '
                'Joint means include only pairs for which both sets contain every target. The four-way mean intersects the three eligible Top-10 pair sets by case ID and requires all four methods to cover. '
                'α ordering uses the unrounded values with absolute tolerance 10⁻¹². A dash denotes an unrecorded, inapplicable or undefined metric; a recorded zero is printed numerically.</p>'
                '<p>IQ has one range response plus at most 14 A/B answers. AMPLe-14 is a prefix of AMPLe-15, which matches IQ on total charged responses. '
                'EA/AA use native stopping with a 15-turn cap and unit powers; nonlinear truth is a stress test. Their Top-10 lists adapt their terminal scores. '
                'AMPLe here is a unit-power catalog adapter of the released vol-mo method. The same profile seeds may recur across settings; multiscale runs reuse catalog prefixes.</p></details>')
    for g in group_keys:
        t=groups[g];planned=cases_by_group[g];observed={r['case_id'] for r in t['interaction_cases'] if r.get('status') not in ('missing','unavailable')}
        body.append(f'<section class="sb-setting" id="{anchors[g]}" data-n="{_e(g[1])}" data-family="{_e(g[2])}">'
                    f'<div class="sb-setting-head"><h2>{_e(group_name(g))}</h2><a href="#{prefix}-index">All settings ↑</a></div>')
        prof={identity[c].get('profile_id') or identity[c].get('user_id') for c in observed}
        prof.discard(None)
        params=[g[0],f'd = {g[4] or EMPTY}',f'ε = {g[3] or EMPTY}',g[5],g[6]+' opening' if g[6] else '',
                f'{len(observed)} cases with a recorded method / {len(planned)} cases',f'{len(prof)} identified profiles']
        body.append('<p class="sb-note">'+_e(' · '.join(s for s in params if s))+'</p>')
        if not t['paired_cases']:body.append('<p class="sb-alert">No recorded pair-level scores for this setting. Joint α and matched runtimes are unavailable.</p>')
        body.append('<h3>First item, Top-10 and responses</h3><p class="sb-note">Final checkpoints. EA and AA return a native single item. '
                    'IQ’s first item comes from its fitted score and AMPLe’s from its catalog score. Case denominators follow the available output in each column.</p>')
        body.append(_common_table(t,planned))
        body.append('<h3>Set comparisons</h3><p class="sb-note">Paired cells list IQ first, then the comparator. Fully covered counts, precision, recall and size use eligible pairs. '
                    'Only joint pairs contribute α. IOD returns a conditional outer set using six initialization responses and up to nine adaptive pairs in the scale protocol.</p>')
        body.append(_paired_table(t['paired_cases'],PAIRS[:7],'pairs'))
        iode=_present(_filter(t['interaction_cases'],method='IOD',checkpoint='final'))
        iods=_present(_filter(t['set_cases'],method='IOD',checkpoint='final',output='certified_outer'))
        body.append('<details><summary>IOD native output and response burden</summary>'+_table('iod-native',
            ['Method','Outer outputs / cases','Fully covered / outputs','Mean rows','Precision (%)','Recall (%)','Total missed','Mean init. responses','Mean adaptive A/B','Mean turns'],
            [['IOD',f'{len(iods)}/{len(planned)}',_count(iods,'full_coverage'),_avg(iods,'returned',1),_avg(iods,'precision',2,100),
              _avg(iods,'recall',2,100),_total(iods,'false_negatives'),_avg(iode,'initialization_responses',2),_avg(iode,'adaptive_comparisons',2),_avg(iode,'charged_turns',2)]])+'</details>')
        body.append('<details><summary>Certified controls: no-cut, range envelope and return-all</summary>'
                    '<p class="sb-note">The no-cut replay keeps IQ’s fitted guide and removes the pair constraints. The range envelope uses the elicited range; return-all selects the catalog.</p>')
        body.append(_paired_table(t['paired_cases'],PAIRS[7:],'controls')+'</details>')
        clock_note=(
            'The workers shared hardware. Matched endpoint labels identify the same boundary under concurrent load; observed seconds include contention and cannot establish isolated latency or speedups.'
            if ctx['execution_mode']=='parallel' else
            'Matched endpoint labels identify common boundaries for the available measurements.'
        )
        body.append('<h3>Runtime</h3><p class="sb-note">Mean seconds with the contributing case count in parentheses. Full method wall time includes work done inside each call. '
                    'EA/AA offline training is charged only when newly run. Their native inference excludes preparation, offline training, answer waits and optional verification. '
                    'Top-10 clock definitions differ across methods. '+clock_note+'</p>')
        body.append(_timing_table(t))
        body.append('<details><summary>Matched warm endpoints by comparison</summary>'+_matched_clocks(t['paired_cases'])+'</details>')
        body.append('<h3>Scores by profile seed</h3><p class="sb-note">Open a case to inspect first-item scores, set membership metrics, '
                    'eligible pairwise α values, actual responses and recorded stage clocks. Recommended row numbers are zero-based positions in the frozen catalog.</p>'+_seeds(t,planned,receipts)+'</section>')
    body.append('</main>')
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NYC property sales scorebook</title><style>'+STYLE+'</style></head><body>'+''.join(body)+'</body></html>'
