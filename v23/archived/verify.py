"""Verify bundled measurements offline. Use normal Python with assertions enabled."""
import csv, gzip, hashlib, math, pathlib, statistics, sys
from collections import Counter

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
here=pathlib.Path(__file__).resolve().parent
folder=pathlib.Path(sys.argv[1]) if sys.argv[1:] else here/'data'
def load(name):
    f=folder/name
    with (gzip.open if name.endswith('.gz') else open)(f,'rt',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))
def select(table,**filters):
    return [r for r in table if all(r[k]==v for k,v in filters.items())]
def mean(table,key):
    return statistics.fmean(float(i[key])for i in table)
def count(table,key):
    return sum(r[key]=='True' for r in table)
def close(a,b):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
def check_alpha(table,joint='joint',right='ref_alpha'):
    for r in table:
        assert bool(r['iq_alpha'])==bool(r[right])==(r[joint]=='True')
        if r[joint]=='True':
            assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('iq_alpha',right))

for entry in (here/'CONTENT_SHA256').read_text().splitlines():
    h, name=entry.split('  ',1)
    f=(folder/name[5:]) if name.startswith('data/') else here/name
    data=f.read_bytes()
    if name.endswith('.gz'):
        data=gzip.decompress(data)
    assert hashlib.sha256(data).hexdigest()==h, f"Content differs in {name}"

# Original synthetic grid with in-scope timing denominators.
q=load('grid_iq.csv')
d=load('grid_iod.csv')
for tag, wins in [('L4',6),('ICDE',4)]:
    g={r['source_new_run_id']:r for r in select(q,source=tag)}
    assert len(g)==9
    assert all(r['range_questions']=='1' and r['adaptive_questions']=='14' and
               float(r['initial_context_evidence_count']) in (4,5) and
               r['coverage_valid']=='True' and r['set_size']==r['n'] and
               float(r['envelope_set_size'])==int(r['n']) for r in g.values())
    assert sum(float(r['empirical_false_negative']) for r in g.values())==586
    assert count(g.values(),'empirical_coverage_valid')==3
    refs=select(d,source=tag)
    assert len(refs)==36
    for k in g:
        assert sorted(int(r['iod_adaptive_budget']) for r in select(refs,source_new_run_id=k))==[0,5,15,30]
    for r in refs:
        assert int(r['initialization_questions'])==2+int(r['d'])
        assert int(r['questions_total'])==int(r['initialization_questions'])+int(r['adaptive_questions'])
        assert int(r['adaptive_questions'])<=int(r['iod_adaptive_budget'])
        assert r['coverage_valid']=='True' and r['iq_alpha'] and r['ref_alpha']
        assert int(r['true_set_size'])==int(g[r['source_new_run_id']]['true_set_size'])
    done=select(refs,completed='True')
    assert len(done)==18 and len(select(refs,status='time_limited'))==18
    def faster(r):
        return float(g[r['source_new_run_id']]['system_run_seconds'])<float(r['system_run_seconds'])
    assert sum(map(faster,done))==wins
    assert not any(map(faster,select(refs,iod_adaptive_budget='0')))
print('Grid per device: 9 IQ trajectories, 36 IOD references, 18 completed. IQ returned all rows.')

# ICDE. Preserve failures and measure hits against the original catalog.
items=load('icde_items.csv')
sets=load('icde_sets.csv')
assert len(items)==60 and len(sets)==162
for r in items:
    if r['status']=='failed':
        assert r['stop_reason']=='no_training_updates' and not (r['regret'] or r['hit'] or r['online_seconds'])
    else:
        assert (r['hit']=='True')==(float(r['regret'])<=float(r['regret_threshold'])+1e-12)
for truth,n,hits in [('linear',6,[3,5,4]),('nonlinear',9,[9,6,6])]:
    byfamily=select(items,truth=truth)
    for prefix,h in zip(('New system' if truth=='linear' else 'v4','ISRL AA','ISRL EA'),hits):
        a=[r for r in byfamily if r['method'].startswith(prefix)]
        assert len(a)==n and count(a,'hit')==h
        if prefix.startswith('ISRL') and truth=='nonlinear':
            assert all(float(r['feature_dimensions'])==4 and 32<=float(r['candidate_count'])<=54 for r in a)
    for case in set(r['case_id']for r in byfamily):
        top=[r for r in select(sets,case_id=case) if r['requested_k']]
        assert len(top)==4
        assert not (any(r['coverage_valid']=='True'for r in top if r['method'].startswith(('v4','New system')))
                 and any(r['coverage_valid']=='True'for r in top if r['method'].startswith('ISRL')))
for dim,completed in [('4',2),('20',3)]:
    a=[r for r in select(items,truth='linear',n_attributes=dim) if r['method'].startswith('ISRL EA')]
    assert len(select(a,status='ok'))==completed and count(a,'hit')==2
assert len(select(sets,output_type='IOD off-grid outer',coverage_valid='True'))==24
print('T4 single item hits IQ/AA/EA: 3/5/4 of six linear cases (one EA failure), 9/6/6 of nine nonlinear cases.')

# Original serial benchmark. Membership summaries never substitute top-1 hits.
a=load('serial_pairs.csv')
assert len(a)==1071 and len(set(r['profile_id']for r in a))==33
check_alpha(a)
for out,counts in [('point_epsilon_set',[(29,58,26),(29,52,24)]),
                   ('top10',[(53,62,51),(53,60,47)]),
                   ('empirical_ensemble',[(72,95,64),(72,84,60)])]:
    for view,expected in zip(('equal_turns','equal_pairs'),counts):
        t=select(a,iq_output=out,view=view)
        assert len(t)==153 and count(t,'eligible')==153
        assert all(r['iq_charged_turns']=='15' and r['iq_comparisons']=='14' and
                   r['ref_comparisons']==('15' if view=='equal_turns' else '14') for r in t)
        assert tuple(count(t,k)for k in ('iq_coverage_valid','ref_coverage_valid','joint'))==expected
t=select(a,iq_output='point_epsilon_set',view='equal_turns')
assert all(float(i['iq_online_seconds'])>float(i['ref_online_seconds'])for i in t)
assert [round(mean(t,k+'_online_seconds'),3) for k in ('iq','ref')]==[105.122,1.036]
t=select(a,view='control',eligible='True')
assert len(t)==count(t,'joint')==99
assert sum(int(i['iq_returned'])<int(i['ref_returned'])for i in t)==93
assert len(select(a,view='control',iq_status='outside_scope_imputed_features'))==54
print('Serial CPU: 153 pairs. At equal charged turns point coverage IQ/AMPLe/both is 29/58/26.')

# Native NYC run. Count each trajectory once. A second AMPLe checkpoint is a prefix.
n=load('nyc_interviews.csv')
t=select(n,checkpoint='final')
assert len(t)==30 and len(select(n,checkpoint='14',method='AMPLe'))==6
assert all(r['recommended_index']=='1157' and r['exact']=='True' for r in n if r['method']!='IOD')
assert all(not r['recommended_index'] for r in select(n,method='IOD'))
assert all(r['stopping_reason']=='native_exact' and r['charged_turns']=='0'for r in select(n,method='EA'))
assert all(r['initialization_responses']=='6' and r['adaptive_comparisons']=='9' for r in select(n,method='IOD'))
assert all(r['range_responses']=='1' and r['comparisons']=='14' for r in select(n,method='IQ'))
assert sorted(int(r['charged_turns'])for r in select(n,method='AA'))==[11,12,12,13,15,15]
a=load('nyc_sets.csv')
pairs=load('nyc_pairs.csv')
assert len(a)==96 and len(pairs)==60 and count(pairs,'timing_eligible')==0
check_alpha(pairs,'joint_coverage','comparator_alpha')
for r in a:
    assert (int(r['false_negatives'])==0)==(r['full_coverage']=='True')
    assert close(r['returned_fraction'],int(r['returned'])/17167)
    assert close(r['precision'],(int(r['target_count'])-int(r['false_negatives']))/int(r['returned']))
for family,expected in [('linear',[2,3]), ('nonlinear',[1,2])]:
    assert [count(select(a,family=family,method=k,checkpoint='final',output='point_set'),'full_coverage')
            for k in ('IQ','AMPLe')]==expected
assert all(r['returned']=='15986' for r in select(a,method='IOD'))
assert sorted(int(r['returned'])for r in select(a,method='IQ',output='certified_outer'))==[5722,5722,5729,5729,5735,5737]
print('NYC: 30 final method records. All 24 final recommendations match row 1157. IOD reports sets.')

# A/B/C. Recompute family-level figures from eligible and jointly covered rows.
a=load('abc_pairs.csv.gz')
assert len(a)==21285
check_alpha(a)
assert all((r['joint']=='True')==(r['iq_coverage_valid']==r['ref_coverage_valid']=='True') for r in a)
assert all(int(r['iq_turns'])==int(r['iq_comparisons'])+1<=15 for r in a)
for p,ncases in [('serial',153),('nyc',6),('stress',90)]:
    g=select(a,protocol=p,view='models',ref='AMPLe',output='point')
    assert len({i['case_id']for i in g})==ncases
    assert Counter(r['iq_turns']for r in g)==Counter({str(x):ncases for x in (5,8,10,12,15)})
t=select(a,protocol='serial',view='certifier',ref='cuts_removed',iq_turns='15')
assert len(t)==count(t,'joint')==99
assert sum(int(i['iq_returned'])<int(i['ref_returned'])for i in t)==91
cuts=load('cuts_15.csv')
assert len(cuts)==11 and sum(int(i['eligible']) for i in cuts)==99
print('Serial outer vs cuts removed at 15. Dataset, family, eligible, joint, alpha lower/tied/higher')
for r in cuts:
    g=select(t,dataset=r['dataset'],city=r['city'],truth=r['truth'])
    j=select(g,joint='True')
    dif=[float(v['iq_alpha'])-float(v['ref_alpha'])for v in j]
    result=[len(g),len(j),sum(v< -1e-12 for v in dif),sum(abs(v)<=1e-12 for v in dif),sum(v>1e-12 for v in dif)]
    assert result==[int(r[h])for h in ('eligible','joint','iq_lower','tied','iq_higher')]
    for side in ('iq_','ref_'):
        for k in ('alpha','returned','precision','recall'):
            assert close(mean(j,side+k),r[side+k])
        assert close(mean(j,side+'returned_fraction'),r[side+'fraction'])
    print(r['city'],r['truth'],*result)
a=load('abc_language.csv')
assert len(a)==count(a,'decision_parity')==160
t=select(a,protocol='serial',opening='neutral')
assert len(t)==153 and count(t,'outer_match')==99
assert all(r['qwen_opening_calls']=='1' and r['bypass_opening_calls']=='0'
           and r['qwen_summary_calls']==r['bypass_summary_calls']=='1'
           and float(r['max_abs_error'])==0 and r['trace_match']==r['empirical_match']==r['point_match']=='True'for r in t)
assert [round(mean(t,k),2)for k in ('qwen_seconds','bypass_seconds','qwen_native_s','bypass_native_s')]==[82.42,.75,139.02,57.32]
v,=select(a,opening='volunteered')
assert v['qwen_applied']==v['bypass_applied']=='4' and v['qwen_opening_calls']==v['bypass_opening_calls']=='1'
print('A/B/C: 249 cases with prefixes, 160 language pairs, 153 neutral serial pairs. All checks passed.')
