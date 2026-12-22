"""Check the selected claims against the included records. No dependencies."""
import csv
from pathlib import Path
from statistics import mean,median
root = Path(__file__).resolve().parent
def table(group,filename):
 with (root/('provenance_'+group)/(filename+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def avg(group,col):
 return mean(float(r[col]) for r in group)
def key(rows,k='case_id'):
 return {r[k]:r for r in rows}
sets=table('serial','nyc_common_sets')
masks=table('serial','nyc_common_membership')
margins=table('serial','nyc_common_margins')
answers=table('serial','nyc_common_answers')
assert len(sets)==len(margins)==5 and len(answers)==70
assert len({r['outer_sha256'] for r in sets})==len({r['point_sha256'] for r in sets})==1
assert all(float(r['min_selected_minus_other'])>.015 and min(float(r['min_target_surplus']),float(r['min_nontarget_deficit']))>1e-4 for r in margins)
assert len({tuple((s['i'],s['j'],s['answer']) for s in answers if s['case_id']==r['case_id']) for r in sets})==1
columns=['linear','mild','strong_concave','strong_convex','mixed']
assert [sum(int(r[k]) for r in masks) for k in columns]==[13,12,42,6,13]
assert sum(any(r[k]=='1' for k in columns) for r in masks)==42
assert sum(all(r[k]=='1' for k in columns) for r in masks)==6
print('NYC common interview verified. Union 42, intersection 6.')
nyc=table('nyc','nyc_cases')
for family,first,second in [('linear',.75167,.81714),('nonlinear',.75824,.81633)]:
 a,b=[key([r for r in nyc if r['family']==family and r['output']=='certified_outer' and r['method']==m]) for m in ('IQ','IOD')]
 assert len(a)==3 and a.keys()==b.keys()
 for i in a:
  assert a[i]['full_coverage']==b[i]['full_coverage']=='True'
  assert float(a[i]['alpha_joint_only'])+1e-12<float(b[i]['alpha_joint_only'])
 assert round(avg(a.values(),'alpha_joint_only'),5)==first and round(avg(b.values(),'alpha_joint_only'),5)==second
 print(f'NYC {family} outer, 3/3 joint, IQ lower in 3. Mean retention in percent',*[round(100*avg(k.values(),'returned_fraction'),2) for k in (a,b)])
rows=table('serial','serial_filter_masks')
assert len(rows)==99 and all(r['timeout']==r['control_timeout']=='False' and not r['fallback'] and not r['control_fallback'] for r in rows)
assert [sum(int(r[k]) for r in rows) for k in ['n','range_removed','guide_extra','cut_extra','outer_back']]==[286152,16,10631,2887,0]
assert sum(int(r['cut_extra'])>0 for r in rows)==91 and sum(int(r['cut_extra'])==64 for r in rows)==2
assert round(sum(float(r['extra_seconds']) for r in rows),2)==61.41
assert sum(int(r['cut_extra']) for r in rows if r['city'] in ('London','Dallas','Denver'))==2339
print('99 serial controls verified. The additional pass removed 2,887 row occurrences.')
l4=table('gpu','L4_IOD_nonlinear')
assert len(l4)==36 and len(key(l4))==9
for budget,completed in [(0,9),(5,6),(15,3),(30,0)]:
 subset=[r for r in l4 if int(r['requested_iod_adaptive'])==budget]
 assert len(subset)==9 and sum(r['iod_completed']=='True' for r in subset)==completed
 assert all(r['joint_coverage']=='True' and int(r['iq_size'])==int(r['n']) for r in subset)
 assert sum(abs(float(r['iq_alpha'])-float(r['iod_alpha']))<=1e-12 for r in subset)==8
 if budget==15:
  finished=[r for r in subset if r['iod_completed']=='True']
  assert all(int(r['d'])==500 and float(r['iq_seconds'])<float(r['iod_seconds']) for r in finished)
print('L4 grid verified. Nine unique IQ sessions shared by four IOD budgets.')
recs=[r for r in table('gpu','T4_recommendations') if r['truth_family']=='continuous_power']
for method,hits in [('v4',9),('ISRL EA',6),('ISRL AA',6)]:
 a=[r for r in recs if r['method'].startswith(method)]
 assert len(a)==9 and sum(r['hit']=='True' for r in a)==hits
print('T4 nonlinear recommendation counts verified, with different information and projections.')
pairs=table('serial','serial_pairs')
assert all((r['joint']=='True')==bool(r['iq_alpha'] and r['ref_alpha']) for r in pairs)
point=[r for r in pairs if r['output']=='point' and r['view']=='equal_turns']
assert len(point)==153 and sum(r['joint']=='True' for r in point)==26
assert sum(float(r['iq_online_seconds'])<float(r['ref_online_seconds']) for r in point)==52
for m in ['iq','ref']:
 col=m+'_online_seconds'
 print('Serial',m,'mean and median seconds',round(avg(point,col),3),round(median(float(r[col]) for r in point),3))
q=[r for r in table('serial','serial_qwen') if r['opening']=='neutral']
assert len(q)==153 and all(r['decision_parity']=='True' for r in q)
assert [round(avg(q,k),2) for k in ['qwen_seconds','bypass_seconds','qwen_native_s','bypass_native_s']]==[82.42,.75,139.02,57.32]
print('Neutral openings and decision parity verified. All selected checks passed.')
