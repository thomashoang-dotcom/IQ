"""Audit the matched CPU records of Section 7.9. No new LLM calls."""
import csv, hashlib, sys, statistics
from pathlib import Path
if not __debug__ or len(sys.argv)!=2:
    raise SystemExit('Run python3 -B check_language.py IQ')
base=Path(sys.argv[1])
hashes={k:h for h,k in (s.split('  ',1) for s in (base/'SHA256SUMS').read_text().splitlines())}
def table(stem):
    k='experiments/v14/archive/provenance_serial/'+stem+'.csv'
    b=(base/k).read_bytes()
    assert hashlib.sha256(b).hexdigest()==hashes[k]
    return list(csv.DictReader(b.decode('utf8').splitlines()))
pairs=[x for x in table('serial_pairs') if x['output']=='point' and x['view']=='equal_turns']
assert all(x['iq_turns']==x['ref_turns']=='15' and x['iq_comparisons']=='14' and x['ref']=='AMPLe' for x in pairs)
cov=[sum(r[key]=='True' for r in pairs) for key in ('iq_coverage_valid','ref_coverage_valid','joint')]
assert len(pairs)==153 and cov==[29,58,26]
print('Equal charged turns, full coverage out of 153 (IQ, AMPLe adapter, both)',*cov)
q=table('serial_qwen')
controls=[r for r in q if r['opening']=='neutral']
vol,=[r for r in q if r['opening']=='volunteered']
assert len(q)==154 and len(controls)==len(set(x['case_id'] for x in controls))==153
for r in controls:
    assert all(r[k]=='True' for k in ('trace_match','scores_match','point_match','empirical_match','evidence_match','top10_match','decision_parity'))
    assert r['outer_match'] in ('','True') and float(r['max_abs_error'])==0
    assert r['qwen_applied']==r['bypass_applied']==r['bypass_opening_calls']=='0'
    assert r['qwen_opening_calls']==r['qwen_summary_calls']==r['bypass_summary_calls']=='1'
eligible=sum(x['outer_match']=='True' for x in controls)
assert eligible==99
print('Neutral openings with identical traces and scores',len(controls))
print('Eligible outer sets matched',eligible)
means=[round(statistics.mean(float(x[k]) for x in controls),2)
       for k in ('qwen_seconds','bypass_seconds','qwen_native_s','bypass_native_s')]
assert means==[82.42,.75,139.02,57.32]
print('Point seconds (model, bypass) and inclusive seconds (model, bypass)',*means)
assert vol['qwen_applied']==vol['bypass_applied']=='4' and vol['qwen_opening_calls']==vol['bypass_opening_calls']=='1'
print('Volunteered control, applied statements on each path',vol['qwen_applied'])
