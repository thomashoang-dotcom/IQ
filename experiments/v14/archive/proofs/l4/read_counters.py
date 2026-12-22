"""Recreate L4 IQ operator counters, with the standard library only.

python read_counters.py /path/to/records /path/to/output.csv
Reads saved measurements. Never runs the original notebook or any learner.
"""
import ast, base64, csv, hashlib, io, json, sys, zipfile
from pathlib import Path
from collections import Counter

def extract(records):
    nb=json.loads(next(records.glob('IOD_New_System_Complete_Updated_v4*.ipynb')).read_text())
    tree=ast.parse(''.join(nb['cells'][4]['source']))
    entry=next(s for s in tree.body if isinstance(s,ast.Assign) and s.targets[0].id=='SOURCE_PAYLOAD')
    payload=json.loads(ast.literal_eval(entry.value.args[0]))
    digest=hashlib.sha256()
    for path in sorted(payload):
        if path.startswith('utility_compare/') and path.count('/')==1 and path.endswith('.py'):
            digest.update(Path(path).name.encode())
            digest.update(base64.b64decode(payload[path]))
    rows=[]
    (source_zip,) = records.glob('iod_complete_updated_v4_results*.zip')
    with zipfile.ZipFile(source_zip) as z:
        cfg=json.loads(z.read('configuration.json'))
        a=cfg['configuration']
        assert a['measurement_identity']['source_sha256']==digest.hexdigest()
        assert a['measurement_identity']['hardware']['gpu']['devices'][0]['name']=='NVIDIA L4'
        assert (a['new_certify_candidates'],a['new_certify_seconds'],a['new_certify_anchors'])==(64,15.,4)
        assert a['epsilon']==.05 and a['feedback_mode']=='truthful'
        def read_csv(k):
            return list(csv.DictReader(io.StringIO(z.read(k+'.csv').decode())))
        cases=read_csv('new_unique_outcomes')
        diagnostics={(int(r['n']),int(r['d'])):r for r in read_csv('new_coverage_diagnostics')}
        assert len(cases)==len(diagnostics)==9
        for r in cases:
            n,d,seed=(int(r[k]) for k in ['n','d','seed'])
            case=f'case_n{n}_d{d}_seed{seed}'
            read=lambda name:z.read(case+'/'+name+'.json')
            data=lambda name:json.loads(read(name))
            manifest=data('new_recovery_manifest')
            assert manifest['complete'] and manifest['fingerprint']==cfg['fingerprint']==r['source_fingerprint']
            for name in ('data_manifest','new_state','initial_preferences','query_history'):
                assert hashlib.sha256(read(name)).hexdigest()==manifest['files'][name+'.json']
            m,st,opening,history=map(data,['data_manifest','new_state','initial_preferences','query_history'])
            c=st['certificate']
            assert m['numeric_sha256']==m['text_extracted_sha256']==manifest['catalog_numeric_sha256']
            assert (m['n'],m['d'],m['seed'])==(n,d,st['case_streams']['catalog_seed'])
            assert len(history)==st['questions_total']==15 and st['range_questions']==1
            assert st['adaptive_questions']==c['feedback_observations']==c['feedback_constraint_rows']==14
            assert opening['question_cost']==0 and c['literal_evidence_revalidated']
            assert c['literal_evidence_counts']==st['applied_preferences']
            assert sum(st['applied_preferences'].values())==float(r['initial_context_evidence_count'])
            assert st['measurement_executed'] and st['completed'] and st['status']=='ok'
            assert c['returns_all'] and c['uses_feedback'] and not c['certificate_fallback_reason']
            assert c['excluded_count']==c['range_envelope_excluded']==c['feedback_dual_excluded']==c['simplex_excluded']==c['shared_power_dual_excluded']==0
            assert len(c['anchor_indices'])==a['new_certify_anchors']
            assert not c['shared_power_validation']['search_enabled_for_dimension']
            assert c['shared_power_search_lp_calls']==0
            counts=Counter(c['statuses'])
            assert counts['retained_unchecked']==c['unverified_count']==n-c['candidates_checked']
            for ref in (r,diagnostics[n,d]):
                assert float(ref['set_size'])==n and ref['coverage_valid']=='True'
                assert float(ref['certificate_candidates_checked'])==c['candidates_checked']
                assert float(ref['certificate_unresolved_count'])==c['unresolved_count']
                assert ref['certificate_time_exhausted']==str(c['time_exhausted'])
                assert abs(float(ref['certification_seconds'])-c['seconds'])<1e-9
            fields=['candidates_checked','unverified_count','anchor_tests','lp_calls',
                    'shared_power_bound_attempts','shared_power_search_lp_calls','time_exhausted',
                    'unresolved_count','range_envelope_excluded','simplex_excluded',
                    'feedback_dual_excluded','shared_power_dual_excluded','certified_excluded']
            rows.append(dict(case_id=case,n=n,d=d,generator=r['dataset_family'],
                 charged=st['questions_total'],range_responses=st['range_questions'],pairs=st['adaptive_questions'],
                 **st['applied_preferences'],candidate_limit=a['new_certify_candidates'],
                 anchor_limit=a['new_certify_anchors'],deadline_seconds=a['new_certify_seconds'],
                 **{k:c[k] for k in fields},fallback_reason=c['certificate_fallback_reason'] or '',
                 certification_seconds=c['seconds'],targets=int(r['true_set_size']),retained=int(r['set_size']),
                 numeric_sha256=m['numeric_sha256'],state_sha256=manifest['files']['new_state.json']))
    return sorted(rows,key=lambda r:(r['d'],r['n']))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O to enable the consistency checks')
    data=extract(Path(sys.argv[1]))
    with open(sys.argv[2],'w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
    for d in (500,1000,5000,'all'):
        g=[r for r in data if d=='all' or r['d']==d]
        cols=['n','candidates_checked','unverified_count','anchor_tests','lp_calls','shared_power_bound_attempts','time_exhausted','unresolved_count','certified_excluded']
        print(d, {k:sum(row[k] for row in g) for k in cols})
