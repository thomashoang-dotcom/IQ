"""Rebuild from the original private notebooks and ZIPs. Standard library only."""
import argparse, csv, gzip, hashlib, io, json, pathlib, zipfile

HERE = pathlib.Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("inputs", type=pathlib.Path, help="Directory containing the ten originals")
parser.add_argument("output", type=pathlib.Path, help="Empty directory for regenerated tables")
args = parser.parse_args()
dest = args.output
dest.mkdir(parents=True, exist_ok=True)
if any(dest.iterdir()):
    raise SystemExit("Select a new or empty output directory")
sources = json.loads((HERE / 'sources.json').read_text())
archives = {}
for tag, files in sources.items():
    if tag == "historical_summary":
        continue
    for kind, pin in files.items():
        path = args.inputs / pin['name']
        with path.open('rb') as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != pin['sha256']:
            raise ValueError(f"Unexpected file identity for {path.name}")
        if kind == 'archive':
            archives[tag] = zipfile.ZipFile(path)
        else:
            cells = [v for v in json.loads(path.read_bytes())['cells'] if v['cell_type'] == 'code']
            assert len(cells) == pin['code_cells']
            assert sum(bool(v.get('outputs')) for v in cells) == pin['cells_with_saved_output']

ledger = []
def read(tag, path, target, columns):
    payload = archives[tag].read(path)
    data = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    if not set(columns.split()) <= set(data[0]):
        raise ValueError((path, set(columns.split()) - set(data[0])))
    ledger.append(dict(source=tag, path=path, sha256=hashlib.sha256(payload).hexdigest(),
                       raw_rows=len(data), extracted_to=target, fields=" ".join(columns.split())))
    return data

def keep(row, fields):
    return {k: row.get(k,'') for k in fields.split()}

def write(name, data):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in data for k in r)), lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    payload = stream.getvalue().encode('utf-8')
    if name.endswith('.gz'):
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as f:
            f.write(payload)
        payload = buf.getvalue()
    (dest / name).write_bytes(payload)

def paired_alpha(a,b):
    if (a == '') != (b == ''):
        raise ValueError("An archived paired record includes only one alpha")
    return dict(iq_alpha=a, ref_alpha=b)

# Source A and the independent T4 run embedded in source B.
iq, iod = [], []
for tag, prefix in [('L4',''), ('ICDE','original_v4/')]:
    iq_fields = """source_new_run_id n d seed dataset_family questions_total range_questions
    adaptive_questions initial_context_evidence_count system_run_seconds true_set_size set_size
    returned_fraction precision recall false_negative coverage_valid empirical_set_size
    empirical_returned_fraction empirical_precision empirical_recall empirical_false_negative
    empirical_coverage_valid envelope_set_size envelope_precision envelope_recall envelope_coverage_valid
    point_regret weight_l1 prior_weight_l1 power_rmse prior_power_rmse heldout_utility_rmse
    prior_heldout_utility_rmse certification_seconds empirical_classification_seconds measurement_origin"""
    q = read(tag,prefix+'new_unique_outcomes.csv','grid_iq.csv',iq_fields+' formal_alpha')
    ref_fields = """source_new_run_id n d seed dataset_family iod_adaptive_budget initialization_questions
    adaptive_questions questions_total status completed system_run_seconds true_set_size set_size
    returned_fraction precision recall false_negative coverage_valid point_regret measurement_origin"""
    allrows = read(tag,prefix+'all_budget_results.csv','grid_iod.csv',ref_fields+' method formal_alpha')
    byid = {r['source_new_run_id']:r for r in q}
    shared = {(r['source_new_run_id'],r['iod_adaptive_budget']):r for r in allrows
              if r['method']=='ContextJointUtility_estimated'}
    iq.extend(dict(source=tag, truth='nonlinear', **keep(r,iq_fields)) for r in q)
    for r in allrows:
        a = byid[r['source_new_run_id']]
        if r['method'] != 'IOD_offgrid_paper_extension':
            assert all(abs(float(a[k])-float(r[k]))<1e-12 for k in ('questions_total','formal_alpha','true_set_size','set_size','system_run_seconds'))
            continue
        a=shared[r['source_new_run_id'],r['iod_adaptive_budget']]
        assert a['true_set_size'] == r['true_set_size']
        assert a['coverage_valid'] == r['coverage_valid'] == 'True'
        iod.append(dict(source=tag,truth='nonlinear',**keep(r,ref_fields),
                        **paired_alpha(a['formal_alpha'],r['formal_alpha'])))
write('grid_iq.csv',iq)
write('grid_iod.csv',iod)

# ICDE arms. Never turn the failed EA fit into a measured miss or a zero regret.
rec, sets = [], []
for tr, stem in [('linear','linear-full-614b1e2ed22d653d'), ('nonlinear','nonlinear-02d0fdbfd2400f59')]:
    root = f'isrl_comparison/{tr}/{stem}/report/'
    shared = 'case_id n_tuples n_attributes method status stop_reason charged_turns comparisons online_seconds runtime_scope measurement_origin'
    fields = shared + ' recommendation_id regret hit regret_threshold training_seconds preprocessing_seconds candidate_count '
    fields += ('requested_turns effective_dimensions projected_features candidate_limit candidate_pool_restricted training_status dqn_updates ea_verification_scope' if tr=='linear'
               else 'volunteered_judgments requested_adaptive_questions feature_dimensions trained_episodes candidate_seconds model_power')
    a=read('ICDE',root+'recommendations.csv','icde_items.csv',fields)
    for r in a:
        row = dict(truth=tr, **keep(r,fields))
        if r['status']=='failed':
            assert not r['recommendation_id'] and not r['regret']
            row['hit']=''
        rec.append(row)
    fields = shared + ' output_type requested_k precision recall returned_fraction missed_targets coverage_valid true_positives false_positives selected_count alpha_status'
    if tr=='linear':
        fields += ' requested_adaptive_questions initialization_questions completed'
    a=read('ICDE',root+'membership.csv','icde_sets.csv',fields+' alpha')
    iq_outer={r['case_id']:r for r in a if r['output_type']=='certified outer'}
    for r in a:
        row = dict(truth=tr, **keep(r,fields))
        if tr=='linear' and r['output_type']=='IOD off-grid outer':
            left=iq_outer[r['case_id']]
            assert left['coverage_valid']==r['coverage_valid']=='True'
            row.update(paired_alpha(left['alpha'],r['alpha']))
        if r['selected_count']:
            row['target_count']=int(float(r['true_positives'])+float(r['missed_targets']))
            row['top10_can_cover']=row['target_count']<=10 if r['requested_k'] else ''
        sets.append(row)
write('icde_items.csv',rec)
write('icde_sets.csv',sets)

# Original serial run. Materialize each matched output and retain ineligible records explicitly.
def sr(path,destname,fields):
    return read('Serial','report/'+path+'.csv',destname,fields)
base='case_id profile_id city dataset n d seed truth input_mode opening'
a='status coverage_valid missed_targets true_targets precision recall returned returned_fraction online_seconds'
extra='top1_exact top1_near_optimal top1_relative_regret'
g=sr('metrics','serial_pairs.csv',base+' '+a+' '+extra+' method output comparison_view alpha charged_turns comparisons')
m={(r['case_id'],r['method'],r['comparison_view'],r['output']):r for r in g}
g=sr('native','serial_pairs.csv',base+' '+a+' method output alpha')
native={(r['case_id'],r['method'],r['output']):r for r in g}
serial=[]
def pair(left,right,view):
    assert all(left[k]==right[k] for k in base.split())
    assert left['true_targets']==right['true_targets']
    eligible=left['status']==right['status']=='completed'
    joint=eligible and left['coverage_valid']==right['coverage_valid']=='True'
    obj=dict(**keep(left,base),view=view,iq_output=left['output'],ref=right['method'],ref_output=right['output'],
             eligible=eligible, joint=joint, **paired_alpha(left['alpha'] if joint else '', right['alpha'] if joint else ''))
    for label, r in [('iq',left),('ref',right)]:
        fields=a+' '+extra+' charged_turns comparisons'
        for key,value in keep(r,fields).items():
            obj[label+'_'+key]=value
        if r['output']=='top10':
            obj['top10_can_cover']=int(r['true_targets'])<=10
        if r['output']=='empirical_ensemble' or r['output']=='certified_outer':
            obj[label+'_charged_turns'],obj[label+'_comparisons']=15,14
        elif r['output'].startswith('empirical_union_'):
            obj[label+'_charged_turns']=obj[label+'_comparisons']=r['output'][-2:]
    serial.append(obj)
g=sr('paired','serial_pairs.csv','case_id output comparison_view iq_measurement_epoch ample_measurement_epoch both_alpha_defined')
for r in g:
    assert r['iq_measurement_epoch']==r['ample_measurement_epoch']=='epoch_00001'
    pair(*(m[r['case_id'],side,r['comparison_view'],r['output']] for side in ('IQ','AMPLe')),r['comparison_view'])
    assert str(serial[-1]['joint'])==r['both_alpha_defined']
for cid in sorted({k[0] for k in native}):
    for checkpoint,view in [('14','equal_pairs'),('15','equal_turns')]:
        pair(native[cid,'IQ','empirical_ensemble'],native[cid,'AMPLe','empirical_union_'+checkpoint],view)
    pair(native[cid,'IQ','certified_outer'],native[cid,'IQ','unlearned_range_envelope'],'control')
write('serial_pairs.csv',serial)

# Five-way NYC. Keep recommendations separate from set output, also retain AMPLe prefix 14.
base='case_id family profile_id seed n d method checkpoint status'
fields=base+' charged_turns comparisons range_responses initialization_responses adaptive_comparisons opening_judgments stopping_reason requested_adaptive_questions'
g=read('NYC','report/interaction_cases.csv','nyc_interviews.csv',fields)
def ident(r):
    return (r['case_id'],r['method'],r['checkpoint'])
interviews={ident(r):keep(r,fields) for r in g}
fields='recommended_index relative_regret hit exact'
g=read('NYC','report/recommendation_cases.csv','nyc_interviews.csv',base+' '+fields)
for r in g:
    interviews[ident(r)].update(keep(r,fields))
g=read('NYC','report/timing_cases.csv','nyc_interviews.csv',base+' stage seconds')
for r in g:
    if r['stage'] in ('online_point_s','online_outer_s','online_seconds','point_output_seconds',
                      'offline_training_seconds_original','offline_training_seconds_this_call','candidate_preprocessing_seconds',
                      'feature_preprocessing_seconds','ea_verification_seconds','method_wall_s'):
        interviews[ident(r)][r['stage']]=r['seconds']
write('nyc_interviews.csv',list(interviews.values()))
fields=base+' output target_count returned false_negatives returned_fraction precision recall full_coverage topk_can_cover alpha_status'
g=read('NYC','report/set_cases.csv','nyc_sets.csv',fields)
write('nyc_sets.csv',[keep(r,fields) for r in g])
fields='case_id family protocol iq_output comparator comparator_output checkpoint eligible iq_charged_turns comparator_charged_turns joint_coverage iq_alpha comparator_alpha timing_eligible'
g=read('NYC','report/paired_cases.csv','nyc_pairs.csv',fields+' set_comparison')
write('nyc_pairs.csv',[keep(r,fields) for r in g if r['set_comparison']=='True'])

# Independent three-experiment CPU study. Full prefixes, ablations, and language control.
fields="""case_id profile_id city dataset truth regime n d seed input_mode protocol opening
view output iq_turns ref ref_turns iq_comparisons ref_comparisons same_epoch joint iq_alpha ref_alpha"""
for side in ('iq','ref'):
    fields+=' '+' '.join(side+'_'+key for key in 'coverage_valid precision recall missed_targets returned true_targets returned_fraction top1_hit regret heldout_rmse power_rmse weight_l1 online_seconds'.split())
g=read('ABC','report/paired_cases.csv','abc_pairs.csv.gz',fields)
write('abc_pairs.csv.gz',[keep(r,fields) for r in g])
fields="""case_id city truth protocol opening order epoch trusted qwen_seconds bypass_seconds
qwen_native_s bypass_native_s qwen_opening_s bypass_opening_s qwen_summary_s bypass_summary_s
qwen_applied bypass_applied qwen_opening_calls bypass_opening_calls qwen_summary_calls bypass_summary_calls
max_abs_error trace_match evidence_match top10_match point_match empirical_match outer_match decision_parity"""
g=read('ABC','report/C_runtime_pairs.csv','abc_language.csv',fields)
write('abc_language.csv',[keep(r,fields) for r in g])
# The published comparison at the serial 15-turn endpoint.
fields = """protocol city dataset truth iq_turns ref_turns ref output view eligible profiles
joint iq_lower tied iq_higher iq_alpha ref_alpha iq_full ref_full iq_precision ref_precision
iq_recall ref_recall iq_returned ref_returned iq_fraction ref_fraction iq_seconds ref_seconds"""
g=read('ABC','report/certifier_pairs.csv','cuts_15.csv',fields)
write('cuts_15.csv',[keep(r,fields) for r in g if r['protocol']=='serial' and r['ref']=='cuts_removed' and r['iq_turns']=='15'])
write('columns.csv',ledger)
print('Verified ten private input hashes and regenerated the per-case tables.')
