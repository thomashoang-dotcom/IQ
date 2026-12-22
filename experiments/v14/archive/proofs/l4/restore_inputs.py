"""Restore L4 observable matrices only if both original hashes match.

Usage: python restore_inputs.py /path/to/records /path/to/new/cache
Requires NumPy. The export used NumPy 2.4.6 on x86-64. SHA mismatches
can arise from library or CPU differences; do not use mismatching data.
This reads the notebook as data and does not execute any notebook cells.
"""
import ast, base64, hashlib, json, os, sys, zipfile
from pathlib import Path
import numpy as np

# Copyright (c) 2026 Thomas Hoang. MIT license in LICENSE-IQ.txt.
# Observable-only data law from the author's notebook, utility_compare/joint_data.py.
# Inputs come from each archived manifest. No hidden preferences are generated.
FAMILIES = ("independent", "correlated_clusters", "anti_correlated", "mixture")


def _generation_plan(n, d, seed, distribution):
    if distribution != "mixed" and distribution not in FAMILIES:
        raise ValueError("distribution must be mixed or one of " + ", ".join(FAMILIES))
    streams = np.random.SeedSequence([seed, 18317]).spawn(5)
    hyper, latent_rng, independent, noise, row_rng = map(np.random.default_rng, streams)
    family = str(hyper.choice(FAMILIES)) if distribution == "mixed" else distribution
    k = min(d, int(hyper.integers(2, 17)))
    alpha = np.exp(hyper.normal(.25, .6, size=d))
    beta = np.exp(hyper.normal(.25, .6, size=d))
    clusters = hyper.integers(0, k, size=d)
    flips = hyper.random(d) < float(hyper.uniform(.1, .45))
    noise_scale = np.exp(hyper.normal(-3., .55, size=d))
    latent_alpha, latent_beta = float(np.exp(hyper.normal())), float(np.exp(hyper.normal()))
    latent = latent_rng.beta(latent_alpha, latent_beta, size=(n, k))
    base = row_rng.random((n, 1))
    anti_sign = hyper.random(d) < .5
    anti_sign[0] = False
    mixture_probability = float(hyper.uniform(.2, .8))
    mixture_rows = row_rng.random(n) < mixture_probability
    plan = {"family": family, "alpha": alpha, "beta": beta, "clusters": clusters,
            "flips": flips, "noise_scale": noise_scale, "latent": latent, "base": base,
            "anti_sign": anti_sign, "mixture_rows": mixture_rows,
            "independent_rng": independent, "noise_rng": noise}
    metadata = {"selected_family": family, "requested_distribution": distribution,
                "cluster_count": k, "latent_alpha": latent_alpha, "latent_beta": latent_beta,
                "mixture_probability": mixture_probability,
                "noise_scale_min": float(noise_scale.min()), "noise_scale_max": float(noise_scale.max()),
                "generator_seed": seed, "stream_namespace": 18317}
    parameters = {name: plan[name] for name in ("alpha", "beta", "clusters", "flips", "noise_scale", "anti_sign")}
    return plan, metadata, parameters


def _blocks(plan, n, d, block_rows):
    family = plan["family"]
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        shape = (stop-start, d)
        if family in {"independent", "mixture"}:
            independent = plan["independent_rng"].beta(plan["alpha"], plan["beta"], size=shape)
        if family in {"correlated_clusters", "mixture"}:
            values = plan["latent"][start:stop, plan["clusters"]]
            correlated = np.where(plan["flips"][None, :], 1.-values, values)
            correlated = np.clip(correlated + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        if family == "independent":
            block = independent
        elif family == "correlated_clusters":
            block = correlated
        elif family == "anti_correlated":
            base = np.broadcast_to(plan["base"][start:stop], shape)
            block = np.where(plan["anti_sign"][None, :], 1.-base, base)
            block = np.clip(block + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        else:
            block = np.where(plan["mixture_rows"][start:stop, None], independent, correlated)
        yield start, np.asarray(block, dtype=np.float64)


def hash_array(x):
    digest = hashlib.sha256()
    for start in range(0, len(x), 64):
        digest.update(np.ascontiguousarray(x[start:start+64], dtype='<f8').tobytes())
    return digest.hexdigest()


def restore(z, case, dest):
    raw = lambda name: z.read(case + '/' + name)
    identity = json.loads(raw('new_recovery_manifest.json'))
    for name in ('data_manifest.json','query_history.json','initial_preferences.json','new_state.json'):
        if hashlib.sha256(raw(name)).hexdigest() != identity['files'][name]:
            raise ValueError(f'{case}: corrupt {name}')
    data, state, initial, history = [json.loads(raw(k+'.json')) for k in
                                     ('data_manifest','new_state','initial_preferences','query_history')]
    n, d, seed = (data[k] for k in ('n','d','seed'))
    expected = data['numeric_sha256']
    if not (expected == data['text_extracted_sha256'] == identity['catalog_numeric_sha256']
            and data['complete'] and seed == state['case_streams']['catalog_seed']):
        raise ValueError(f'{case}: inconsistent manifest')
    pairs = [(r['pair'],r['choice']) for r in history[1:]]
    if len(pairs) != 14 or pairs != [(r['pair'],r['choice']) for r in state['trace']]:
        raise ValueError('transcript mismatch')
    pref=state['parsed_preferences']
    if not (pref['input']==initial['text'] and initial['question_cost']==0
            and len(pref['constraints'])==state['applied_preferences']['mass_orders']
            and len(pref['curvature'])==state['applied_preferences']['curvature']
            and state['certificate']['literal_evidence_counts']==state['applied_preferences']):
        raise ValueError('opening mismatch')
    info=dict(case=case,n=n,d=d,catalog_seed=seed,numeric_sha256=expected,
              range=state['power_range'],opening=pref['input'],
              orders=[[int(c['more'].split('_')[-1]),int(c['less'].split('_')[-1])] for c in pref['constraints']],
              curvature=[[int(c['attribute'].split('_')[-1]),c['direction']] for c in pref['curvature']],
              transcript=[dict(i=a,j=b,answer=v) for (a,b),v in pairs],
              wins=[[a,b] if v==1 else [b,a] for (a,b),v in pairs if v],
              ties=[[a,b] for (a,b),v in pairs if not v])
    (dest/(case+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    if data['distribution'] != 'mixed' or data['block_rows'] != 64:
        raise ValueError('unexpected input generation settings')
    return materialize(info, dest, data['generator'])


def materialize(info, dest, generator=None):
    """Restore only observable data. Accept a matrix only if its digest matches."""
    case, n, d, seed, expected = (info[k] for k in ('case','n','d','catalog_seed','numeric_sha256'))
    plan, md, _ = _generation_plan(n,d,seed,'mixed')
    out=dest/(case+'.npy')
    tmp=dest/(case+'.part')
    if out.exists():
        digest=hash_array(np.load(out,mmap_mode='r',allow_pickle=False))
    else:
        x=np.lib.format.open_memmap(tmp,mode='w+',dtype='<f8',shape=(n,d))
        for i,block in _blocks(plan,n,d,64):
            x[i:i+len(block)]=block
        x.flush()
        digest=hash_array(x)
        del x
        if digest==expected: os.replace(tmp,out)
        else: tmp.unlink()
    if generator is not None and any(generator[k] != v for k,v in md.items()):
        raise ValueError(f'{case}: unexpected generator metadata')
    print(case,md['selected_family'], 'verified' if digest==expected else 'MISMATCH',flush=True)
    return digest==expected


if __name__=='__main__':
    records,dest=map(Path,sys.argv[1:3]); dest.mkdir(parents=True,exist_ok=True)
    nb=json.loads(next(records.glob('IOD_New_System_Complete_Updated_v4*.ipynb')).read_text())
    tree=ast.parse(''.join(nb['cells'][4]['source']))
    node=next(s for s in tree.body if isinstance(s,ast.Assign) and s.targets[0].id=='SOURCE_PAYLOAD')
    payload=json.loads(ast.literal_eval(node.value.args[0]))
    src=base64.b64decode(payload['utility_compare/joint_data.py'])
    if hashlib.sha256(src).hexdigest()!='cfc043f996d9e80c3d4a429a28403523e93c13e93a7f048b24b2382aa2a8f4e1':
        raise ValueError('wrong data generator')
    import inspect
    reference={s.name:ast.get_source_segment(src.decode(),s) for s in ast.parse(src).body if isinstance(s,ast.FunctionDef)}
    for f in [_generation_plan, _blocks]:
        if inspect.getsource(f).strip()!=reference[f.__name__].strip():
            raise ValueError('data generator changed')
    (source_zip,) = records.glob('iod_complete_updated_v4_results*.zip')
    with zipfile.ZipFile(source_zip) as archive:
        cases=[f"case_n{n}_d{d}_seed42" for d in [500,1000,5000] for n in [5000,10000,15000]]
        if not all([restore(archive,case,dest) for case in cases]):
            raise SystemExit('Only use matrices whose hashes match both manifest entries.')
