"""Run and verify the v16 fixed-corner comparison. No network or GPU is needed."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse, statistics, json, os, subprocess
from collections import Counter
from functools import lru_cache
import bench, sensitivity, construction
from bench import HOME, NYC, np, file_hash, digest, csv_save, load
from check import check_cut, witness, read_csv, range_mask, masses, floor_power
from finish_check import inputs,pairs,Checker

def report(dest,records,write):
    if write:csv_save(dest,records)
    table=read_csv(dest)
    assert len(table)==len(records),str(dest)
    for saved,row in zip(table,records):
        assert saved.keys()==row.keys()
        for k,v in row.items():
            if k in ('alpha','common_alpha') and v!='':
                # Different libm implementations may round real powers differently.
                assert abs(float(saved[k])-float(v))<=1e-12
            else:
                assert saved[k]==str(v),(dest,k,saved[k],v)

def cells(X,prior,leaf):
    # Independent construction with Python ordering. No calls to the benchmark builder.
    tree={}
    def visit(ids,key):
        corner=[max(ids,key=lambda i:X[i][j]) for j in range(4)]
        spread=[X[corner[j]][j]-min(X[i][j] for i in ids) for j in range(4)]
        split=len(ids)>leaf
        tree[key]=(np.array(ids),corner,split)
        if split:
            j=max(range(4),key=spread.__getitem__)
            seq=sorted(ids,key=lambda i:X[i][j])
            visit(seq[len(ids)//2:],2*key+1)
            visit(seq[:len(ids)//2],2*key)
    visit(sorted(prior),1)
    identity=digest([[k,node[0].tolist(),node[1]] for k,node in tree.items()])
    return tree,identity

def audit(X,U,prior,rank,history,arm,tree,rivals,lookup,checker,obj):
    assert len(history)==14
    choices=pairs(history)
    assert len(set(tuple(sorted(x)) for x in choices))==14
    kept=np.zeros(len(X),bool)
    kept[sorted(prior)]=True
    seen=np.zeros(len(X),bool)
    records=iter(obj['events'])
    ct=Counter()
    for phase in [0,1]:
        def replay(kind,key,corner=None):
            st,what,x,act,*extra=next(records)
            assert st==phase and what==kind and key==x
            ct[kind+'_tests']+=1
            if act=='exclude':
                cut,allocation,lam,count=extra
                if kind=='node':
                    assert cut==corner
                elif arm!='ceiling':assert cut==[key]*4
                units=masses(allocation)
                assert set(units)<=rivals[phase]
                bound=check_cut(X,history,cut,units,lam)
                if kind=='row':assert all(X[key][j]<=bound[j] for j in range(4))
                discard=kept & np.all(U<=bound,axis=1)
                assert not (seen & discard).any()
                assert int(discard.sum())==count and count>0
                if kind=='node':
                    block=tree[key][0]
                    assert np.all(~kept[block] | discard[block])
                kept[discard]=False
                ct[kind+'_cuts']+=1
                ct[kind+'_removed']+=count
                return True
            ct[kind+'_failed']+=1
            if act=='witness':
                assert kind=='row'
                p,w=extra[0]
                member=lookup(tuple(map(tuple,history)),tuple(p),tuple(w))
                assert key in member
                assert kept[member].all()
                seen[member]=True
                ct['profiles']+=1
            else:
                assert act=='open' and not extra
                if kind=='row':ct['row_open']+=1
            return False
        if arm.startswith('tree'):
            def verify_node(key):
                ids,corner,split=tree[key]
                if not kept[ids].any():return
                if not seen[ids].any():
                    ok=replay('node',key,corner)
                    if not split:
                        ct['leaf_probes']+=1
                        ct['leaf_cuts']+=int(ok)
                    if ok:return
                if split:
                    verify_node(2*key+1)
                    verify_node(2*key)
            verify_node(1)
        for x in rank:
            if kept[x] and not seen[x]:
                replay('row',x)
    assert next(records,None) is None
    assert np.flatnonzero(kept).tolist()==obj['kept']
    assert np.flatnonzero(seen).tolist()==obj['witnessed']
    remain=set(obj['kept'])
    possible=set(obj['witnessed'])
    assert possible<=remain
    ct['initial_open']=len(remain-possible)
    for kind,x,*data in obj['finish']:
        assert x in remain-possible
        if kind=='w':
            checker.witness(x,choices,*data)
            possible.add(x)
            ct['new_w']+=1
        else:
            assert kind=='e'
            leaves,_=checker.exclude(x,choices,data[0])
            ct['proof_leaves']+=leaves
            remain.remove(x)
            ct['new_e']+=1
    assert sorted(remain)==obj['end'] and sorted(possible)==obj['end_witnessed']
    ct['size']=len(remain)
    ct['unresolved']=len(remain-possible)
    assert ct['unresolved']==0
    assert ct['node_removed']+ct['row_removed']+ct['new_e']+len(remain)==len(prior)
    return ct,remain

def verify(path,write=False):
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    env=load(path/'environment.json')
    assert env['program']==file_hash(HOME/'bench.py')
    assert env['leaf']==8
    for f,h in env['files'].items():assert file_hash(NYC/f)==h
    tags=bench.histories()[:1] if env['smoke'] else bench.histories()
    assert env['tags']==tags
    X,H=inputs()
    U=np.asarray(X)
    rank=np.argsort(U.mean(1),kind='stable')[::-1].tolist()
    V=[[tuple(floor_power(v,k,32) for k in (1,2,3)) for v in x] for x in X]
    q=max(range(len(X)),key=lambda i:min(X[i]))
    prior=range_mask(load(NYC/'results/range.json.gz'),V,q)
    reference=load(NYC/'finish/proofs.json.gz')
    assert reference['sets']['73141-linear']==reference['sets']['73141-nonlinear']
    checker=Checker(X,reference['cover'])
    rivals=[{q},set(reference['cover'])]
    @lru_cache(None)
    def lookup(h,p,w):
        return sorted(witness((p,w),V,h))
    report(path/'construction.csv',construction.test(),write)
    results={}
    totals=[]
    ctfields=['node_tests','node_cuts','node_failed','node_removed','row_tests','row_cuts','row_failed','row_open','profiles','row_removed','initial_open','new_w','new_e','size','unresolved']
    timing=['lp_s','check_s','witness_s','base_s','refine_s','cached_s','cold_sum_s']
    for extra in [False,True]:
        dest=path/'sensitivity' if extra else path
        arms=list(bench.ARMS)
        layout={'tree':8}
        if extra:
            spec=load(dest/'design.json')
            assert spec['program']==file_hash(HOME/'sensitivity.py')
            assert spec['leaf_sizes']==[2,32,128] and spec['reps']==env['reps']
            layout={f'tree{i}':i for i in spec['leaf_sizes']}
            arms=list(layout)
        indices={name:cells(X,prior,leaf) for name,leaf in layout.items()}
        meta={cpu:load(dest/f'preparation-{cpu}.json') for cpu in env['cpus']}
        raw=read_csv(dest/'trials.csv')
        assert len(raw)==len(arms)*env['reps']*len(tags)
        setup=[]
        for cpu,p in meta.items():
            assert p['cpu']==cpu
            assert p['range_info']['range_kept']==p['range_info']['range_possible']==len(prior)
            assert abs(p['common_s']-sum(p[f] for f in ('catalog_s','range_s','cover_s')))<1e-8
            for name,leaf in layout.items():
                ix=p['indices'][str(leaf)] if extra else p
                tree,sig=indices[name]
                assert ix['index']==sig and len(tree)==ix['nodes']
                assert ix['tree_bytes']>0 and ix['tree_s']>0
                setup.append(dict(cpu=cpu,arm=name,leaf=leaf,nodes=len(tree),
                    catalog_s=p['catalog_s'],range_s=p['range_s'],cover_s=p['cover_s'],
                    common_s=p['common_s'],tree_s=ix['tree_s'],tree_bytes=ix['tree_bytes']))
        report(dest/'setup.csv',setup,write)
        summary=[]
        for index,tag in enumerate(tags):
            cpu,={int(r['cpu']) for r in raw if r['history']==tag}
            for name in arms:
                data=load(dest/f'{tag}_{name}.json.gz')
                tree=indices[name][0] if name in indices else None
                ct,ret=audit(X,U,prior,rank,H[tag],name,tree,rivals,lookup,checker,data)
                assert sorted(ret)==reference['sets'][tag]['kept']
                results[tag,name]=ret
                tests=[r for r in raw if r['history']==tag and r['arm']==name]
                assert sorted(int(t['rep']) for t in tests)==list(range(1,env['reps']+1))
                prep=meta[cpu]
                tree_time=(prep['indices'][str(layout[name])]['tree_s'] if extra else prep['tree_s']) if name in layout else 0.
                for r in tests:
                    a=int(r['rep'])-1
                    pos=int(r['position'])-1
                    expected=bench.arms(index,a) if not extra else [f'tree{i}' for i in sensitivity.order(index,a)]
                    assert pos in range(3) and expected[pos]==name
                    assert digest(data)==r['proof']
                    assert all(int(r[k])==ct[k] for k in ctfields)
                    assert all(float(r[k])>=0 for k in timing)
                    assert abs(float(r['cached_s'])-float(r['base_s'])-float(r['refine_s']))<1e-8
                    assert abs(float(r['cold_sum_s'])-float(r['cached_s'])-prep['common_s']-tree_time)<1e-8
                row=dict(history=tag,arm=name,leaf_limit=layout.get(name,0),exact=1,
                         **{k:ct[k] for k in ctfields},internal_probes=ct['node_tests']-ct['leaf_probes'],
                         leaf_probes=ct['leaf_probes'],leaf_cuts=ct['leaf_cuts'],
                         failed_leaf_probes=ct['leaf_probes']-ct['leaf_cuts'],
                         pooled_leaf_row_tests=ct['row_tests'] if tree else 0,proof_leaves=ct['proof_leaves'],
                         refinement_boxes=int(tests[0]['boxes']),peak_worker_kib=max(int(t['peak_rss_kib']) for t in tests),
                         **{s:statistics.median(float(t[s]) for t in tests) for s in timing})
                summary.append(row)
            print('Verified',tag,*arms,len(ret),'IDs and all witnesses',flush=True)
        report(dest/'summary.csv',summary,write)
        for name in arms:
            rows=[s for s in summary if s['arm']==name]
            total=dict(batch='sensitivity' if extra else 'main',arm=name,histories=len(rows))
            for key in ctfields+['internal_probes','leaf_probes','leaf_cuts','failed_leaf_probes','pooled_leaf_row_tests','proof_leaves']+timing:
                total[key]=sum(r[key] for r in rows)
            total['all_tests']=total['node_tests']+total['row_tests']
            sizes=[r for r in setup if r['arm']==name]
            total['median_build_s']=statistics.median(r['tree_s'] for r in sizes) if sizes else 0.
            total['index_bytes']=max((r['tree_bytes'] for r in sizes),default=0)
            totals.append(total)
    report(path/'totals.csv',totals,write)
    # Evaluation occurs strictly after replay. One shared history has two distinct oracles.
    profile=load(NYC/'evaluation.json')
    score=[]
    alpha=[]
    for key,rec in sorted(profile.items()):
        tag=rec['history'].replace('73141-nonlinear','73141-linear')
        if tag not in tags:continue
        truth=rec['history'].split('-')[-1]
        utility=U**rec['powers']@np.asarray(rec['weights'])
        delta=utility.max()-1.05*utility
        T=set(np.flatnonzero(delta<=1e-12))
        assert T==set(rec['targets'])
        joint=all(T<=results[tag,r['arm']] for r in totals)
        for r in totals:
            name=r['arm']
            ids=results[tag,name]
            hits=len(T&ids)
            margin=max(0.,max((delta[i] for i in ids-T),default=0.)) if joint else ''
            score.append(dict(dataset='NYC_2024',case=key,history=tag,truth=truth,arm=name,turns=15,
                range_responses=1,comparisons=14,opening=0,targets=len(T),retained=len(ids),fraction=len(ids)/len(X),
                recall=hits/len(T),precision=hits/len(ids),misses=len(T)-hits,joint=int(joint),alpha=margin))
    report(path/'quality.csv',score,write)
    for truth in ['linear','nonlinear']:
        rows=[s for s in score if s['truth']==truth and s['arm']=='ceiling']
        if not rows:continue
        valid=[r for r in rows if r['joint']]
        alpha.append(dict(dataset='NYC_2024',truth=truth,eligible=len(rows),joint=len(valid),
            common_alpha=statistics.mean(r['alpha'] for r in valid) if valid else '',
            lower=0,tie=len(valid),higher=0))
    report(path/'paired_alpha.csv',alpha,write)
    print('All checked configurations agree exactly. Paired evaluation:',alpha)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    p.add_argument('--smoke',action='store_true',help='One history and one repetition per arm.')
    a=p.parse_args()
    if a.run:
        if not a.out or a.out.exists():p.error('Provide --out with a fresh directory.')
        bench.launch(a.out,workers=a.workers,smoke=a.smoke)
        sensitivity.launch(a.out)
        subprocess.run([sys.executable,'-B',str(HOME/'pilot.py'),str(a.out)],check=True)
        verify(a.out,write=True)
        subprocess.run([sys.executable,'-B',str(HOME/'pilotcheck.py'),str(a.out),'--write'],check=True)
    else:
        verify(a.out or HOME/'measured')
        subprocess.run([sys.executable,'-B',str(HOME/'pilotcheck.py'),str(a.out or HOME/'measured')],check=True)
