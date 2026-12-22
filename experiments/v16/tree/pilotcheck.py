"""Independent pilot replay, isolated so the v15 128-row specialization cannot affect NYC 2024."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import statistics,json
import run as main
import pilot as p
from pilot import np,load,digest,file_hash
from functools import lru_cache
from check import read_csv,range_mask,witness
from finish_check import Checker
from run import report

def verify(dest,write=False):
    dest=dest/'pilot'
    env=load(dest/'environment.json')
    assert env['program']==file_hash(Path(p.__file__))
    assert env['wrapper']==file_hash(p.CERT/'verify23.py')
    assert env['bench']==file_hash(p.HOME/'bench.py')
    assert env['leaf']==8
    for f,sha in env['input_sha256'].items():
        assert file_hash(p.SRC/f)==sha
    X=load(p.SRC/'fixture.json')['X']
    U=np.array(X)
    rank=np.argsort(U.mean(1),kind='stable')[::-1].tolist()
    q=max(range(len(X)),key=lambda i:min(X[i]))
    values=p.v.bounds(X)
    prior=range_mask(load(p.CERT/'measured/range.gz')['proofs'],values,q)
    assert len(prior)==63
    sky=[i for i,x in enumerate(X) if not any(all(a>=b for a,b in zip(y,x)) and y!=x for y in X)]
    checker=Checker(X,sky)
    candidates=[{q},set(sky)]
    tree,identity=main.cells(X,prior,8)
    @lru_cache(None)
    def lookup(h,P,w):
        return sorted(witness((P,w),values,h))
    units=p.histories()[:1] if env['smoke'] else p.histories()
    assert env['transfer_ids']==[c['label'] for c in units]
    data=read_csv(dest/'trials.csv')
    assert len(data)==len(units)*env['reps']*3
    setup=[]
    prep={}
    for cpu in env['cpus']:
        rec=load(dest/f'preparation-{cpu}.json')
        assert rec['cpu']==cpu and rec['index']==identity and rec['nodes']==len(tree)
        assert rec['range_info']['range_kept']==rec['range_info']['range_possible']==len(prior)
        assert rec['tree_s']>0 and rec['tree_bytes']>0
        assert abs(rec['common_s']-sum(rec[k] for k in ('catalog_s','range_s','cover_s')))<1e-8
        prep[cpu]=rec
        setup.append({k:rec[k] for k in ('cpu','nodes','tree_s','tree_bytes','catalog_s','range_s','cover_s','common_s')})
    report(dest/'setup.csv',setup,write)
    counts=['node_tests','node_cuts','node_failed','node_removed','row_tests','row_cuts','row_failed','row_open','profiles','row_removed','initial_open','new_w','new_e','size','unresolved']
    times=['lp_s','check_s','witness_s','base_s','refine_s','cached_s','cold_sum_s']
    summary=[]
    results={}
    for i,c in enumerate(units):
        label=c['label']
        cpu=env['cpus'][i%len(env['cpus'])]
        for arm in p.b.ARMS:
            obj=load(dest/f'{label}_{arm}.json.gz')
            ct,ids=main.audit(X,U,prior,rank,c['history'],arm,tree,candidates,lookup,checker,obj)
            for j,_ in c['ids']:
                assert sorted(ids)==load(p.CERT/f'measured/record{j:03d}.gz')['ceiling_high']['kept']
            results[label,arm]=ids
            trials=[r for r in data if r['arm']==arm and r['history']==label]
            assert sorted(int(r['rep']) for r in trials)==list(range(1,env['reps']+1))
            for t in trials:
                assert digest(obj)==t['proof'] and cpu==int(t['cpu'])
                pos=int(t['position'])-1
                assert 0<=pos<3 and p.b.arms(i,int(t['rep'])-1)[pos]==arm
                assert all(int(t[k])==ct[k] for k in counts)
                assert all(float(t[k])>=0 for k in times)
                assert abs(float(t['cached_s'])-float(t['base_s'])-float(t['refine_s']))<1e-8
                tree_s=prep[cpu]['tree_s'] if arm=='tree' else 0.
                assert abs(float(t['cold_sum_s'])-float(t['cached_s'])-prep[cpu]['common_s']-tree_s)<1e-8
            summary.append(dict(history=label,cases='|'.join(cid for _,cid in c['ids']),arm=arm,exact=1,
                **{k:ct[k] for k in counts},internal_probes=ct['node_tests']-ct['leaf_probes'],leaf_probes=ct['leaf_probes'],
                leaf_cuts=ct['leaf_cuts'],failed_leaf_probes=ct['leaf_probes']-ct['leaf_cuts'],
                pooled_leaf_row_tests=ct['row_tests'] if arm=='tree' else 0,proof_leaves=ct['proof_leaves'],
                refinement_boxes=int(trials[0]['boxes']),peak_worker_kib=max(int(t['peak_rss_kib']) for t in trials),
                **{k:statistics.median(float(t[k]) for t in trials) for k in times}))
    report(dest/'summary.csv',summary,write)
    totals=[]
    timing={(r['history'],r['arm']):r['cached_s'] for r in summary}
    for arm in p.b.ARMS:
        rows=[r for r in summary if r['arm']==arm]
        tab=dict(dataset='NYC_2023',arm=arm,histories=len(rows))
        for k in counts+['internal_probes','leaf_probes','leaf_cuts','failed_leaf_probes','pooled_leaf_row_tests','proof_leaves']+times:
            tab[k]=sum(row[k] for row in rows)
        tab['all_tests']=tab['node_tests']+tab['row_tests']
        tab['iq_faster']=sum(timing[r['history'],'ceiling']<r['cached_s'] for r in rows)
        tab['median_build_s']=statistics.median(r['tree_s'] for r in setup) if arm=='tree' else 0.
        tab['index_bytes']=setup[0]['tree_bytes'] if arm=='tree' else 0
        totals.append(tab)
    report(dest/'totals.csv',totals,write)
    raw=load(p.SRC/'interviews.json')
    quality=[]
    for unit in units:
        for j,case in unit['ids']:
            r=raw[j]
            assert r['id']==case and r['history']==unit['history']
            score=np.asarray(r['scores'])
            delta=score.max()-1.05*score
            target=set(np.flatnonzero(delta<=1e-12))
            tag=unit['label']
            joint=all(target<=results[tag,key] for key in p.b.ARMS)
            for arm in p.b.ARMS:
                ids=results[tag,arm]
                hits=len(target&ids)
                margin=max(0.,max((delta[i] for i in ids-target),default=0.)) if joint else ''
                quality.append(dict(dataset='NYC_2023',case=case,history=tag,truth=r['truth'],arm=arm,turns=15,
                    range_responses=1,comparisons=14,opening=0,targets=len(target),retained=len(ids),fraction=len(ids)/len(X),
                    recall=hits/len(target),precision=hits/len(ids),misses=len(target)-hits,joint=int(joint),alpha=margin))
    report(dest/'quality.csv',quality,write)
    paired=[]
    for truth in ('linear','nonlinear'):
        sub=[r for r in quality if r['arm']=='ceiling' and r['truth']==truth]
        if not sub:continue
        vals=[r['alpha'] for r in sub if r['joint']]
        paired.append(dict(dataset='NYC_2023',truth=truth,eligible=len(sub),joint=len(vals),
            common_alpha=statistics.mean(vals) if vals else '',lower=0,tie=len(vals),higher=0))
    report(dest/'paired_alpha.csv',paired,write)
    print('NYC 2023 pilot verified on',len(units),'distinct entropy histories. Exact IDs agree across all three arms.')
if __name__=='__main__':verify(Path(sys.argv[1]),'--write' in sys.argv[2:])
