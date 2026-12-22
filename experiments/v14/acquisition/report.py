"""Verify outcome ledgers. Recompute paired metrics only on valid denominators."""
import csv,sys,collections
from pathlib import Path
from statistics import mean,median
from certify import np,json,gzip,root,digest,sha
from ablate import iq,near,metrics

def save_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)

def mask(n,ids):
    m=np.zeros(n,bool)
    m[ids]=True
    assert np.flatnonzero(m).tolist()==ids
    return m

def alpha(truth,m):
    t=near(truth)
    assert np.all(m[t])
    return float(max(0.,np.max(truth.max()-1.05*truth[m & ~t],initial=0.)))

def group(rows,keys):
    groups=collections.defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    for k,values in sorted(groups.items()):yield dict(zip(keys,k)),values

def main(dest):
    manifest=json.loads((root/'fixtures'/'manifest.json').read_text())
    meta=json.loads((dest/'environment.json').read_text())
    assert meta['script_sha256']==sha((root/'ablate.py').read_bytes())
    assert meta['manifest_sha256']==sha((root/'fixtures'/'manifest.json').read_bytes())
    proofs=json.loads(gzip.decompress((dest/'proofs.json.gz').read_bytes()))['cases']
    assert len(proofs)==18
    values=[];paired=[];sensitivity=[];parity=[]
    for m in manifest['cases']:
        s=m['case'];key=s['case_id']
        path=root/'fixtures'/(key+'.npz')
        assert sha(path.read_bytes())==m['fixture_sha256']
        with np.load(path,allow_pickle=False) as data:x=dict(data)
        a=json.loads((dest/'cases'/(key+'.json')).read_text())
        assert a['case']==s
        records=a['arms']
        assert len(records)==8
        y=x['scores']; t=near(y)
        base=dict(case_id=key,dataset=s['city'],truth=s['truth'],seed=s['seed'],d=s['d'],n=s['n'])
        for name,r in records.items():
            assert r['charged_turns']==(1 if name=='prior' else 15)
            assert len(r['transcript'])==len(r['fits'])==r['comparisons']==r['charged_turns']-1
            assert len({tuple(sorted((i,j))) for i,j,_ in r['transcript']})==r['comparisons']
            for i,j,u in r['transcript']:
                assert 0<=i<len(y) and 0<=j<len(y) and i!=j
                assert u==(0 if abs(y[i]-y[j])<=1e-12 else int(np.sign(y[i]-y[j])))
            if name in ('reinforce','fixed12','fixed80'):
                assert x['transcript'].tolist()==r['transcript']
                parity.append(dict(**base,arm=name,**{k:v for k,v in r.items() if k.startswith('archive_')}))
            if name in ('reinforce','fixed12'):
                assert r['archive_transcript'] and r['archive_point'] and r['archive_empirical']
                assert r['archive_score_error']<1e-10
            w,p=np.array(r['w']),np.array(r['p'])
            assert abs(w.sum()-1)<1e-10 and min(w)>=0 and min(p)>=.5 and max(p)<=1.5
            pt=near(iq.score_values(x['features'],w,p))
            assert np.array_equal(pt,mask(len(y),r['point']['ids']))
            assert np.all(~pt|mask(len(y),r['empirical']['ids']))
            if 'graph' in r:
                assert r['fallback_count']==0
        assert records['fixed12']['score_digest']==records['fixed80']['score_digest']
        for k in ('fixed12','fixed80'):
            assert records[k]['point']==records['reinforce']['point']
        lo=set(records['fixed12']['empirical']['ids'])
        hi=set(records['fixed80']['empirical']['ids'])
        sensitivity.append(dict(**base,member_score_rmse=a['member_score_rmse'],member_score_sd_mae=a['member_score_sd_mae'],
            fixed_empirical_changed=int(lo!=hi),symmetric_difference=len(lo^hi),jaccard=len(lo&hi)/len(lo|hi),
            adaptive_transcript_changed=int(records['reinforce']['transcript']!=records['reinforce80']['transcript']),
            adaptive_point_changed=int(records['reinforce']['point']['ids']!=records['reinforce80']['point']['ids']),
            adaptive_empirical_changed=int(records['reinforce']['empirical']['ids']!=records['reinforce80']['empirical']['ids'])))
        for output in ['point','empirical']+(['verified_outer'] if key in proofs else []):
            masks={}
            source=proofs[key] if output=='verified_outer' else records
            for name,r in source.items():
                if output=='verified_outer':
                    assert r['transcript']==digest([] if name=='no_feedback' else records[name]['transcript'])
                    raw=r
                    details={k:r[k] for k in ('additional','range_size','verifier_seconds')}
                    details['proof_count']=len(r['obj']['proofs'])
                else:
                    raw=r[output]
                    details={k:r[k] for k in ('charged_turns','ties','volunteered','top1_hit','top1_exact','regret',
                        'probe_rmse','weight_l1','power_rmse','point_fail','ensemble_fail','last_fail','score_sd',
                        'fit_seconds','point_seconds','acquisition_seconds','point_online_seconds',
                        'empirical_online_seconds','graph','fallback_count') if k in r}
                masks[name]=v=mask(len(y),raw['ids'])
                scored=metrics(t,v)
                if output=='verified_outer':
                    assert scored['full']
                else:
                    assert raw==scored
                del scored['ids']
                values.append(dict(**base,output=output,arm=name,targets=int(t.sum()),**scored,**details))
            rivals=['random','entropy','gap_sd','reinforce80']
            comparisons=[('reinforce',k) for k in rivals]
            comparisons+=([('reinforce','no_feedback')] if output=='verified_outer' else [('fixed12','fixed80')])
            for l,r in comparisons:
                u,v=masks[l],masks[r]
                yes_u=bool(u[t].all());yes_v=bool(v[t].all())
                both=yes_u and yes_v
                al=ar=order=None
                if both:
                    al,ar=alpha(y,u),alpha(y,v)
                    order='lower' if al<ar-1e-12 else 'higher' if al>ar+1e-12 else 'tied'
                paired.append(dict(**base,output=output,left=l,right=r,left_full=yes_u,right_full=yes_v,
                    reason='' if both else ('both missed' if not yes_u and not yes_v else ('right missed' if yes_u else 'left missed')),
                    joint=both,alpha_left=al,alpha_right=ar,alpha_order=order,
                    f1_delta=metrics(t,u)['f1']-metrics(t,v)['f1'],size_delta=int(u.sum())-int(v.sum())))
    summary=[]
    for keys,rows in group(values,['d','output','arm']):
        stats=dict(cases=len(rows),covered=sum(r['full'] for r in rows),misses=sum(r['misses'] for r in rows))
        for k in ('top1_hit','point_fail','ensemble_fail','last_fail','ties','proof_count'):
            if rows[0].get(k) is not None:stats[k]=sum(r[k] for r in rows)
        for k in ('size','targets','precision','recall','f1','fraction','regret','probe_rmse','weight_l1',
                  'power_rmse','score_sd','additional','range_size'):
            if k in rows[0]:stats[k]=mean(float(r[k]) for r in rows)
        for k in ('point_online_seconds','empirical_online_seconds','fit_seconds','verifier_seconds'):
            if k in rows[0]:stats['median_'+k]=median(r[k] for r in rows)
        summary.append(dict(**keys,**stats))
    alpha_summary=[]
    for keys,rows in group(paired,['dataset','truth','output','left','right']):
        good=[r for r in rows if r['joint']]
        assert len(rows)==3
        count=lambda o:sum(r['alpha_order']==o for r in good)
        avg=lambda k:mean(r[k] for r in good) if good else None
        alpha_summary.append(dict(**keys,eligible=len(rows),joint=len(good),mean_left=avg('alpha_left'),mean_right=avg('alpha_right'),
                                  lower=count('lower'),tied=count('tied'),higher=count('higher')))
    contrasts=[]
    for keys,pairs in group(paired,['d','output','left','right']):
        for by in ['session','matrix']:
            for metric in ('f1_delta','size_delta'):
                diff=([z[metric] for z in pairs] if by=='session' else
                      [mean(v[metric] for v in vals) for _,vals in group(pairs,['dataset','seed'])])
                contrasts.append(dict(**keys,unit=by,metric=metric,n=len(diff),mean_delta=mean(diff),median_delta=median(diff),
                    lower=sum(v<-1e-12 for v in diff),tied=sum(abs(v)<=1e-12 for v in diff),higher=sum(v>1e-12 for v in diff)))
    for k,rows in dict(summary=summary,outcomes=values,paired=paired,paired_alpha=alpha_summary,contrasts=contrasts,
                       sensitivity=sensitivity,archive_parity=parity).items():
        save_csv(dest/(k+'.csv'),rows)
    print(len(manifest['cases']),'cases,',len(values),'arm/output records,',len(paired),'paired outcomes verified')
    assert len(values)==492 and len(paired)==330

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]))
