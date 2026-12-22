"""Rebuild all measured transfer tables. Does not call the learner or simulator interactively."""
import csv,io,statistics,itertools,argparse,math
from collect import case,root,lib,np,user,design,sha,digest,load,iq,base,Path,save
tol=1e-12
mean=statistics.mean
median=statistics.median
def check_item(folder,index,a,turns,records,stats):
    X,w,p,scores,probe,m,truth,seed=case(index)
    assert (a['index'],a['seed'],a['truth'],a['learner'])==(index,seed,truth,m['learner'])
    assert np.allclose(a['W'],w,atol=tol,rtol=0) and np.allclose(a['P'],p,atol=tol,rtol=0)
    assert np.allclose(scores,a['scores'],atol=tol,rtol=0)
    scores=np.asarray(a['scores'])
    t=1.05*scores>=np.max(scores)-tol
    assert np.any(t)
    # Independent scalar evaluation of the simulator's vectorized utility and all targets.
    oracle=[math.fsum(float(wj)*math.pow(float(z),float(pj)) for z,wj,pj in zip(row,w,p)) for row in X]
    assert np.allclose(oracle,scores,atol=tol,rtol=0)
    assert [i for i,y in enumerate(oracle) if 1.05*y>=max(oracle)-tol]==np.flatnonzero(t).tolist()
    stats.setdefault('targets',{})[index]=tuple(np.flatnonzero(t))
    arms=design['arms']
    assert list(a['results'])==arms[index%3:]+arms[:index%3]
    respond=user(scores)
    for name,r in a['results'].items():
        h=r['transcript']
        assert len(h)==len(set(tuple(sorted((i,j))) for i,j,_ in h))==r['comparisons']==14
        assert r['charged_turns']==15 and r['range_questions']==1
        assert r['abstentions']==r['volunteered']==0 and r['ties']==sum(y==0 for i,j,y in h)
        assert all(i!=j and 0<=i<len(X) and 0<=j<len(X) and y==respond(i,j) for i,j,y in h)
        for i,j,y in h:
            assert y==(0 if abs(oracle[i]-oracle[j])<=tol else 1 if oracle[i]>oracle[j] else -1)
        rid=f"s{index:02d}{name[:2]}"
        if index>=0:
            s=turns[rid]
            assert (s['seed'],s['truth'],s['arm'],s['history'],s['scores'])==(seed,truth,name,h,a['scores'])
        point=np.asarray(r['point_scores'])
        assert sha(np.asarray(point,dtype='<f8').tobytes())==r['score_digest']
        assert np.allclose(point,iq.score_values(X,r['w'],r['p']),atol=tol,rtol=0)
        assert np.isclose(sum(r['w']),1,atol=tol,rtol=0) and min(r['w'])>=0 and all(.5<=p0<=1.5 for p0 in r['p'])
        assert np.flatnonzero(1.05*point>=point.max()-tol).tolist()==r['point']['ids']
        assert set(r['point']['ids'])<=set(r['empirical']['ids'])
        assert bool(t[np.argmax(point)])==r['top1_hit']
        err=(max(scores)-scores[np.argmax(point)])/max(scores)
        assert abs(err-r['regret'])<tol
        err=np.sqrt(np.mean((iq.score_values(probe,r['w'],r['p'])-iq.score_values(probe,w,p))**2))
        assert abs(err-r['probe_rmse'])<tol
        assert r['target_size']==int(t.sum()) and len(r['fits'])==14
        assert sum(z['nonconverged'] for z in r['fits'])==r['ensemble_fail']
        assert sum(not z['point_ok'] for z in r['fits'])==r['point_fail']
        assert r['last_fail']==r['fits'][-1]['nonconverged']
        for typ in ['point','empirical']:
            mask=np.zeros(len(X),dtype=bool)
            ids=r[typ]['ids']
            assert all(0<=i<128 for i in ids)
            mask[ids]=True
            measured=base.metrics(t,mask)
            for k,v in measured.items():
                if k=='ids':assert v==ids
                else:assert abs(float(v)-float(r[typ][k]))<tol
            if index<0:continue
            rec=dict(dataset='NYC_2023',seed=seed,id=rid,truth=truth,arm=name,output=typ,
                     time_s=r[typ+'_online_seconds'],targets=r['target_size'],turns=r['charged_turns'],
                     ties=r['ties'],graph=r['graph'],fallback=r['fallback_count'],
                     hit=int(r['top1_hit']),regret=r['regret'],probe_rmse=r['probe_rmse'],
                     weight_l1=r['weight_l1'],power_rmse=r['power_rmse'],point_fail=r['point_fail'],
                     ensemble_fail=r['ensemble_fail'],last_fail=r['last_fail'])
            rec.update({k:v for k,v in r[typ].items() if k!='ids'})
            rec['full']=int(rec['full'])
            records.append((rec,scores,mask,t))
def summary(records):
    groups=[]
    for truth,name,typ in itertools.product(design['truths']+['combined'],design['arms'],['point','empirical']):
        sub=[a for a,*_ in records if a['output']==typ and a['arm']==name and (truth=='combined' or a['truth']==truth)]
        assert len(sub)==(36 if truth=='combined' else 18)
        r=dict(dataset='NYC_2023',truth=truth,arm=name,output=typ,cases=len(sub))
        for k in ('full','misses','hit','ties','fallback','point_fail','ensemble_fail','last_fail','targets'):
            r['sum_'+k]=sum(a[k] for a in sub)
        for k in ('precision','recall','f1','size','fraction','regret','probe_rmse','power_rmse','weight_l1'):
            r['mean_'+k]=mean(a[k] for a in sub)
        r['median_time_s']=median(a['time_s'] for a in sub)
        groups.append(r)
    return groups
def slack(entry):
    r,s,m,t=entry
    assert r['full'] and np.all(m[t])
    return max([0.0]+(s.max()-1.05*s[m&~t]).tolist())
def pairs(records):
    lookup={(r['truth'],r['seed'],r['output'],r['arm']):(r,s,m,t) for r,s,m,t in records}
    assert len(lookup)==len(records)
    comparisons=[('entropy','reinforce'),('entropy','random'),('reinforce','random')]
    allpairs=[]; agg=[]
    for (left,right),truth,typ in itertools.product(comparisons,design['truths'],['point','empirical']):
        key=dict(dataset='NYC_2023',truth=truth,output=typ,left=left,right=right)
        rows=[]
        for seed in design['seeds']:
            a,b=[lookup[truth,seed,typ,name] for name in (left,right)]
            assert np.array_equal(a[1],b[1]) and np.array_equal(a[3],b[3])
            r=dict(**key,seed=seed,eligible=1,joint=int(a[0]['full'] and b[0]['full']),
              left_miss=a[0]['misses'],right_miss=b[0]['misses'],f1_delta=a[0]['f1']-b[0]['f1'],
              left_alpha=None,right_alpha=None,comparison='',undefined_reason='')
            if r['joint']:
                r['left_alpha'],r['right_alpha']=slack(a),slack(b)
                d=r['left_alpha']-r['right_alpha']
                r['comparison']='tie' if abs(d)<=tol else 'lower' if d<0 else 'higher'
            else:
                r['undefined_reason']='+'.join(side for side in ['left','right'] if r[side+'_miss'])+'_incomplete'
            rows.append(r)
        valid=[r for r in rows if r['joint']]
        delta=[r['f1_delta'] for r in rows]
        rec=dict(**key,eligible=len(rows),joint=len(valid),lower=0,tie=0,higher=0,
                 left_mean=None,right_mean=None,f1_delta=mean(delta),f1_wins=sum(d>tol for d in delta),
                 f1_ties=sum(abs(d)<=tol for d in delta),f1_losses=sum(d< -tol for d in delta))
        if valid:
            for side in ['left','right']:rec[side+'_mean']=mean(r[side+'_alpha'] for r in valid)
            for r in valid:rec[r['comparison']]+=1
        assert rec['lower']+rec['tie']+rec['higher']==rec['joint']
        allpairs.extend(rows);agg.append(rec)
    return allpairs,agg
def sensitivity(pair_rows):
    """Exploratory percentile limits. Each draw keeps the two families and three policies together."""
    n=len(design['seeds'])
    ind=np.random.default_rng(523121).integers(0,n,(20000,n))
    rows=[]
    for left,right in [('entropy','reinforce'),('entropy','random'),('reinforce','random')]:
        for output in ['point','empirical']:
            d={(a['truth'],a['seed']):a['f1_delta'] for a in pair_rows if
                 (a['left'],a['right'],a['output'])==(left,right,output)}
            assert len(d)==2*n
            m=np.array([[d[t,s] for s in design['seeds']] for t in design['truths']])
            for t,x in zip(design['truths']+['combined'],[m[0],m[1],m.mean(axis=0)]):
                lo,hi=np.quantile(x[ind].mean(axis=1),[.025,.975])
                rows.append(dict(dataset='NYC_2023',truth=t,output=output,left=left,right=right,
                        weight_blocks=n,mean_f1_delta=x.mean(),pct025=lo,pct975=hi,
                        leave_one_min=((x.sum()-x)/(n-1)).min(),leave_one_max=((x.sum()-x)/(n-1)).max()))
    return rows
def run(folder,write):
    info=load(folder/'environment.json')
    assert info['design']==digest(root/'design.json') and info['code']==digest(root/'collect.py')
    assert info['ablate']==digest(lib/'ablate.py') and info['policy']==design['policy_sha256']
    records=[];stats={}
    check_item(folder,-1,load(folder/'preflight.json'),{},records,stats)
    turns={r['id']:r for r in load(folder/'interviews.json')}
    assert len(turns)==108
    for index in range(len(design['seeds'])*2):
        file=folder/'cases'/f'i{index:02d}.json'
        assert digest(file)==file.with_suffix('.sha256').read_text().strip()
        check_item(folder,index,load(file),turns,records,stats)
    assert len(records)==216
    def summary_csv(name,rows):
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
        file=folder/name
        if write:save(file,buf.getvalue())
        else:
            assert file.exists()
            ref=list(csv.DictReader(io.StringIO(file.read_text())))
            test=list(csv.DictReader(io.StringIO(buf.getvalue())))
            assert len(ref)==len(test)
            for old,new in zip(ref,test):
                assert old.keys()==new.keys()
                for k in old:
                    if old[k]!=new[k]:assert abs(float(old[k])-float(new[k]))<1e-11
    summary_csv('metrics.csv',[r for r,*_ in records])
    summary_csv('summary.csv',summary(records))
    full,by=pairs(records)
    summary_csv('pairs.csv',full)
    summary_csv('paired_alpha.csv',by)
    summary_csv('sensitivity.csv',sensitivity(full))
    changes=sum(stats['targets'][i]!=stats['targets'][i+1] for i in range(0,36,2))
    print('NYC23 transfer: verified 108 adaptive runs, 216 outputs and 216 pairs.',changes,'of 18 paired weight seeds change target membership.')
    print('Community backends',sorted(set(str(r['graph']) for r,*_ in records)))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path,nargs='?',default=root)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    run(args.folder,args.write)
