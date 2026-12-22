"""Audit all four continuous searches on the transferred catalog and reconstruct the tables."""
import argparse,csv,io,statistics as st,itertools
from pathlib import Path
import verify23 as v
from verify23 import ROOT,OLD,ARMS,np,check,finish,Checker,sha
TOL=1e-12
TRUTHS=('linear','nonlinear')
POLICIES=('entropy','reinforce','random')
CONTROLS=('range','all')
MAIN='ceiling_low'   # same configuration for all pairwise comparisons, even in case of incomplete closure
def maximal_impossible(X,dead):
    # One representative for each distinct feature vector. Maxima are relative to prior minus exact answer.
    points=set(tuple(X[i]) for i in dead)
    return sum(not any(x!=y and all(a<=b for a,b in zip(x,y)) for y in points) for x in points)
def metrics(target,keep):
    assert target and keep
    t=len(target); k=len(keep); n=len(target&keep)
    return dict(targets=t,size=k,fraction=k/128,precision=n/k,recall=n/t,f1=2*n/(k+t),
                full=int(n==t),misses=t-n)
def audit_record(i,case,X,V,cx,prior,folder):
    h=case['history']
    assert all(type(x) is int for triple in h for x in triple)
    cases=check.load(folder/f'record{i:03d}.gz')
    assert list(cases)==ARMS[i%4:]+ARMS[:i%4]
    verified={}
    for arm in ARMS:
        rec=cases[arm]
        assert all(type(x) is int and 0<=x<128 for x in rec['kept']+rec['seen'])
        assert all(type(p[1]) is int and 0<=p[1]<128 for p in rec['objects']+rec['finish'])
        assert len(rec['objects'])<=rec['tests']<=2*len(prior)
        assert 0<=rec['first_s']<=rec['seconds']
        live,seen,ncuts,branches=v.audit(X,V,cx,prior,h,arm,rec)
        assert seen<=live<=prior
        extra=rec['first_kept']-rec['first_seen']
        assert extra==len(rec['finish'])+len(live-seen)
        assert len(seen)==rec['first_seen']+len(rec['finish'])-branches
        assert len(live)==rec['first_kept']-branches
        assert ncuts<=len(prior)-rec['first_kept']
        assert all(len(p)==(5 if p[0]=='exclude' else 3) for p in rec['objects'])
        assert all(len(p)==(3 if p[0]=='e' else 4) for p in rec['finish'])
        verified[arm]=(live,seen,ncuts,branches)
    # Independent witnesses from every search must survive every other search.
    common=set.intersection(*(a[0] for a in verified.values()))
    proven=set.union(*(a[1] for a in verified.values()))
    assert proven<=common
    answers=[live for live,seen,_,_ in verified.values() if live==seen]
    if answers:assert all(a==common==proven for a in answers)
    identical=int(all(live==common for live,_,_,_ in verified.values()))
    every=int(len(answers)==len(ARMS))
    if every:assert identical
    max_dead=maximal_impossible(X,prior-common) if answers else None
    if max_dead is not None:
        assert all(not any(all(a<=b for a,b in zip(X[i],X[j])) for j in prior-common) for i in common)
    # The evaluation oracle is read only after proof replay.
    y=np.array(case['scores'])
    assert y.shape==(128,) and np.isfinite(y).all() and y.min()>=0 and y.max()<=1+TOL
    assert all((0 if abs(y[u]-y[t])<=TOL else int(np.sign(y[u]-y[t])))==z for u,t,z in h)
    target=set(np.flatnonzero(1.05*y>=y.max()-TOL).tolist())
    assert target<=common
    key=dict(dataset='NYC_2023',seed=case['seed'],truth=case['truth'],policy=case['arm'],id=case['id'])
    rows=[]
    for arm in ARMS:
        rec=cases[arm]
        live,seen,ncuts,branches=verified[arm]
        count=ncuts+branches
        exact=int(live==seen)
        if exact and arm.startswith('dominance'):assert count>=max_dead
        rows.append(dict(**key,configuration=arm,range_size=len(prior),**metrics(target,live),
                witnessed=len(seen),unresolved=len(live-seen),exact=exact,all_exact=every,
                same_outer=identical,ties=sum(z==0 for _,_,z in h),maximal_impossible=max_dead if exact else None,
                below_floor=int(count<max_dead) if exact else None,tests=rec['tests'],
                first_kept=rec['first_kept'],first_seen=rec['first_seen'],
                first_open=rec['first_kept']-rec['first_seen'],cuts=ncuts,
                witnesses=len(rec['objects'])-ncuts,branch_exclusions=branches,
                refined_witnesses=len(rec['finish'])-branches,exclusions=count,
                seconds=rec['seconds'],first_s=rec['first_s']))
    return rows,verified[MAIN][0],target,y
def groups(rows):
    summary=[]
    for config,policy,truth in itertools.product(ARMS,(*POLICIES,'all_policies'),(*TRUTHS,'combined')):
        sub=[r for r in rows if r['configuration']==config and r['policy'] in ((policy,) if policy in POLICIES else POLICIES)
             and (truth=='combined' or r['truth']==truth)]
        assert len(sub)==18*(2 if truth=='combined' else 1)*(3 if policy=='all_policies' else 1)
        o=dict(dataset='NYC_2023',policy=policy,configuration=config,truth=truth,cases=len(sub))
        for key in ['full','misses','targets','witnessed','unresolved','exact','all_exact','same_outer','ties',
                    'first_open','cuts','witnesses','branch_exclusions','refined_witnesses','exclusions','tests','size']:
            o['sum_'+key]=sum(r[key] for r in sub)
        for key in ['range_size','precision','recall','f1','size','fraction','tests','seconds']:
            o['mean_'+key]=st.mean(r[key] for r in sub)
        o['median_s']=st.median(r['seconds'] for r in sub)
        o['min_size']=min(r['size'] for r in sub)
        o['max_size']=max(r['size'] for r in sub)
        exact=[r for r in sub if r['exact']]
        for key in ['maximal_impossible','exclusions','below_floor']:
            o['sum_exact_'+key]=sum(r[key] for r in exact)
        summary.append(o)
    return summary
def controls_and_pairs(data,prior):
    controls=[];allpairs=[];summary=[];base=[]
    for truth in TRUTHS:
        seeds=sorted({s for t,s,p in data if t==truth})
        assert len(seeds)==18
        for seed in seeds:
            sub=[data[truth,seed,p] for p in POLICIES]
            _,t,y=sub[0]
            assert all(target==t and np.array_equal(y,scores) for _,target,scores in sub)
            for name,mask in [('range',prior),('all',set(range(128)))]:
                data[truth,seed,name]=(mask,t,y)
                controls.append(dict(dataset='NYC_2023',truth=truth,seed=seed,control=name,**metrics(t,mask)))
        for name in CONTROLS:
            z=[c for c in controls if c['truth']==truth and c['control']==name]
            base.append(dict(dataset='NYC_2023',truth=truth,control=name,cases=len(z),
                     **{'sum_'+k:sum(c[k] for c in z) for k in ['misses','full','targets']},
                     **{'mean_'+k:st.mean(c[k] for c in z) for k in ['size','fraction','precision','recall','f1']}))
        contrasts=list(itertools.combinations(POLICIES,2))+list(itertools.product(POLICIES,CONTROLS))+[CONTROLS]
        for left,right in contrasts:
            fields=dict(dataset='NYC_2023',truth=truth,configuration=MAIN,left=left,right=right)
            rows=[]
            for seed in seeds:
                a,t,y=data[truth,seed,left];b,t2,y2=data[truth,seed,right]
                assert t==t2 and np.array_equal(y,y2)
                ma,mb=metrics(t,a),metrics(t,b)
                row=dict(**fields,seed=seed,eligible=1,joint=int(t<=a and t<=b),left_miss=len(t-a),
                         right_miss=len(t-b),size_delta=len(a)-len(b),f1_delta=ma['f1']-mb['f1'],
                         left_alpha=None,right_alpha=None,comparison='',undefined_reason='')
                if row['joint']:
                    def slack(m):
                        return max([0.0]+[float(y.max()-1.05*y[j]) for j in m-t])
                    row['left_alpha']=slack(a);row['right_alpha']=slack(b)
                    delta=row['left_alpha']-row['right_alpha']
                    row['comparison']='tie' if abs(delta)<=TOL else 'lower' if delta<0 else 'higher'
                else:row['undefined_reason']='+'.join(k for k in ('left','right') if row[k+'_miss'])+'_incomplete'
                rows.append(row)
            joint=[r for r in rows if r['joint']]
            allpairs.extend(rows)
            summary.append(dict(**fields,eligible=len(rows),joint=len(joint),
                     **{k:sum(r['comparison']==k for r in joint) for k in ['lower','tie','higher']},
                     **{k+'_mean':st.mean(r[k+'_alpha'] for r in joint) if joint else None for k in ['left','right']},
                     mean_size_delta=st.mean(r['size_delta'] for r in rows),mean_f1_delta=st.mean(r['f1_delta'] for r in rows)))
    return controls,base,allpairs,summary
def operations(cases,rows):
    # Histories that ask the same signed pairs in the same sequence have the same feasible set.
    # Count them once in a sensitivity analysis, keeping the first appearance, regardless of outcome.
    families={};by_id={}
    for case in cases:
        hist=tuple((i,j) if s==1 else (j,i) if s==-1 else (i,j,0) for i,j,s in case['history'])
        families.setdefault(hist,[]).append(case['id'])
        by_id[case['id']]=families[hist]
    counts=[]
    for i,(hist,ids) in enumerate(families.items()):
        counts.append(dict(history=i,first_id=ids[0],appearances=len(ids),ids=' '.join(ids)))
    tab=[]
    for mode in ['session','distinct_history']:
        data={cfg:{r['id']:r for r in rows if r['configuration']==cfg and
                    (mode=='session' or by_id[r['id']][0]==r['id'])} for cfg in ARMS}
        for cfg,table in data.items():
            order=cfg.split('_')[1]
            base=data['dominance_'+order]
            assert table.keys()==base.keys()
            sub=list(table.values())
            exact=[r for r in sub if r['exact']]
            row=dict(unit=mode,configuration=cfg,n=len(sub),exact=len(exact),unresolved=sum(r['unresolved'] for r in sub))
            for k in ('tests','exclusions','seconds'):
                left=sum(a[k] for a in sub)
                right=sum(a[k] for a in base.values())
                d=[a[k]-base[a['id']][k] for a in sub]
                row['total_'+k]=left
                row['ratio_'+k]=left/right if right else None
                for tag,test in [('fewer',lambda x:x<0),('equal',lambda x:x==0),('more',lambda x:x>0)]:
                    row[k+'_'+tag]=sum(test(t) for t in d)
            row['sum_exact_floor']=sum(a['maximal_impossible'] for a in exact)
            row['sum_exact_exclusions']=sum(a['exclusions'] for a in exact)
            row['below_floor']=sum(a['below_floor'] for a in exact)
            row['first_open']=sum(a['first_open'] for a in sub)
            row['refined_witnesses']=sum(a['refined_witnesses'] for a in sub)
            row['branch_exclusions']=sum(a['branch_exclusions'] for a in sub)
            row['median_s']=st.median(a['seconds'] for a in sub)
            tab.append(row)
    return counts,tab
def sensitivity(pairs):
    idx=np.random.default_rng(523121).integers(0,18,(20000,18))
    rows=[]
    for left,right in itertools.combinations(POLICIES,2):
        by=[sorted((r for r in pairs if (r['left'],r['right'],r['truth'])==(left,right,t)),
                   key=lambda a:a['seed']) for t in TRUTHS]
        assert [r['seed'] for r in by[0]]==[r['seed'] for r in by[1]]
        for key in ('f1_delta','size_delta'):
            d=np.array([[r[key] for r in sub] for sub in by])
            for truth,delta in zip((*TRUTHS,'combined'),(d[0],d[1],d.mean(0))):
                lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
                rows.append(dict(dataset='NYC_2023',configuration=MAIN,left=left,right=right,
                        truth=truth,weight_blocks=18,metric=key,mean=delta.mean(),pct025=lo,pct975=hi,
                        lower=sum(int(x<-TOL) for x in delta),tie=sum(int(abs(x)<=TOL) for x in delta),
                        higher=sum(int(x>TOL) for x in delta)))
    return rows
def render(folder,name,data,write):
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=data[0],lineterminator='\n')
    w.writeheader();w.writerows(data)
    path=folder/name
    if write:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(b.getvalue())
        tmp.replace(path)
    old=list(csv.DictReader(io.StringIO(path.read_text())))
    new=list(csv.DictReader(io.StringIO(b.getvalue())))
    assert len(old)==len(new)
    for i,(a,c) in enumerate(zip(old,new)):
        assert a.keys()==c.keys()
        for k in a:
            if a[k]!=c[k]:assert abs(float(a[k])-float(c[k]))<1e-11,(path,i,k,a[k],c[k])
def run(src,out,write=False):
    env=check.load(out/'environment.json')
    assert sha(ROOT/'verify23.py')==env['source']
    assert all(sha(OLD/f)==digest for f,digest in env['modules'].items())
    assert env['inputs']=={f:sha(src/f) for f in ('fixture.json','interviews.json')}
    X,cases=v.inputs(src)
    assert len(X)==128 and all(len(r)==4 and all(type(x) is float and 0<=x<=1 for x in r) for r in X)
    assert {r['truth'] for r in cases}==set(TRUTHS) and {r['arm'] for r in cases}==set(POLICIES)
    assert len({r['seed'] for r in cases})==18
    assert len(list(out.glob('record*.gz')))==len(cases),'All 108 histories are required'
    V=v.bounds(X)
    cx=Checker(X,finish.cover(np.array(X)))
    base=check.load(out/'range.gz')
    prior=check.range_mask(base['proofs'],V,int(np.array(X).min(1).argmax()))
    rows=[];data={}
    for i,c in enumerate(cases):
        rr,mask,target,y=audit_record(i,c,X,V,cx,prior,out)
        rows.extend(rr)
        data[c['truth'],c['seed'],c['arm']]=(mask,target,y)
    assert len(rows)==432 and len(data)==108
    roll=groups(rows)
    control,ctrlsum,pairs,paired=controls_and_pairs(data,prior)
    histories,ops=operations(cases,rows)
    for name,table in [('histories.csv',histories),('operations.csv',ops),('sensitivity.csv',sensitivity(pairs)),
                       ('metrics.csv',rows),('summary.csv',roll),('controls.csv',control),
                       ('control_summary.csv',ctrlsum),('pairs.csv',pairs),('paired_alpha.csv',paired)]:
        render(out,name,table,write)
    print('Audited',len(rows),'proof ledgers. Exact',sum(r['exact'] for r in rows),
          'Unresolved rows',sum(r['unresolved'] for r in rows),
          'All four exact',sum(r['all_exact'] for r in rows)//4,
          'Matching outer IDs',sum(r['same_outer'] for r in rows)//4)
    print('Range',len(prior),'of 128. One-time preparation (s)',round(base['seconds'],4))
    for o in roll:
        if o['truth']!='combined' or o['configuration']!=MAIN:continue
        print(o['policy'],o['cases'],'cases. Mean size / P / R / F1',
              *(round(o['mean_'+k],5) for k in ('size','precision','recall','f1')))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT.parent/'transfer')
    p.add_argument('--output',type=Path,default=ROOT/'measured')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    run(args.source,args.output,args.write)
