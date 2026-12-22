"""Recompute every proof path, mask and paired table from the saved measurement."""
from measure import *
from witnesses import lower
from report import score
import bisect,csv,io,statistics
from itertools import combinations
from collections import defaultdict
from statistics import median,mean

def check_path(X,R,choices,path,known,arm):
    assert arm==path['arm']
    means=X.mean(axis=1)
    order=np.flatnonzero(R)[np.argsort(means[R],kind='stable')]
    if arm.endswith('down'):order=order[::-1]
    _,rivals=b.v.proposals(X,R)
    seq=iter(order)
    pivots=path['pivots']
    records={p['step']:p for p in path['proofs']}
    assert len(records)==len(path['proofs']) and all(1<=s<=len(pivots) for s in records)
    assert len(set(pivots))==len(pivots) and len(pivots)<=max(steps)
    out=R.copy(); states=[(out,0,0)]
    n_ok=n_cross=0
    for step,k in enumerate(pivots,1):
        assert next(q for q in seq if out[q])==k
        if step in records:
            p=records[step]
            assert p['pivot']==k and all(q in rivals for q,w in p['mixture'])
            limits=np.array([float.fromhex(v) for v in p['limits']])
            if arm.startswith('dom'):assert np.array_equal(limits,X[k])
            nxt=b.v.replay(X,out,choices,[p])
            assert not nxt[k] and np.array_equal(nxt,out & ~np.all(X<=limits,axis=1))
            assert (known<=nxt).all()
            new=X[out&~nxt]
            cross=np.any(new>X[k],axis=1)&np.any(new<X[k],axis=1)
            n_cross+=int(cross.sum()); n_ok+=1
            out=nxt
        if step in steps:assert hashmask(out)==path['live'][str(step)]
        states.append((out,n_ok,n_cross))
    assert hashmask(out)==path['mask'] and (len(pivots)==max(steps) or not any(out[q] for q in seq))
    assert (known<=out).all()
    return states

def inspect_case(X,R,o,job,U,known):
    case=o['case_id'];hist=o['history']
    assert len(hist)==len(weak(hist,len(X)))==14 and all((U[h['i']]-U[h['j']])*h['answer']>1e-12 for h in hist)
    info={k:o[k] for k in ['case_id','city','seed','truth','n','matrix','profile']}
    info.update(range_rows=int(R.sum()),witnessed=int(known.sum()),turns=15)
    data=[]
    for arm in arms:
        record=job['results'][arm]
        states=check_path(X,R,hist,record['path'],known,arm)
        assert len(record['trials'])==reps
        for j,tr in enumerate(record['trials']):
            ticks=tr['ticks']
            assert 0<tr['setup']<=ticks[0][0] and len(ticks)+1==len(states)
            assert all(t>=tr['setup']+s and s>=0 for t,s in ticks)
            assert all(t>=p and s>=q for (t,s),(p,q) in zip(ticks[1:],ticks))
            for unit,budgets in [('LP',steps),('ms',plan['milliseconds'])]:
                for cap in budgets:
                    k=min(cap,len(ticks)) if unit=='LP' else bisect.bisect_right([t for t,s in ticks],cap*1e6)
                    total,solve=ticks[k-1] if k else (0,0)
                    setup=tr['setup'] if k else 0
                    out,certs,cross=states[k]
                    outcome=score(out,U)
                    assert outcome['full'] and outcome['misses']==0
                    data.append(dict(**info,arm=arm,rep=j+1,position=job['order'][j].index(arm)+1,
                           unit=unit,budget=cap,attempted=k,certs=certs,incomparable=cross,removed=int(R.sum()-out.sum()),
                           unresolved=int(out.sum()-known.sum()),elapsed_ms=total/1e6,start_ms=setup/1e6,
                           solve_ms=solve/1e6,admission_update_ms=(total-setup-solve)/1e6,**outcome))
    return data

def tables(root):
    m=json.loads((root/'manifest.json').read_text())
    key=m.pop('key')
    assert key==hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
    assert m['identity']==identity()
    allobs,matrices=b.data()
    obs=allobs[1:2] if m['smoke'] else allobs[1:]
    reference=b.load(base/'results'/'witnesses.gz')
    users=dict(np.load(b.DATA/'evaluator_only.npz',allow_pickle=False))
    trials=[];cache={}
    for i,o in enumerate(obs):
        h=o['matrix'];k=o['case_id'];X=matrices[h]
        job=b.load(root/f'case_{i:02d}.json.gz')
        assert job['key']==key and job['name']==k and set(job['results'])==set(arms)
        assert job['cpu']==m['cpu_ids'][i%len(m['cpu_ids'])]
        assert job['order']==[schedule(i,j) for j in range(reps)]
        if h not in cache:cache[h]=range_for(X,h)
        known,verified=lower(X,o['history'],reference[k])
        assert verified==reference[k]
        trials.extend(inspect_case(X,cache[h],o,job,users[k],known))
        if (i+1)%10==0:print('Audited',i+1,flush=True)
    if not m['smoke']:assert len(obs)==54 and len(cache)==27 and len({o['profile'] for o in obs})==18
    groups=defaultdict(list)
    for r in trials:groups[r['case_id'],r['arm'],r['unit'],r['budget']].append(r)
    cases=[];panels=defaultdict(list)
    for key,rows in groups.items():
        assert len(rows)==reps
        select=sorted(rows,key=lambda r:(r['attempted'],r['elapsed_ms']))[reps//2]
        if select['unit']=='LP':assert len({t['mask'] for t in rows})==1
        out=dict(select)
        out.update(low_ms=min(t['elapsed_ms'] for t in rows),high_ms=max(t['elapsed_ms'] for t in rows),
                   low_attempts=min(t['attempted']for t in rows),high_attempts=max(t['attempted']for t in rows))
        cases.append(out)
        panels[key[2],key[3],key[1]].append(out)
    summary=[];contrasts=[];alpha=[]
    for (u,k,a),g in panels.items():
        stats=dict(unit=u,budget=k,arm=a,sessions=len(g))
        for f in ['attempted','certs','incomparable','removed','witnessed','unresolved','n','range_rows','retained','targets','misses','full']:
            stats[f]=sum(x[f] for x in g)
        for f in ['fraction','precision','recall','elapsed_ms','retained']:
            stats['mean_'+f]=mean(x[f] for x in g)
        stats['median_ms']=median(x['elapsed_ms'] for x in g)
        stats['p95_ms']=float(np.quantile([x['elapsed_ms'] for x in g],.95))
        summary.append(stats)
    for u,k in sorted({(u,k) for u,k,a in panels}):
        for a,r in combinations(['box_up','box_down','dom_up','dom_down'],2):
            left,right=panels[u,k,a],panels[u,k,r]
            assert [x['case_id']for x in left]==[x['case_id']for x in right]
            cond=dict(unit=u,budget=k,left=a,reference=r)
            pairs=list(zip(left,right))
            d=[x['removed']-y['removed'] for x,y in pairs]
            bymatrix=defaultdict(list)
            for x,y in pairs:bymatrix[x['matrix']].append(x['removed']-y['removed'])
            agg=[sum(z) for z in bymatrix.values()]
            def wins(z):return (sum(i>0 for i in z),sum(i==0 for i in z),sum(i<0 for i in z))
            w,t,l=wins(d)
            mw,mt,ml=wins(agg)
            contrasts.append(dict(**cond,sessions=len(d),more=w,equal=t,fewer=l,total_net_removals=sum(d),
                        matrices=len(agg),more_matrix=mw,tied_matrix=mt,fewer_matrix=ml))
            for city,family in sorted({(x['city'],x['truth'])for x in left}):
                eligible=[(x,y) for x,y in pairs if (x['city'],x['truth'])==(city,family)]
                valid=[(x['alpha'],y['alpha'])for x,y in eligible if x['full'] and y['full']]
                gaps=[x-y for x,y in valid]
                alpha.append(dict(**cond,city=city,truth=family,eligible=len(eligible),joint=len(valid),
                      alpha_left=mean(z[0] for z in valid) if valid else '',alpha_ref=mean(z[1]for z in valid) if valid else '',
                      lower=sum(z < -1e-12 for z in gaps),equal=sum(abs(z)<=1e-12 for z in gaps),
                      higher=sum(z>1e-12 for z in gaps)))
    return dict(trials=trials,cases=cases,summary=summary,contrasts=contrasts,paired_alpha=alpha)

def audit(root,write=False):
    data=tables(root)
    for name,rows in data.items():
        f=root/(name+'.csv')
        if write:b.write(f,rows)
        with f.open(newline='') as handle:saved=list(csv.DictReader(handle))
        assert len(rows)==len(saved)
        for row,old in zip(rows,saved):
            assert row.keys()==old.keys()
            for k,x in row.items():
                if isinstance(x,float):assert abs(float(old[k])-x)<=1e-10
                else:assert str(x)==old[k]
    print('All proof paths, range checks, witnesses, answer signs, masks and tables verified.')
    for r in data['summary']:
        if r['unit']=='LP' and r['budget']==36:
            print(r['arm'],round(r['mean_fraction']*100,2),r['removed'],round(r['median_ms'],2),r['full'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    audit(a.directory,a.write)
