"""Integer audit and reconstruction of time-sliced NYC 2023 states."""
import argparse, csv, io, statistics as st, math
from pathlib import Path
from run import HOME, ROOT, MS, PLAN, ARMS, inputs, sources, check, np, s, v

def audit(X,V,h,prior,arm,r,ref):
    live,seen=set(prior),set()
    order=np.argsort(np.array(X).mean(1),kind='stable').tolist()
    if arm.endswith('high'):order.reverse()
    q=max(range(len(X)),key=lambda i:min(X[i]))
    pos=0
    timer=0.
    count=0
    objs=r['objects']
    for phase in ('single','joint'):
        for x in order:
            if x not in live-seen:continue
            dt,name,pivot,n,l,w=r['events'][pos]
            assert timer<=dt<=r['seconds'] and name==phase and pivot==x
            timer=dt
            pos+=1
            if n!=count:
                assert n==count+1
                kind,y,*args=objs[count]
                count=n
                assert y==x
                if kind=='exclude':
                    cut,masses,lam=args
                    pi=check.masses(masses)
                    if phase=='single':assert set(pi)=={q}
                    if arm.startswith('dominance'):assert cut==[x]*4
                    z=check.check_cut(X,h,cut,pi,lam)
                    live={i for i in live if any(a>b for a,b in zip(X[i],z))}
                    assert x not in live
                else:
                    assert kind=='witness'
                    seen|=check.witness(args[0],V,h)
                    assert x in seen
            assert seen<=live and sorted(live)==l and sorted(seen)==w
        row,=[s for s in r['stats'] if s['stage']==phase]
        assert row['tested']==pos and row['kept']==len(live) and row['witnessed']==len(seen)
        assert timer<=row['elapsed']<=r['seconds']
    assert pos==len(r['events']) and count==len(objs)
    assert sorted(live)==r['kept'] and sorted(seen)==r['seen']
    if ref is not None:
        # The full independent search logs first-pass objects and counts.
        # Equality of all objects + checked initial mask gives all prefix IDs.
        assert objs==ref['objects'] and pos==ref['tests']
        assert (len(live),len(seen))==(ref['first_kept'],ref['first_seen'])
        assert seen<=set(ref['seen'])<=set(ref['kept'])<=live
    return pos

def record_case(i,r,tag,arm,position,prep,prior,targets):
    rows=[]
    for scope,offset in [('warm',0.),('cold',prep)]:
        for ms in MS+['finish']:
            finish=offset+r['seconds']
            t=finish if ms=='finish' else ms/1000
            live=set(range(128)) if t<offset else set(prior)
            seen=set()
            tests=0
            for dt,_,_,_,l,w in r['events']:
                if dt+offset>t:break
                tests+=1
                live=set(l)
                seen=set(w)
            assert targets<=live and seen<=live
            rows.append(dict(index=i,id=tag['id'],seed=tag['seed'],truth=tag['truth'],arm=arm,position=position,
                             scope=scope,budget_ms=ms,setup_ms=1000*prep,finish_ms=1000*finish,finished=int(finish<=t),
                             tests=tests,kept=len(live),witnessed=len(seen),unresolved=len(live-seen),
                             targets=len(targets),misses=len(targets-live),precision=len(targets)/len(live),
                             recall=1.,fraction=len(live)/128,alpha=max([0.]+[max(tag['scores'])-1.05*tag['scores'][j] for j in live-targets])))
    return rows

def summaries(rows):
    table=[]
    pairs=[]
    for truth in ['all','linear','nonlinear']:
        for scope in ['warm','cold']:
            for ms in MS+['finish']:
                sub=[r for r in rows if r['scope']==scope and r['budget_ms']==ms and truth in ('all',r['truth'])]
                for arm in ARMS:
                    a=[r for r in sub if r['arm']==arm]
                    assert len(a)==(36 if truth=='all' else 18)
                    u=dict(truth=truth,scope=scope,budget_ms=ms,arm=arm,n=len(a),finished=sum(i['finished'] for i in a),
                           closed=sum(i['unresolved']==0 for i in a),covered=sum(i['misses']==0 for i in a),
                           median_finish_ms=st.median(i['finish_ms'] for i in a))
                    for field in ['kept','witnessed','unresolved','tests','fraction','precision','recall']:
                        u['mean_'+field]=st.mean(i[field] for i in a)
                    table.append(u)
                for order in ('low','high'):
                    get=lambda arm:{i['index']:i for i in sub if i['arm']==arm+'_'+order}
                    l,h=get('ceiling'),get('dominance')
                    assert l.keys()==h.keys()
                    u=dict(truth=truth,scope=scope,budget_ms=ms,order=order,n=len(l))
                    for field in ['kept','witnessed','unresolved','finish_ms']:
                        diff=[l[k][field]-h[k][field] for k in l]
                        u[field+'_fewer']=sum(d<0 for d in diff)
                        u[field+'_equal']=sum(d==0 for d in diff)
                        u[field+'_more']=sum(d>0 for d in diff)
                        u[field+'_median_difference']=st.median(diff)
                    if truth!='all':
                        assert all(not i['misses'] for i in list(l.values())+list(h.values()))
                        u['eligible']=u['joint']=len(l)
                        diff=[l[k]['alpha']-h[k]['alpha'] for k in l]
                        u['ceiling_alpha']=st.mean(i['alpha'] for i in l.values())
                        u['dominance_alpha']=st.mean(i['alpha'] for i in h.values())
                        u['lower']=sum(d< -1e-12 for d in diff)
                        u['tied']=sum(abs(d)<=1e-12 for d in diff)
                        u['higher']=sum(d>1e-12 for d in diff)
                    pairs.append(u)
    return table,pairs

def save(f,rows,write):
    output=io.StringIO(newline='')
    w=csv.DictWriter(output,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if write:f.write_bytes(output.getvalue().encode())
    else:assert f.read_bytes()==output.getvalue().encode(),f

def main(out,write):
    env=check.load(out/'environment.json')
    assert env['code']==sources() and env['inputs']==PLAN['sources']
    X,tasks=inputs()
    V=v.bounds(X)
    q=max(range(len(X)),key=lambda i:min(X[i]))
    setups={}
    rows=[]
    total=matched=0
    refdir=ROOT/'cert23'/'measured'
    for j,(i,tag) in enumerate(tasks):
        refpath=refdir/f'record{i:03}.gz'
        ref=check.load(refpath) if refpath.is_file() else {}
        data=check.load(out/f'case{i:03}.gz')
        assert data['id']==tag['id'] and list(data['arms'])==ARMS[j%4:]+ARMS[:j%4]
        key=data['batch']
        if key not in setups:
            p=check.load(out/f'setup_{key}.gz')
            pre=check.range_mask(p['proofs'],V,q)
            assert len(pre)==p['stats']['range_possible']==p['stats']['range_kept']
            assert math.isclose(p['build_s']+p['range_s'],p['setup_s'])
            if ref:assert p['proofs']['pre']==check.load(refdir/'range.gz')['proofs']['pre']
            setups[key]=(pre,p['setup_s'])
            print('Cache, range and total milliseconds',*[round(p[k]*1000,3) for k in ('build_s','range_s','setup_s')])
        prior,prep=setups[key]
        scores=tag['scores']
        targets={k for k,u in enumerate(scores) if 1.05*u+1e-12>=max(scores)}
        assert all((scores[a]-scores[b])*sign>1e-12 for a,b,sign in tag['history'])
        for position,(arm,r) in enumerate(data['arms'].items(),1):
            total+=audit(X,V,tag['history'],prior,arm,r,ref.get(arm))
            matched+=int(arm in ref)
            rows+=record_case(i,r,tag,arm,position,prep,prior,targets)
    summary,pairs=summaries(rows)
    for f,x in [('states',rows),('summary',summary),('paired',pairs)]:save(out/(f+'.csv'),x,write)
    print('Verified',len(tasks),'histories,',total,'updates,',matched,'of 144 matching external records')
    assert len(rows)==1440
    for r in summary:
        if r['truth']=='all' and r['scope']=='warm':
            print(r['budget_ms'],r['arm'],*[round(r[k],3) for k in ('mean_kept','mean_witnessed','median_finish_ms','closed')])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    main(a.directory,a.write)
