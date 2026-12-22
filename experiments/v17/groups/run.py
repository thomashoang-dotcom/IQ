"""Regenerate or replay group pruning evidence. Run on Linux with assertions."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
import argparse,statistics,math
from functools import lru_cache
from fractions import Fraction as F
import bench17 as m
from bench17 import np, HOME, NYC, Counter, digest, load, csv_save, median, ARMS, FIELDS, LEAVES
import check as nyc_checks
from check import floor_power, range_mask, check_cut, read_csv, masses
from finish_check import Checker,pairs
import construction

def report(path,rows,save):
    if save:csv_save(path,rows)
    table=read_csv(path)
    assert len(table)==len(rows),path
    for a,b in zip(table,rows):
        assert a.keys()==b.keys()
        for key,v in b.items():
            if isinstance(v,float):assert math.isclose(float(a[key]),v,abs_tol=1e-12,rel_tol=1e-13),(key,v,a[key])
            else:assert a[key]==str(v),(key,v,a[key])

def rebuild(X,prior,method,leaf):
    tree={}
    thresholds=[max(values)*(400/441) for values in zip(*X)]
    def visit(ids,key,axis):
        upper=[max(ids,key=lambda i:X[i][j]) for j in range(4)]
        split=len(ids)>leaf
        tree[key]=(np.asarray(ids),upper,split)
        if not split:return
        for j in range(axis,4):
            lower=[i for i in ids if X[i][j]<=thresholds[j]]
            higher=[i for i in ids if X[i][j]>thresholds[j]]
            if lower and higher:
                visit(higher,2*key+1,j+1)
                visit(lower,2*key,j+1)
                return
        spread=[X[upper[j]][j]-min(X[i][j] for i in ids) for j in range(4)]
        axis=max(range(4),key=spread.__getitem__)
        seq=sorted(ids,key=lambda i:X[i][axis])
        visit(seq[len(seq)//2:],2*key+1,4)
        visit(seq[:len(seq)//2],2*key,4)
    visit(sorted(prior),1,0 if method=='threshold' else 4)
    return tree,digest([[k,n[0].tolist(),n[1]] for k,n in tree.items()])

def certificate(V,h,p,w):
    assert len(p)==len(w)==4 and all(type(v) is int and v in [1,2,3] for v in p)
    assert all(type(v) is int and v>=0 for v in w) and 0<sum(w)<=50000004
    lower=V[:,np.arange(4),np.array(p)-1]
    scores=lower@np.asarray(w)
    assert all(sign*(scores[i]-scores[j])>sum(w) for i,j,sign in h)
    limit=20*(int(scores.max())+sum(w))
    return np.flatnonzero(21*scores>limit),lower,limit

def bank_replay(V,history,bank):
    assert len(bank)<=18
    seen=np.zeros(len(V),bool)
    tests=[]
    for k,w in bank:
        assert k in (1,2) and sum(w)<=2**24+4
        members,L,t=certificate(V,history,[k]*4,w)
        seen[members]=True
        tests.append((L,w,t))
    def protects(cut):
        return any(21*sum(int(L[i,j])*w[j] for j,i in enumerate(cut))>=t for L,w,t in tests)
    return seen,protects

def audit(X,U,V,prior,rank,history,arm,tree,rivals,lookup,checker,obj):
    assert len(history)==14 and all(0<=i<len(X) and 0<=j<len(X) and s in (-1,1) and i!=j for i,j,s in history)
    choices=pairs(history)
    assert len(set(tuple(sorted(x)) for x in choices))==14
    kept=np.zeros(len(X),bool)
    kept[sorted(prior)]=True
    seen,protects=bank_replay(V,history,obj['bank'])
    assert kept[seen].all()
    records=iter(obj['events'])
    ct=Counter(bank_profiles=len(obj['bank']),bank_rows=int(seen.sum()))
    for phase in ([1] if len(X)==5000 else [0,1]):
        def replay(kind,key,corner=None):
            st,what,x,act,*extra=next(records)
            assert st==phase and what==kind and key==x
            ct[kind+'_tests']+=1
            if act=='exclude':
                cut,allocation,lam,count=extra
                if kind=='node':assert cut==corner
                elif arm!='ceiling':assert cut==[key]*4
                units=masses(allocation)
                assert set(units)<=rivals[phase]
                bound=check_cut(X,history,cut,units,lam)
                if kind=='row':assert all(X[key][j]<=bound[j] for j in range(4))
                discard=kept & np.all(U<=bound,axis=1)
                assert not (seen & discard).any()
                assert int(discard.sum())==count and count>0
                if kind=='node':assert np.all(~kept[tree[key][0]] | discard[tree[key][0]])
                kept[discard]=False
                ct[kind+'_cuts']+=1
                ct[kind+'_removed']+=count
                return True
            ct[kind+'_failed']+=1
            if act=='witness':
                assert kind=='row'
                p,w=extra[0]
                member=lookup(tuple(map(tuple,history)),tuple(p),tuple(w))
                assert key in member and kept[member].all()
                seen[member]=True
                ct['profiles']+=1
            else:
                assert act=='open' and not extra
                if kind=='row':ct['row_open']+=1
            return False
        if tree:
            def visit(key):
                ids,corner,split=tree[key]
                if not kept[ids].any():return
                if seen[ids].any() or protects(corner):ct['skipped']+=1
                elif replay('node',key,corner):return
                if split:
                    visit(2*key+1)
                    visit(2*key)
            visit(1)
        for x in rank:
            if kept[x] and not seen[x]:replay('row',x)
    assert next(records,None) is None
    assert np.flatnonzero(kept).tolist()==obj['kept']
    assert np.flatnonzero(seen).tolist()==obj['witnessed']
    remain=set(obj['kept']);possible=set(obj['witnessed'])
    assert possible<=remain
    ct['initial_open']=len(remain-possible)
    for kind,x,*data in obj['finish']:
        assert x in remain-possible
        if kind=='w':
            checker.witness(x,choices,*data)
            possible.add(x);ct['new_w']+=1
        else:
            assert kind=='e'
            leaves,_=checker.exclude(x,choices,data[0])
            ct['proof_leaves']+=leaves
            remain.remove(x);ct['new_e']+=1
    assert sorted(remain)==obj['end'] and sorted(possible)==obj['end_witnessed']
    ct['size']=len(remain)
    ct['unresolved']=len(remain-possible)
    assert ct['node_removed']+ct['row_removed']+ct['new_e']+len(remain)==len(prior)
    return ct,remain

def extremal():
    rows=[]
    for n in (4,8,17,64,127,511,1024):
        construction.check(n,1)
        c=F(21,20);t=1/c**2;r=F(1,100*n);delta=r/(100*n)
        X=[(F(1),F(0)),(1-delta,F(2,5))]
        for i in range(1,n+1):
            y=F(92,100)+i*r
            X.extend([(t+r/8,y-r/2),(t-r*i/(4*n),y)])
        left=[i for i,x in enumerate(X) if x[0]<=t]
        assert left==list(range(3,len(X),2))
        z=tuple(max(X[i][j] for i in left) for j in range(2))
        assert z[0]==t-r/(4*n) and z[1]<=1
        # Same certificate as the adaptive ceiling. Checked in exact rational arithmetic.
        assert (1-c*c*z[0])/2>5*F(3,2)*delta and 25*F(2,5)**3>c*c
        tree=m.tree_index(np.asarray(X,float),np.ones(len(X),bool),'threshold',8)
        assert tree[2][0].tolist()==left
        rows.append(dict(m=n,rows=len(X),median_minimum=n,threshold_minimum=1,ceiling_minimum=1))
    return rows

def data(path,city):
    directory=path/city
    X,H,dev=m.inputs(city)
    nyc_checks.ROWS=range(len(X))
    rec=load(directory/'setup.gz')
    assert rec['features']==digest(X) and rec['histories']==H
    U=np.asarray(X)
    rank=np.argsort(U.mean(1),kind='stable')[::-1].tolist()
    V=[[tuple(floor_power(v,k,32) for k in (1,2,3)) for v in x] for x in X]
    q=max(range(len(X)),key=lambda i:min(X[i]))
    prior=range_mask(rec,V,q)
    assert rec['setup']['range_count']==len(prior)
    V=np.asarray(V,dtype=np.int64)
    checker=Checker(X,rec['rivals'])
    rivals=[{q},set(rec['rivals'])]
    @lru_cache(maxsize=500)
    def lookup(h,p,w):return certificate(V,h,p,w)[0]
    trees={}
    for method in FIELDS:
        for leaf in LEAVES:
            tree,signature=rebuild(X,prior,method,leaf)
            ref=rec['index'][method+str(leaf)]
            assert signature==ref['signature'] and len(tree)==ref['nodes']
            assert ref['bytes']>0 and ref['build_s']>0
            trees[method,leaf]=tree
    return X,U,V,prior,rank,rec,checker,rivals,lookup,trees

def cases(path,cohort,X,rec):
    if cohort!='additional':
        H=rec['histories'];dev=rec['development']
        return H,{k:r for k,r in m.users(cohort).items() if r['history']!=dev},dev,m.unique(H,dev)
    import more
    # verify23 sets a global 128-row bound for its original transfer experiment.
    # Restore the exact size of this benchmark before checking a row ID.
    nyc_checks.ROWS=range(len(X))
    design=load(path/cohort/'design.json')
    assert design['sources']==more.identity() and design['leaf']==load(path/'NYC/selected.json')
    H=design['histories']
    users={}
    for idx in range(12):
        tag,u,scores=more.buyer(np.asarray(X),idx)
        row=load(path/cohort/(tag+'.json'))
        assert row['transcript']==H[tag]
        assert all(more.cv.eligible(np.asarray(X[i]),np.asarray(X[j])) and s*(scores[i]-scores[j])>1e-12 for i,j,s in H[tag])
        users[tag]=u
    assert set(users)==set(H)
    groups={};aliases={}
    for tag in sorted(H): aliases[tag]=groups.setdefault(digest(H[tag]),tag)
    assert design['tags']==sorted(set(aliases.values()))
    assert not (set(groups) & {digest(h) for h in rec['histories'].values()})
    return H,users,None,aliases

def analyze(path,cohort,D):
    X,U,V,prior,rank,rec,checker,rivals,lookup,trees=D
    folder=path/cohort
    H,users,dev,aliases=cases(path,cohort,X,rec)
    tags=sorted(set(aliases.values()))
    extra=cohort=='additional'
    raw=read_csv(folder/'trials.csv')
    assert len(raw)==len(tags)*16+(0 if extra else 18)
    tune=[]
    if extra:
        selected=load(path/'NYC/selected.json')
        cpus=load(folder/'design.json')['cpus']
        cpuset={cpu:load(folder/f'prep-{cpu}.json') for cpu in cpus}
    else:
        selected=load(folder/'selected.json')
        for name in FIELDS:
            for limit in LEAVES:
                runs=[r for r in raw if r['phase']=='tune' and r['method']==name and int(r['leaf'])==limit]
                assert len(runs)==3 and all(r['tag']==dev for r in runs)
                tune.append(dict(cohort=cohort,history=dev,method=name,leaf=limit,selected=int(selected[name]==limit),
                                 cached_s=median(float(r['cached_s']) for r in runs)))
            assert selected[name]==min((r for r in tune if r['method']==name),key=lambda r:r['cached_s'])['leaf']
    fields='node_tests node_cuts node_failed node_removed row_tests row_cuts row_failed row_removed row_open profiles bank_profiles bank_rows skipped initial_open new_w new_e size unresolved'.split()
    timers='lp_s check_s witness_s profile_s probe_s base_s refine_s cached_s prepared_s'.split()
    summary=[];totals=[];scores=[];alpha=[];ids={};profiles={};witnesses={}
    jobs=[(dev,name,leaf) for name in FIELDS for leaf in LEAVES] if dev else []
    jobs.extend((tag,name,selected.get(name,0)) for tag in tags for name in ARMS)
    for tag,name,limit in jobs:
        obj=load(folder/f'{tag}_{name}{limit}.gz')
        ct,keep=audit(X,U,V,prior,rank,H[tag],name,trees.get((name,limit)),rivals,lookup,checker,obj)
        assert profiles.setdefault(tag,obj['bank'])==obj['bank']
        records=[r for r in raw if r['tag']==tag and r['method']==name and int(r['leaf'])==limit]
        assert sorted(int(r['rep']) for r in records)==list(range(3 if dev==tag else 4))
        for row in records:
            assert digest(obj)==row['proof']
            assert all(ct[k]==int(row[k]) for k in fields),(tag,name,[(k,ct[k],row[k]) for k in fields if ct[k]!=int(row[k])])
            assert abs(float(row['cached_s'])-float(row['base_s'])-float(row['refine_s']))<1e-8
            assert 0<float(row['profile_s'])<=float(row['cached_s'])
            if tag==dev:
                rep=int(row['rep']);i,j=divmod(int(row['position']),2)
                assert limit==LEAVES[(rep+i)%3] and FIELDS[(rep+i+j)%2]==name
            else:
                assert row['phase']=='test' and ARMS[(tags.index(tag)+int(row['rep'])+int(row['position']))%4]==name
            if extra:
                cpu=cpus[tags.index(tag)%len(cpus)]
                assert int(row['cpu'])==cpu
                prep=cpuset[cpu];tree_s=prep['tree'].get(name,0.)
            else:
                prep=rec['setup'];tree_s=rec['index'][f'{name}{limit}']['build_s'] if limit else 0.
            assert abs(float(row['prepared_s'])-float(row['cached_s'])-prep['common_s']-tree_s)<1e-7
        if tag==dev:continue
        ids[tag,name]=keep
        witnesses[tag,name]=set(obj['end_witnessed'])
        if cohort=='NYC':assert sorted(keep)==load(NYC/'finish/proofs.json.gz')['sets'][tag]['kept']
        summary.append(dict(cohort=cohort,history=tag,method=name,leaf=limit,exact=int(ct['unresolved']==0),
                            **{k:ct[k] for k in fields},**{k:median(float(r[k]) for r in records) for k in timers},
                            tree_s=tree_s,tree_bytes=rec['index'][f'{name}{limit}']['bytes'] if limit else 0,
                            peak_kib=max(int(r['peak_rss_kib']) for r in records)))
    for tag in tags:
        for arm in ARMS:
            for other in ARMS:assert witnesses[tag,arm]<=ids[tag,other]
    seconds={(r['history'],r['method']):r['cached_s'] for r in summary}
    for arm in ARMS:
        rows=[r for r in summary if r['method']==arm]
        totals.append(dict(cohort=cohort,method=arm,histories=len(rows),leaf=selected.get(arm,0),
                     exact=sum(r['exact'] for r in rows),
                     **{k:sum(r[k] for r in rows) for k in fields+timers},
                     iq_faster=sum(seconds[tag,'ceiling']<seconds[tag,arm] for tag in tags),
                     fastest=sum(seconds[tag,arm]==min(seconds[tag,mtd] for mtd in ARMS) for tag in tags),
                     tree_s=median(r['tree_s'] for r in rows),tree_bytes=rows[0]['tree_bytes'],
                     peak_kib=max(r['peak_kib'] for r in rows)))
    # Scores appear only after all observable proof checks above.
    profile='NYC_2024' if cohort!='London' else 'London_4D'
    for label,user in sorted(users.items()):
        family=user['family'];tag=aliases[user['history']]
        score=(U**user['powers'])@np.asarray(user['weights'])
        gap=score.max()-1.05*score
        truth=set(np.flatnonzero(gap<=1e-12).tolist())
        if 'targets' in user:assert truth==set(user['targets'])
        dif=len(truth^set(np.flatnonzero(gap<=0).tolist()))
        assert all(s*(score[i]-score[j])>=-1e-12 for i,j,s in H[tag])
        joint=all(truth<=ids[tag,a] for a in ARMS)
        assert joint
        for arm in ARMS:
            keep=ids[tag,arm]
            alpha_value=max(0.,max((gap[j] for j in keep-truth),default=0.)) if joint else ''
            scores.append(dict(cohort=cohort,dataset=profile,case=label,history=tag,truth=family,method=arm,
                      range_responses=1,comparisons=14,volunteered=0,turns=15,targets=len(truth),retained=len(keep),
                      fraction=len(keep)/len(X),tolerance_changed=dif,min_abs_gap=float(np.abs(gap).min()),misses=len(truth-keep),
                      precision=len(keep&truth)/len(keep),recall=len(keep&truth)/len(truth),
                      witnessed=len(witnesses[tag,arm]),unresolved=len(keep-witnesses[tag,arm]),
                      joint=int(joint),alpha=alpha_value))
    for family in ['linear','nonlinear']:
        for arm in ('dominance','median','threshold'):
            q=[r for r in scores if r['truth']==family and r['method']=='ceiling']
            p=[r for r in scores if r['truth']==family and r['method']==arm]
            assert [r['case'] for r in q]==[r['case'] for r in p]
            pairs0=[(r['alpha'],s['alpha']) for r,s in zip(q,p) if r['joint'] and s['joint']]
            alpha.append(dict(cohort=cohort,dataset=profile,truth=family,left='ceiling',right=arm,eligible=len(q),joint=len(pairs0),
                        left_mean=statistics.mean(x for x,y in pairs0) if pairs0 else '',
                        right_mean=statistics.mean(y for x,y in pairs0) if pairs0 else '',
                        lower=sum(x-y<-1e-12 for x,y in pairs0),tie=sum(abs(x-y)<=1e-12 for x,y in pairs0),
                        higher=sum(x-y>1e-12 for x,y in pairs0)))
    print('Verified',cohort,len(tags),'distinct histories',len(users),'sessions',flush=True)
    return dict(tuning=tune,summary=summary,totals=totals,quality=scores,paired_alpha=alpha)

def replay_referee(path,D,save):
    """Project the initial 18 profiles onto the original v16 frozen traversal."""
    X,U,V,prior,rank,rec,checker,rivals,lookup,trees=D
    rows=[]
    tree=trees['median',8]
    H=rec['histories']
    for tag in sorted(set(m.unique(H,rec['development']).values())):
        bank=load(path/'NYC'/f'{tag}_dominance0.gz')['bank']
        seen,protects=bank_replay(V,H[tag],bank)
        counts=Counter()
        for name in ('tree','dominance','ceiling'):
            obj=load(m.b.HOME/'measured'/f'{tag}_{name}.json.gz')
            for _,kind,idx,event,*_ in obj['events']:
                if kind=='row':
                    if seen[idx]:
                        assert event!='exclude'
                        counts[name]+=1
                elif kind=='node':
                    assert name=='tree'
                    counts['probes']+=1
                    if event=='open':counts['failed']+=1
                    if protects(tree[idx][1]):
                        counts['blocked']+=1
                        assert event=='open'
        rows.append(dict(history=tag,profiles=len(bank),**{k:counts[k] for k in ('probes','failed','blocked','tree','dominance','ceiling')}))
    report(path/'frozen_probes.csv',rows,save)

def sensitivity(table):
    output=[]
    for cohort in ('NYC','additional','London'):
        data=[r for r in table if r['cohort']==cohort]
        tags=sorted(set(r['history'] for r in data))
        for omitted in tags+['none']:
            sample=[r for r in data if r['history']!=omitted]
            timing={method:sum(r['cached_s'] for r in sample if r['method']==method) for method in ARMS}
            output.append(dict(cohort=cohort,omitted=omitted,n=len(sample)//4,winner=min(timing,key=timing.get),**timing))
    return output

def verify(path,save=False):
    meta=load(path/'environment.json')
    assert meta['sources']==m.metadata() and meta['threads']==1 and meta['reps']==4
    report(path/'construction.csv',extremal(),save)
    tables={}
    for city in ('NYC','London'):
        D=data(path,city)
        if city=='NYC':replay_referee(path,D,save)
        for cohort in (['NYC','additional'] if city=='NYC' else ['London']):
            for name,rows in analyze(path,cohort,D).items():
                tables.setdefault(name,[]).extend(rows)
    report(path/'sensitivity.csv',sensitivity(tables['summary']),save)
    for name,rows in tables.items():report(path/(name+'.csv'),rows,save)
    for row in tables['totals']:
        print(*(row[k] for k in ('cohort','method','row_tests','node_tests','node_failed','unresolved')),round(row['cached_s'],3))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.run and not args.out:ap.error('Provide --out with a fresh destination.')
    target=args.out.resolve() if args.out else HOME/'measured'
    if args.run:
        if target.exists():ap.error('Provide an unused output directory.')
        m.launch(target)
        import more
        more.execute(target)
    verify(target,args.run)
