"""Recompute v16 selector tables from interviews and independently audited proofs."""
import argparse,collections,math,csv,io,itertools,json
from statistics import mean,median
from collect_v16 import (np,old,ver,base,iq,Path,HERE,BASE,ARMS,CAPS,DESIGN,
    inputs,read,sha,key,baseline,prep,eligible,transcripts,generate,save)
from sensitivity import sensitivity
TOL=1e-12

def guard_test():
    from collect_v16 import filtered
    cat=old.Housing(np.array([[.03,.03],[.03,.03],[.5,.5],[.1,.01]]),['a','b'])
    class Dummy:
        def predict(self,X):return np.ones(len(X))
        def predict_particles(self,X):return np.ones((8,len(X)))
    class Fallback:
        def choice(self,seq,size=None,**kw):
            if size is not None:return np.arange(size)
            return 0
        def random(self):return .5
    assert not eligible(cat.X[0],cat.X[1]) and not eligible(cat.X[2],cat.X[0])
    assert eligible(cat.X[0],np.array([.03,.15]))
    assert filtered(cat,Dummy(),set(),Fallback())==[(0,3)]
    assert filtered(cat,Dummy(),{(0,3),(1,3)},Fallback())==[]
    for seed in range(4):
        assert set(filtered(cat,Dummy(),set(),np.random.default_rng(seed)))=={(0,3),(1,3)}

def audit_proofs(path):
    X,c,cx,rec,_,V=prep()
    prior=set(rec['pre'])
    assert len(prior)==63
    fresh=transcripts(path)
    files=list((path/'proofs').glob('*.json.gz'))
    assert len(files)==len(fresh)
    data={}
    for digest,h in fresh.items():
        entry=read(path/'proofs'/(digest+'.json.gz'))
        assert entry['transcript']==h
        a=entry['record']
        live,witnessed,_,_=ver.audit(X,V,cx,prior,h,'ceiling_low',a)
        assert witnessed<=live<=prior and 0<=a['first_s']<=a['seconds']
        data[digest]=dict(ids=sorted(live),unresolved=len(live-witnessed),seconds=a['seconds'],tests=a['tests'])
    print('Audited',len(data),'distinct adaptive proof records, unresolved rows',
          sum(o['unresolved'] for o in data.values()),flush=True)
    return data

def evaluate(X,w,p,scores,probe,r,truth):
    h=r['transcript']
    assert len(h)==len(set(tuple(sorted((i,j))) for i,j,_ in h))==14
    assert all(0<=i<j<len(X) and y==old.user(scores)(i,j) for i,j,y in h)
    assert r['comparisons']==14 and r['range_questions']==1 and r['charged_turns']==15
    assert r['ties']==r['abstentions']==r['volunteered']==0
    point=iq.score_values(X,r['w'],r['p'])
    assert np.allclose(r['point_scores'],point,rtol=0,atol=TOL)
    assert abs(r['probe_rmse']-np.sqrt(np.mean((iq.score_values(probe,r['w'],r['p'])-iq.score_values(probe,w,p))**2)))<TOL
    assert np.allclose(sum(r['w']),1) and min(r['p'])>=.5 and max(r['p'])<=1.5
    assert all(abs(float(r[f])-v)<TOL for f,v in (
        ('weight_l1',np.abs(w-r['w']).sum()),('power_rmse',np.sqrt(np.mean((p-r['p'])**2)))))
    assert np.flatnonzero(base.near(point)).tolist()==r['point']['ids']
    assert set(r['point']['ids'])<=set(r['empirical']['ids'])
    for output in ('point','empirical'):
        target=base.near(scores)
        mask=np.zeros(len(X),dtype=bool)
        mask[r[output]['ids']]=True
        expected=base.metrics(target,mask)
        for k,v in expected.items():
            if k=='ids':assert r[output][k]==v
            else:assert abs(float(r[output][k])-float(v))<TOL
    assert len(r['fits'])==14
    assert r['last_fail']==r['fits'][-1]['nonconverged']
    assert r['ensemble_fail']==sum(z['nonconverged'] for z in r['fits'])
    assert r['point_fail']==sum(not z['point_ok'] for z in r['fits'])
    assert r['target_size']==len(truth)

def rows(path,proofs):
    entries=[]
    masks={}
    for i in range(36):
        X,w,p,y,probe,m,family,seed=old.case(i)
        y2=np.array([math.fsum(float(a)*math.pow(float(x),float(b)) for x,a,b in zip(row,w,p)) for row in X])
        assert np.allclose(y,y2,atol=TOL,rtol=0) and np.array_equal(base.near(y2),base.near(y))
        true=set(np.flatnonzero(base.near(y)).tolist())
        archived=baseline(i)['results']
        for phase in ('fixed','adaptive'):
            group=read(path/phase/f'i{i:02}.json.gz')
            assert [group[k] for k in ('i','seed','truth','stage','learner')]==[i,seed,family,phase,m['learner']]
            lookup={(r['arm'],r['cap']):r for r in group['records']}
            assert len(lookup)==len(group['records'])==6
            for arm,cap in itertools.product(ARMS,CAPS):
                r=lookup[arm,cap]
                alt=lookup[arm,12]
                ref=archived[arm]
                h=r['transcript']
                digest=key(h)
                assert (h!=ref['transcript'])==r['changed']
                evaluate(X,w,p,y,probe,r,true)
                if phase=='fixed':
                    assert h==ref['transcript'] and r['score_digest']==alt['score_digest']
                    # Original live adaptive path and fixed replays can differ across SciPy versions.
                    assert np.allclose(ref['point_scores'],r['point_scores'],rtol=0,atol=1e-7)
                else:
                    assert all(eligible(X[a],X[b]) for a,b,_ in h)
                same=dict(dataset='NYC_2023',phase=phase,arm=arm,cap=cap,seed=seed,truth=family,
                          history=digest,changed_v15=int(r['changed']),changed_12=int(h!=alt['transcript']),
                          turns=r['charged_turns'],ties=r['ties'],volunteered=r['volunteered'],
                          fit_s=r['fit_seconds'],fit_point_fail=r['point_fail'],all_aux_fail=r['ensemble_fail'],
                          final_aux_fail=r['last_fail'],probe_rmse=r['probe_rmse'],weight_l1=r['weight_l1'],
                          power_rmse=r['power_rmse'],top1_hit=int(r['top1_hit']),regret=r['regret'])
                for mode in (['point','empirical','verified'] if phase=='adaptive' else ['point','empirical']):
                    z=proofs[digest] if mode=='verified' else r[mode]
                    ids=set(z['ids'])
                    assert ids and ids<=set(range(len(X)))
                    missed=len(true-ids)
                    if mode=='verified':
                        assert missed==0
                        fresh=proofs[key(alt['transcript'])]
                        changed=int(z['ids']!=fresh['ids'])
                    else:
                        changed=int(z['ids']!=alt[mode]['ids'])
                    tp=len(true&ids)
                    item=dict(**same,output=mode,targets=len(true),misses=missed,full=int(missed==0),
                              size=len(ids),fraction=len(ids)/len(X),precision=tp/len(ids),recall=tp/len(true),
                              f1=2*tp/(len(ids)+len(true)),set_changed_12=changed,
                              unresolved=z.get('unresolved'),tests=z.get('tests'),
                              stage_s=z['seconds'] if mode=='verified' else r.get(mode+'_online_seconds'))
                    entries.append(item)
                    masks[(phase,arm,cap,mode,seed,family)]=(item,y,ids,true)
    return entries,masks

def group_summary(data):
    groups=collections.defaultdict(list)
    fields=('phase','arm','cap','output')
    for row in data:
        for truth in (row['truth'],'both'):
            groups[(truth,)+tuple(row[f] for f in fields)].append(row)
    output=[]
    for group,rs in sorted(groups.items()):
        item=dict(dataset='NYC_2023',truth=group[0],**dict(zip(fields,group[1:])),sessions=len(rs))
        assert len(rs)==(36 if item['truth']=='both' else 18)
        for f in ('targets','misses','full','changed_v15','changed_12','set_changed_12','fit_point_fail','all_aux_fail','final_aux_fail','top1_hit','unresolved'):
            item['sum_'+f]=sum(r[f] for r in rs) if rs[0][f] is not None else None
        for f in ('size','fraction','precision','recall','f1','probe_rmse','weight_l1','power_rmse','regret'):
            item['mean_'+f]=mean(r[f] for r in rs)
        for f in ('fit_s','stage_s'):
            item['median_'+f]=median(r[f] for r in rs) if rs[0][f] is not None else None
        output.append(item)
    return output

def paired(masks):
    pairs=[]
    grouped=[]
    def gap(arg):
        _,scores,mask,target=arg
        assert target<=mask
        return max([0.]+[float(max(scores)-1.05*scores[i]) for i in mask-target])
    contrasts=[(x,80,x,12) for x in ARMS]
    contrasts+=[(x,c,y,c) for x,y in [('entropy','reinforce'),('entropy','random'),('reinforce','random')] for c in CAPS]
    for ph,family in itertools.product(('fixed','adaptive'),('linear','nonlinear')):
        for mode in (['point','empirical','verified'] if ph=='adaptive' else ['point','empirical']):
            for left,lc,right,rc in contrasts:
                group=dict(dataset='NYC_2023',phase=ph,truth=family,output=mode,left=left,left_cap=lc,right=right,right_cap=rc)
                grp=[]
                for seed in DESIGN['seeds']:
                    a,b=(masks[ph,name,cap,mode,seed,family] for name,cap in ((left,lc),(right,rc)))
                    assert np.array_equal(a[1],b[1]) and a[3]==b[3]
                    both=a[0]['full'] and b[0]['full']
                    r=dict(**group,seed=seed,eligible=1,joint=both,left_misses=a[0]['misses'],right_misses=b[0]['misses'],
                           size_delta=a[0]['size']-b[0]['size'],f1_delta=a[0]['f1']-b[0]['f1'],
                           left_alpha=None,right_alpha=None,comparison='',reason='missed target' if not both else '')
                    if both:
                        la,ra=gap(a),gap(b)
                        r.update(left_alpha=la,right_alpha=ra,comparison='tie' if abs(la-ra)<=TOL else 'lower' if la<ra else 'higher')
                    pairs.append(r)
                    grp.append(r)
                joint=[r for r in grp if r['joint']]
                row=dict(**group,eligible=len(grp),joint=len(joint),mean_size_delta=mean(r['size_delta'] for r in grp),
                         mean_f1_delta=mean(r['f1_delta'] for r in grp))
                for a in ('left_alpha','right_alpha'):row[a]=mean(r[a] for r in joint) if joint else None
                for a in ('lower','tie','higher'):row[a]=sum(r['comparison']==a for r in joint)
                grouped.append(row)
    return pairs,grouped

def csv_bytes(rows):
    o=io.StringIO()
    w=csv.DictWriter(o,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return o.getvalue().encode()

def report(path,write):
    guard_test()
    env=json.loads((path/'environment.json').read_text())
    assert env['design']==json.loads(json.dumps(DESIGN))
    assert env['inputs']==inputs() and env['engine_sha256']==sha((HERE/'collect_v16.py').read_bytes())
    proofs=audit_proofs(path)
    cases,masks=rows(path,proofs)
    pairs,summary=paired(masks)
    tables={'cases':cases,'summary':group_summary(cases),'pairs':pairs,'paired_alpha':summary,'sensitivity':sensitivity(pairs,DESIGN['seeds'])}
    for table,data in tables.items():
        f=path/(table+'.csv')
        b=csv_bytes(data)
        if write:save(f,b)
        elif f.read_bytes()!=b:
            # Last-place differences in quantiles across platforms are harmless.
            stored=list(csv.DictReader(io.StringIO(f.read_text())))
            desired=list(csv.DictReader(io.StringIO(b.decode())))
            assert len(stored)==len(desired)
            for a,b in zip(stored,desired):
                assert a.keys()==b.keys()
                for k in a:
                    if a[k]!=b[k]:assert abs(float(a[k])-float(b[k]))<1e-11,(table,k)
    print('Verified selector data and tables:',len(cases),'output records,',len(pairs),'paired rows')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--verify',action='store_true')
    action.add_argument('--run',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    args=p.parse_args()
    if args.run and (not args.out or args.out.resolve().is_relative_to((HERE/'measured').resolve())):
        p.error('Choose --out PATH separate from measured for fresh runs')
    path=args.out.resolve() if args.out else HERE/'measured'
    guard_test()
    if args.run:generate(path,args.workers)
    report(path,args.run)
