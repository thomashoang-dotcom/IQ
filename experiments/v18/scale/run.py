"""Replay or repeat the NYC and London scale study. See README.md."""
import argparse,bisect,gzip,math,statistics
from collections import Counter,defaultdict
from measure import *
import audit17
FAMILIES=('linear','nonlinear')
POINTS=(*LIMITS,'finish')
LP_TYPES=('row','conflict','witness','box')

def prepare(city):
    xx,H,saved=inputs(city)
    V=v.bounds(xx)
    q=max(range(len(xx)),key=lambda i:min(xx[i]))
    prior=v.check.range_mask(saved,V,q)
    cx=finish_check.Checker(xx,saved['rivals'])
    return xx,H,prior,V,cx

def replay(xx,prior,V,cx,bs,r):
    """Independently verify the signed support, all transitions and final IDs.

    Each row starts with a bit for each possible branch. Keep the event
    where the last bit is cleared and the first event witnessing that row.
    This permits exact prefix replay even when repeated timings vary.
    """
    signed=[set(e.pairlist(g)) for g in bs]
    num=len(bs)
    assert num==len(r['conflict']) and num<=14
    init=(1<<num)-1
    for j,lam in enumerate(r['conflict']):
        if lam is not None:
            audit17.check_conflict(xx,bs[j],lam)
            init^=1<<j
    assert init or r['arm']=='single'
    live=np.zeros(len(xx),dtype=np.uint16)
    live[sorted(prior)]=init
    dies=np.where(live>0,len(r['ops'])+1,0)
    birth=np.full(len(xx),len(r['ops'])+1)
    cols=np.asarray(xx).T.copy()
    trans=0
    for event,(_,b,x,kind,*data) in enumerate(r['ops'],1):
        assert type(b) is int and 0<=b<num and v.check.row(x)
        assert live[x]&(1<<b) and birth[x]>=event
        h=bs[b]
        if kind=='cut':
            cut,pi,lam=data
            z=audit17.check_ceiling(xx,h,cut,v.check.masses(pi),lam)
            support={p for p,l in zip(e.pairlist(h),lam) if l}
            assert support<=signed[b]
            accepts=sum(1<<j for j in range(num) if j==b or
                        (r['arm']=='omit_share' and support<=signed[j]))
            mask=(cols[0]<=z[0])&(cols[1]<=z[1])&(cols[2]<=z[2])&(cols[3]<=z[3])
            assert mask[x]
            ids=np.flatnonzero(mask&(live!=0))
            if accepts!=(1<<b):
                trans+=sum((int(k)&(accepts^(1<<b))).bit_count() for k in live[ids])
            live[ids]&=65535^accepts
            dies[ids[live[ids]==0]]=event
            assert not live[x]&(1<<b)
        elif kind=='profile':
            known=v.check.witness(data[0],V,h)
            assert x in known and all(live[u]&(1<<b) for u in known)
            keep=list(known)
            birth[keep]=np.minimum(birth[keep],event)
        elif kind=='w':
            cx.witness(x,e.pairlist(h),*data)
            birth[x]=event
        else:
            assert kind=='e'
            cx.exclude(x,e.pairlist(h),*data)
            live[x]^=1<<b
            if live[x]==0:dies[x]=event
    assert trans==r['transferred']
    return dies,birth

def audit_trial(r,bs,sources,xx,prior,V,cx,memo):
    assert r['sources']==sources
    assert r['environment']['threads']==1 and len(r['environment']['affinity'])==1
    assert 0<=r['screen']<=r['first']<=r['seconds']
    ticks=[z[0] for z in r['ops']]
    assert ticks==sorted(ticks)
    for t,b,x,kind,*z in r['ops']:
        assert r['screen']<=t<=r['seconds']
        assert t<=r['first'] if kind in ('cut','profile') else t>=r['first']
    assert [k[0] for k in r['rss']]==sorted([0.,r['screen'],r['first'],r['seconds'],*ticks])
    assert r['rss'][-1][1]==r['peak_kib']
    samples=sorted(r['rss']+[[t,k] for t,key,k in r['completed']])
    rss=[k for t,k in samples]
    assert rss[0]>0 and rss==sorted(rss) and rss[-1]==r['peak_kib']
    assert [t for t,*_ in r['completed']]==sorted(t for t,*_ in r['completed'])
    assert all(0<=t<=r['seconds'] and key in LP_TYPES for t,key,k in r['completed'])
    ct=Counter(key for t,key,k in r['completed'])
    assert (ct['row'],ct['conflict'],ct['box'])==(r['tests'],len(bs),r['boxes'])
    assert all(t<=r['screen'] for t,key,k in r['completed'] if key=='conflict')
    identity=g.digest([bs,r['arm'],r['conflict'],[op[1:] for op in r['ops']],r['transferred']])
    if identity not in memo:
        memo[identity]=replay(xx,prior,V,cx,bs,r)
    dies,birth=memo[identity]
    for point in POINTS:
        cap=r['seconds'] if point=='finish' else min(r['seconds'],point)
        count=bisect.bisect_right(ticks,cap)
        outer=set(np.flatnonzero(dies>count).tolist())
        seen=set(np.flatnonzero(birth<=count).tolist())
        assert seen<=outer<=prior
        if point=='finish':
            assert r['outer']==sorted(outer) and r['seen']==sorted(seen)
        screened=cap>=r['screen']
        conflicts=sum(l is not None for l in r['conflict']) if screened else 0
        fallback=r['arm']=='single' and conflicts==1
        if fallback or not screened:
            outer,seen=prior,set()
        completed=Counter(key for t,key,k in r['completed'] if t<=cap)
        stamp=max(k for t,k in samples if t<=cap)
        stats=dict(limit=point,elapsed_s=cap,finished=int(cap==r['seconds']),proof_events=count,
                   row_lp=completed['row'],screen_lp=completed['conflict'],witness_lp=completed['witness'],
                   box_lp=completed['box'],all_lp=sum(completed.values()),peak_kib=stamp,
                   conflicts=conflicts,fallback=int(fallback),kept=len(outer),witnessed=len(seen),
                   unresolved=len(outer-seen),exact=int(seen==outer and not fallback))
        yield stats,outer,seen

def evaluate(city,histories,X):
    """Reconstruct only the evaluation side. Search never uses these scores."""
    users=g.users(city)
    for key,u in users.items():
        if city=='NYC' and not u['history'].startswith('73141-'):continue
        y=np.asarray(X)**u['powers']@np.array(u['weights'])
        gap=max(y)-1.05*y
        targets=set(np.flatnonzero(gap<=1e-12).tolist())
        assert all((y[i]-y[j])*a>0 for i,j,a in histories[u['history']])
        assert targets==set(u.get('targets',targets))
        tag=NYC if city=='NYC' else g.unique(histories,'38730-linear')[u['history']]
        yield tag,key,u['family'],targets,gap

def assess(head,ids,truths):
    for tag,key,fam,target,gap in truths:
        if tag!=head['tag']:continue
        n=len(ids)
        k=len(target&ids)
        misses=len(target)-k
        turns=0 if head['arm']=='all' else (1 if head['arm']=='range' else 15)
        yield dict(**head,case=key,truth=fam,range_turns=int(turns>0),comparisons=max(turns-1,0),volunteered=0,turns=turns,
                   targets=len(target),retained_targets=k,misses=misses,full=int(not misses),
                   precision=k/n if n else 0.,recall=k/len(target),f1=2*k/(n+len(target)),fraction=n/len(gap),
                   alpha_reason='missed_target' if misses else '',alpha='' if misses else max([0.]+[float(gap[x]) for x in ids-target]),
                   missed_ids=' '.join(map(str,sorted(target-ids))),
                   retained_target_ids=' '.join(map(str,sorted(target&ids))))

def paired(cases):
    pool=defaultdict(dict)
    for z in cases:
        k=tuple(z[f] for f in ('city','condition','limit','rep','truth'))
        pool[k].setdefault(z['arm'],{})[z['case']]=z
    rows=[]
    for (city,condition,point,rep,family),data in pool.items():
        for ref in ('omit','single','range','all'):
            A,B=data['omit_share'],data[ref]
            assert A.keys()==B.keys()
            ids=[i for i in A if A[i]['full'] and B[i]['full']]
            ds=[A[i]['alpha']-B[i]['alpha'] for i in ids]
            alpha=lambda M:statistics.mean(M[i]['alpha'] for i in ids) if ids else ''
            rows.append(dict(city=city,condition=condition,limit=point,rep=rep,truth=family,
                             left='omit_share',right=ref,eligible=len(A),joint=len(ids),
                             left_alpha=alpha(A),right_alpha=alpha(B),
                             lower=sum(x< -1e-12 for x in ds),tie=sum(abs(x)<=1e-12 for x in ds),higher=sum(x>1e-12 for x in ds)))
    return rows

def summarize(times):
    by=defaultdict(list)
    for t in times:
        key=tuple(t[f] for f in ('city','tag','condition','arm','limit'))
        by[key].append(t)
    med=[]
    for (city,tag,condition,arm,point),gg in by.items():
        col=lambda k:[r[k] for r in gg]
        rec=dict(city=city,tag=tag,condition=condition,arm=arm,limit=point,trials=len(gg),
                 finished=sum(col('finished')),resolved_trials=sum(col('exact')),fallback_trials=sum(col('fallback')))
        for k in ('elapsed_s','row_lp','screen_lp','witness_lp','box_lp','all_lp','peak_kib','kept','witnessed','unresolved','conflicts'):
            rec[k]=statistics.median(col(k))
        rec.update(min_s=min(col('elapsed_s')),max_s=max(col('elapsed_s')),max_kib=max(col('peak_kib')))
        med.append(rec)
    allrows=defaultdict(list)
    for r in med:allrows[(r['city'],r['condition'],r['arm'],r['limit'])].append(r)
    agg=[]
    for (city,condition,arm,point),gg in allrows.items():
        d=dict(city=city,condition=condition,arm=arm,limit=point,histories=len(gg))
        for k in ('trials','finished','resolved_trials','fallback_trials','elapsed_s','row_lp','screen_lp','witness_lp','box_lp','all_lp','kept','witnessed','unresolved','conflicts'):
            d[k]=sum(r[k] for r in gg)
        d['max_kib']=max(r['max_kib'] for r in gg)
        agg.append(d)
    return med,agg

def table(path,rows,write):
    if write:v.s.csv_save(path,rows)
    data=v.check.read_csv(path)
    assert len(data)==len(rows)
    for a,b in zip(data,rows):
        assert a.keys()==b.keys()
        for k,x in b.items():
            if isinstance(x,float):assert math.isclose(float(a[k]),x,rel_tol=1e-12,abs_tol=1e-13),(path,k,x,a[k])
            else:assert str(x)==a[k],(path,k,x,a[k])

def report(out,write=False):
    times=[];cases=[];support=[];log={};sets={};final={};sources=fingerprints()
    for city in ('NYC','London'):
        xx,H,prior,V,cx=prepare(city)
        truths=list(evaluate(city,H,xx))
        memo={}
        assert len(truths)==(2 if city=='NYC' else 6)
        for setting in settings():
            if city!=setting[0]:continue
            for filename,job in trials(setting):
                r=v.check.load(out/filename)
                _,tag,condition,arm,rep,pos=job
                assert (r['city'],r['tag'],r['condition'],r['arm'],r['repetition'],r['position'])==job
                h=transcript(H[tag],condition)
                bs=branches(h,arm)
                head=dict(city=city,tag=tag,condition=condition,arm=arm,rep=rep,position=pos)
                entry={}
                sizes=[sum(w>0 for w in op[6]) for op in r['ops'] if op[3]=='cut']
                n=len(bs)-sum(z is not None for z in r['conflict'])
                support.append(dict(**head,branches=len(bs),viable_or_undecided=n,
                     ceiling_proofs=len(sizes),zero_support=sum(k==0 for k in sizes),
                     min_support=min(sizes,default=''),median_support=statistics.median(sizes) if sizes else '',
                     max_support=max(sizes,default=''),transferred_row_branch_pairs=r['transferred'],
                     screening_s=r['screen'],pivot_stage_s=r['first']-r['screen'],refinement_s=r['seconds']-r['first']))
                for data,outer,seen in audit_trial(r,bs,sources,xx,prior,V,cx,memo):
                    def token(ids):
                        values=sorted(ids);key=g.digest(values)
                        assert sets.setdefault(key,values)==values
                        return key
                    key=token(outer)
                    bounds=dict(outer=key,witnessed=token(seen))
                    point=data['limit']
                    entry[str(point)]=bounds
                    times.append(dict(**head,**data,outer_hash=key,witness_hash=bounds['witnessed']))
                    base=dict(**head,limit=point,kept=len(outer),exact=data['exact'],fallback=data['fallback'])
                    assessed=list(assess(base,outer,truths))
                    if arm!='single' or condition=='clean':
                        assert all(z['full'] for z in assessed)
                    cases.extend(assessed)
                    if arm=='omit_share':
                        for reference,ids in [('range',prior),('all',set(range(len(xx))))]:
                            control=dict(base,arm=reference,kept=len(ids),exact='',position='',fallback='')
                            cases.extend(assess(control,ids,truths))
                    if point=='finish' and data['exact']:
                        k=(tag,condition,arm!='single')
                        assert final.setdefault(k,key)==key
                        if condition=='clean' and arm=='single':
                            original=v.check.load(ROOT/'v17/groups/measured'/city/(tag+'_ceiling0.gz'))
                            assert sorted(outer)==original['end']==original['end_witnessed']
                log[filename]=entry
        print('Verified',city,len(memo),'distinct execution ledgers',flush=True)
    for (tag,condition,protected),token_id in final.items():
        if condition=='clean' and protected and (tag,condition,False) in final:
            assert set(sets[final[tag,condition,False]])<=set(sets[token_id])
    assert len(times)==len(POINTS)*sum(n*len(ARMS) for _,_,_,n in settings())
    assert all(a['targets']==a['retained_targets'] for a in cases if a['arm']!='single')
    for a in cases:
        assert a['turns']==(0 if a['arm']=='all' else 1 if a['arm']=='range' else 15)
        assert (a['alpha']=='')==(a['full']==0)
    med,agg=summarize(times)
    archive=out/'snapshots.gz'
    payload=dict(sets=sets,by_trial=log)
    if write:v.s.write(archive,payload)
    assert v.check.load(archive)==payload
    for name,rows in [('times',times),('cases',cases),('support',support),('summary',med),('totals',agg),('paired_alpha',paired(cases))]:
        table(out/(name+'.csv'),rows,write)
    print((out/'totals.csv').read_text())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    dest=args.out.resolve() if args.out else HERE/'measured'
    if args.run:
        if not args.out or dest.is_relative_to(HERE):ap.error('Choose a separate output folder')
        import launch
        launch.go(dest)
    report(dest,args.run)
