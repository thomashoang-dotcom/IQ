"""Audit the measured two-visit report workload or repeat it in a fresh directory."""
import argparse,csv,statistics,io
from delivery import (D,ARMS,CITIES,ORDERS,STAGES,PHASES,old,m,np,pr,sha,hashmask,
                      sources,generate,reference,Path,json)

def table(out,name,rows,save):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    path=out/(name+'.csv')
    if save:
        path.write_bytes(buf.getvalue().encode())
    else:
        assert path.read_bytes()==buf.getvalue().encode(),name

def check_mask(X,req,arm,k,rec,prior,proofs):
    data=rec['proof']
    mask=np.ones(len(X),bool)
    if arm=='verify+screen' and k==0:
        digest=sha(json.dumps(data,sort_keys=True).encode())
        if digest not in proofs:
            base,_,_=pr.classify(X,.5,data['log'])
            proofs[digest]=pr.replay(X,base,req['history'],.5,data['cut'])
        mask=proofs[digest].copy()
    if arm=='verify+screen' and k:
        mask=prior.copy()
    if arm=='screen' or (arm=='verify+screen' and k):
        ids=data['ids']
        assert len(ids)==len(set(ids))==16 and all(type(i)==int and 0<=i<len(X) for i in ids)
        # Independent 64-bit integer check of the 16 actual rivals.
        n,d=(21,20) if k else (441,400)
        lower=(X*(1<<20)).astype(np.int64)
        upper=(lower+1)*n
        for i in ids:
            mask[np.all(upper<lower[i]*d,axis=1)]=False
    assert hashmask(mask)==rec['mask'] and int(mask.sum())==rec['rows']
    return mask

def replay(out,save):
    env=json.loads((out/'identity.json').read_bytes())
    assert env['sources']==sources() and env['threads']==1 and len(env['cpu'])==1
    visits=[];sequences=[];summary=[];alpha=[]
    for city,seed,j,o,X,Y in old.cases():
        prefix=f'{city}_{seed}'
        T=1.05*Y>=Y.max()-1e-12
        req=json.loads((out/(prefix+'_fits.json')).read_bytes())
        assert [q['lower'] for q in req]==[.5,1.]
        for r in req:
            assert r['turns']==15 and r['volunteered']==0 and r['history']==o['history']
            assert r['learner_seed']==seed and r['upper']==1.5 and r['fit_ms']>0
            assert len(r['powers'])==len(r['weights'])==6
            assert all(r['lower']<=p<=r['upper'] for p in r['powers'])
            assert min(r['weights'])>=0 and abs(sum(r['weights'])-1)<1e-10
        old.base.controls(o['matrix'],req[0])
        refs=[reference(X,r,False)[0] for r in req]
        proofs={};payloads={}
        for rep in range(len(ORDERS)):
            batch=m.b.load(out/f'{prefix}_{rep}.gz')
            assert set(batch)==set(ARMS)
            for pos,arm in enumerate(ORDERS[(rep+j)%len(ORDERS)]):
                head=dict(city=city,seed=seed,truth='linear',arm=arm,rep=rep,position=pos)
                assert len(batch[arm])==2
                previous=None
                for k,(r,rec) in enumerate(zip(req,batch[arm])):
                    assert rec['position']==pos and rec['parity'] is True and 0<=rec['ties']<=rec['rows']
                    assert all(rec[a]>=0 for a in PHASES)
                    assert rec['total']==sum(rec[a] for a in PHASES) and rec['total']>0
                    mask=check_mask(X,r,arm,k,rec,previous,proofs)
                    previous=mask
                    assert mask[T].all()
                    key=k,rec['mask']
                    if key not in payloads:
                        encoded=b''.join(refs[k][i] for i in np.flatnonzero(mask))
                        payloads[key]=(sha(encoded),len(encoded))
                    assert payloads[key]==(rec['payload'],rec['size'])
                    visits.append(dict(**head,visit=STAGES[k],turns=15,volunteered=0,rows=int(mask.sum()),
                        targets=int(T.sum()),fraction=float(mask.mean()),precision=float(T.sum()/mask.sum()),
                        recall=1,misses=0,full=1,alpha=max(0.,float(Y.max()-1.05*Y[mask].min())),
                        bytes=rec['size'],boundary_checks=rec['ties'],fit_ms=r['fit_ms'],converged=int(r['converged']),
                        **{f+'_ms':rec[f]/1e6 for f in PHASES+('total',)}))
                a,b=batch[arm]
                total=(a['total']+b['total'])/1e6
                sequences.append(dict(**head,first_rows=a['rows'],rows=b['rows'],first=a['total']/1e6,
                    narrow=b['total']/1e6,combined=total,both_with_fit=total+sum(q['fit_ms'] for q in req),
                    both_reports=a['rows']+b['rows'],both_bytes=a['size']+b['size'],
                    **{f+'_ms':(a[f]+b[f])/1e6 for f in PHASES}))
    for city in CITIES:
        for arm in ARMS:
            by=[r for r in sequences if r['city']==city and r['arm']==arm]
            assert len(by)==len(m.SEEDS)*len(ORDERS)
            keys=list(by[0])[6:]
            summary.append(dict(city=city,arm=arm,inputs=len(m.SEEDS),reps=len(ORDERS),
                **{key:sum(statistics.median(x[key] for x in by if x['seed']==s) for s in m.SEEDS)
                     for key in keys}))
        for visit in STAGES:
            def values(arm):
                return {r['seed']:r['alpha'] for r in visits if r['city']==city and r['arm']==arm
                        and r['visit']==visit and r['rep']==0 and r['full']}
            for left,right in [('verify+screen','screen'),('verify+screen','all'),('screen','all')]:
                a,b=values(left),values(right)
                assert set(a)==set(b)==set(m.SEEDS)
                delta=[a[s]-b[s] for s in m.SEEDS]
                alpha.append(dict(city=city,truth='linear',visit=visit,left=left,right=right,
                    eligible=3,joint=3,alpha_left=statistics.mean(a.values()),alpha_right=statistics.mean(b.values()),
                    lower=sum(v< -1e-12 for v in delta),tie=sum(abs(v)<=1e-12 for v in delta),
                    higher=sum(v>1e-12 for v in delta)))
    for name,rows in [('summary',summary),('trials',visits),('sequences',sequences),('paired_alpha',alpha)]:
        table(out,name,rows,save)
    print('Verified',len(visits),'visits and',len(sequences),'two-visit sequences.')
    print((out/'summary.csv').read_text())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--run',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.run:
        if not args.out or args.out.resolve()==(D/'measured').resolve():
            parser.error('Choose a separate output directory.')
        generate(args.out)
    replay(args.out or D/'measured',args.run)
