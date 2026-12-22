"""Certified close-choice sensitivity. The proposal and verification logic adapt the supplied v19 referee diagnostic."""
from pathlib import Path
import sys,collections,json,gzip
if not __debug__: raise SystemExit('Enable assertions')
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path[:0]=[str(E/'v19/robust'),str(E/'v14/batch')]
import alternate_search as a
import verifier as v
np=v.np
X=a.X
rivals=[i for i,r in enumerate(X) if not np.any(np.all(X>=r,axis=1)&np.any(X>r,axis=1))]
Z=(X[:,:,None]**np.linspace(.5,1.5,17)).reshape(len(X),-1)

def check(row,h,slot,p):
    mix,dual=p
    assert len(h)==len(dual)==14 and all(type(z)==int and z>=0 for z in dual)
    assert sum(z for i,z in mix)==v.M and all(0<=i<len(X) and type(z)==int and z>0 for i,z in mix)
    for col in X.T:
        net=collections.defaultdict(int)
        net[col[row]]=-21*v.M
        for i,z in mix:net[col[i]]+=20*z
        for j,((w,l),z) in enumerate(zip(h,dual)):
            net[col[l]]+=20*z
            net[col[w]]-=(21 if slot in (-1,j) else 20)*z
        if not v.positive(net,20):return False
    return True
def candidate(row,h,slot):
    w,l=np.asarray(h).T
    c=np.array([1.05 if slot in (-1,j) else 1. for j in range(len(w))])
    B=np.vstack([Z[rivals],Z[l]-c[:,None]*Z[w]])
    z=v.lp(np.r_[np.zeros(len(B)),-1.],A_ub=np.c_[-B.T,np.ones(B.shape[1])],b_ub=-1.05*Z[row],
            A_eq=np.r_[np.ones(len(rivals)),np.zeros(len(h)+1)][None,:], b_eq=[1.],bounds=[(0,None)]*len(B)+[(None,None)])
    p=v.quantize(z,rivals)
    if p is not None and check(row,h,slot,p):return p
def certified(tag,row,h):
    key=tag+'-'+str(row)
    if not replay:
        pool={}
        for slot in [-1,*range(14)]:
            if slot!=-1 and any(k==-1 or d[1][slot]==0 for k,d in pool.items()):continue
            d=candidate(row,h,slot)
            if not d:
                if slot==-1:continue
                return 0
            pool[slot]=d
        cache[key]=pool
    if key not in cache:return 0
    pool={int(k):p for k,p in cache[key].items()}
    remaining=set(range(14))
    for slot,p in pool.items():
        assert slot in range(-1,14) and check(row,h,slot,p)
        if slot==-1:remaining.clear()
        else:remaining-=({slot}|{j for j,x in enumerate(p[1]) if x==0})
    assert not remaining
    return 1 if -1 in pool else 2
def solve(tag,qs,O,P):
    h=[(int(q['a']),int(q['b']))[::int(q['recorded'])] for q in qs]
    assert len(h)==14 and O<=P
    cuts={r:certified(tag,r,h) for r in sorted(P-O)}
    return P-{r for r,t in cuts.items() if t==1}, P-{r for r,t in cuts.items() if t}
import csv,io,argparse
def records(file):
    with file.open() as fp:
        return [r for r in csv.DictReader(fp) if r['condition']=='flip']
def table(path,rows,generate):
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if generate:path.write_bytes(b.getvalue().encode())
    else:assert path.read_bytes()==b.getvalue().encode()
def study(out,generate):
    global cache,replay
    replay=not generate
    if generate:out.mkdir(parents=True,exist_ok=False)
    alt={(r['index'],r['arm']):r for r in json.loads((E/'v19/robust/measured/alternates.json').read_bytes())}
    V=E/'v17/adaptive/measured'
    third=collections.defaultdict(list)
    for q in records(V/'questions.csv'):third[a.key(q)].append(q)
    both={(a.key(r),r['output']):r for r in records(V/'secondary_cases.csv')}
    results=[]
    for proto,events,data in [('first',a.H,a.cases),('third',third,both)]:
        dest=out/(proto+'.json.gz')
        cache=json.load(gzip.open(dest)) if replay else {}
        solutions={};excluded=0
        for k,qs in events.items():
            if (k,'observed') not in data:continue
            o,p=(data[k,arm] for arm in ('observed','protected'))
            if proto=='third' and o['range_fallback']=='1':
                excluded+=1
                continue
            assert o['history']==p['history'] and o['exact']==p['exact']=='1' and o['turns']==p['turns']=='15'
            if proto=='third':assert [int(r['question']) for r in qs if r['recorded']!=r['truthful']]==[3]
            tag=o['history']
            O,P=a.ids(o),a.ids(p)
            if tag not in solutions:solutions[tag]=solve(tag,qs,O,P)
            A,B=solutions[tag]
            assert O<=B<=A<=P
            y=np.array(json.loads((E/'transfer/cases'/('i%02d.json'%k[0])).read_bytes())['scores'])
            T=set(np.flatnonzero(1.05*y>=max(y)-1e-12))
            assert T<=P and len(T)==int(o['targets']) and len(T-O)==int(o['misses'])
            bucket='first' if proto=='first' else ('third_close' if int(qs[2]['close']) else 'third_separated')
            if bucket!='third_separated':assert T<=B
            extra=set()
            if proto=='first':
                assert T<=O
                if k in alt:
                    r=alt[k]
                    extra,_=a.verify(qs,r['powers'],r['mass'])
                    assert extra<=B and extra-O and extra==set(r['true_targets'])
            results.append(dict(bucket=bucket,profile=k[0],selector=k[1],truth=o['truth'],history=tag,turns=15,
              targets=len(T),ordinary=len(O),protected=len(P),all_relaxed=len(A),restricted=len(B),
              removed=len(P-B),ordinary_misses=len(T-O),protected_misses=len(T-P),restricted_misses=len(T-B),
              lost_session=int(bool(T-B)),alternate=len(extra),alternate_misses=len(extra-B),
              lost_ids=' '.join(map(str,sorted(T-B))),retained=' '.join(map(str,sorted(B)))))
        assert excluded==(27 if proto=='third' else 0)
        if generate:dest.write_bytes(gzip.compress(json.dumps(cache,separators=(',',':')).encode(),mtime=0))
    aggregates=[]
    for bucket,n in [('first',89),('third_close',17),('third_separated',64)]:
        rows=[r for r in results if r['bucket']==bucket]
        assert len(rows)==n
        s=dict(bucket=bucket,sessions=n,smaller=sum(r['removed']>0 for r in rows))
        for field in list(rows[0])[6:-2]:s[field]=sum(r[field] for r in rows)
        print(s);aggregates.append(s)
    table(out/'cases.csv',results,generate)
    table(out/'summary.csv',aggregates,generate)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    if opt.run and not opt.out:p.error('Specify a new path')
    study(opt.out or D/'measured',opt.run)
