"""Two additional structured rental catalogs. See PLAN.md."""
import concurrent.futures,subprocess,csv,statistics
from solve import *
HERE=Path(__file__).resolve().parent
ARMS=['omit','omit_share']
def make(city):
    src=ROOT/'v14/batch/data'
    record=next(i for i in json.loads((src/'histories.json').read_bytes()) if i['case_id']==f'uci_{city}_n1000_structured_linear_s73137_neutral')
    with np.load(src/'matrices.npz',allow_pickle=False) as z:X=z[record['matrix']]
    assert hashlib.sha256(X.tobytes()).hexdigest()==record['matrix']
    X=X[:,:4].copy()
    hs={}
    for seed in [49301,49302]:
        rng=np.random.default_rng(seed)
        w=rng.dirichlet(np.ones(4));p=rng.uniform(.5,1.5,4)
        ids=rng.permutation(len(X)).tolist()
        pairs=[]
        while len(pairs)<14:
            i,j=ids.pop(),ids.pop()
            if (X[i]>X[j]).any() and (X[i]<X[j]).any():pairs.append((i,j))
        for fam,b in [('linear',np.ones(4)),('nonlinear',p)]:
            y=X**b@w
            assert all(abs(y[i]-y[j])>1e-10 for i,j in pairs)
            h=[[i,j] if y[i]>y[j] else [j,i] for i,j in pairs]
            key=digest(h)
            data=dict(X=X.tolist(),answers=h,trusted=True,interval=[.5,1.5],epsilon=.05)
            hs.setdefault(key,(data,[]))[1].append((seed,fam,y))
    return hs
def names(city,key):
    for i in (0,1):
        for j,arm in enumerate(ARMS[::1 if not i else -1]):
            yield f'{city}-{key[:10]}-{i}-{arm}.gz',arm,i,j
def worker(x):
    cpu,out,keys=x
    for city,key in keys:
        for filename,arm,i,j in names(city,key):
            subprocess.run([sys.executable,'-B',__file__,'trial',city,key,arm,str(i),str(j),str(cpu),out/filename],check=True)
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    jobs=[(city,key) for city in ['dallas','denver'] for key in make(city)]
    cpus=sorted(os.sched_getaffinity(0))[:3]
    with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:
        list(pool.map(worker,[(cpu,out,jobs[i::len(cpus)]) for i,cpu in enumerate(cpus)]))
def save(out,stem,rows,write):
    from io import StringIO
    b=StringIO()
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    f=out/(stem+'.csv')
    if write:f.write_bytes(b.getvalue().encode())
    else:assert f.read_bytes()==b.getvalue().encode()
def check(out,write=False):
    summary=[];details=[];buyers=[];alpha=[]
    for city in ['dallas','denver']:
        histories=make(city)
        for key,(data,group) in histories.items():
            old=None
            for filename,arm,i,pos in names(city,key):
                r=m.v.check.load(out/filename)
                assert (arm,i,pos)==(r['arm'],r['rep'],r['position'])
                assert r['sources']==m.fingerprints() and r['code']==digest_files()
                result=replay(data,r)
                assert result==old or old is None
                old=result
                ids=result['retained']
                q=dict(city=city,history=key[:10],rep=i,position=pos,arm=arm,branches=len(r['indices']),viable=sum(a is None for a in r['conflict']),status=result['status'],rows=len(ids),unresolved=len(result['unresolved']),row_lp=r['tests'],all_lp=r['all_lp'],search_s=r['search_s'],prep_s=r['prep_s'])
                q['combined_s']=q['search_s']+q['prep_s']
                details.append(q)
                if i==0:
                    for seed,fam,y in group:
                        gap=y.max()-1.05*y
                        T=set(np.flatnonzero(gap<=1e-12).tolist())
                        S=set(ids);miss=len(T-S)
                        assert not miss
                        buyers.append(dict(city=city,history=key[:10],arm=arm,seed=seed,truth=fam,turns=15,range_turns=1,comparisons=14,volunteered=0,targets=len(T),retained=len(S),fraction=len(S)/len(y),recall=len(T&S)/len(T),precision=len(T&S)/len(S),misses=miss,alpha=max([0.]+[float(gap[t]) for t in S-T])))
        for arm in ARMS:
            rows=[t for t in details if t['city']==city and t['arm']==arm]
            stat=dict(city=city,arm=arm,histories=len(histories),trials=len(rows),exact=sum(t['status']=='exact' for t in rows))
            for name in ('branches','viable','rows','unresolved','row_lp','all_lp','search_s','prep_s','combined_s'):
                stat[name]=sum(statistics.median(t[name] for t in rows if t['history']==key[:10]) for key in histories)
            summary.append(stat)
            print(stat,flush=True)
        for fam in ('linear','nonlinear'):
            A,B=[[t for t in buyers if (t['city'],t['arm'],t['truth'])==(city,arm,fam)] for arm in ARMS]
            assert len(A)==len(B)==2 and all(a['seed']==b['seed'] and a['alpha']==b['alpha'] for a,b in zip(A,B))
            alpha.append(dict(city=city,truth=fam,eligible=len(A),joint=len(A),targets=sum(t['targets'] for t in A),separate=statistics.mean(t['alpha'] for t in A),transfer=statistics.mean(t['alpha'] for t in B),lower=0,tied=len(A),higher=0))
    for k,a in [('summary',summary),('times',details),('buyers',buyers),('paired_alpha',alpha)]:save(out,k,a,write)
def digest_files():
    return [hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ['study.py','solve.py','PLAN.md']]
if __name__=='__main__':
    if sys.argv[1]=='trial':
        city,key,arm,rep,j,cpu,file=sys.argv[2:]
        os.sched_setaffinity(0,{int(cpu)})
        data=make(city)[key][0]
        r=solver(data,arm)
        r.update(rep=int(rep),position=int(j),code=digest_files(),sources=m.fingerprints())
        m.v.s.write(Path(file),r)
        print(city,key[:10],arm,rep,round(r['search_s'],3),r['tests'],len(r['outer']),len(r['seen']),flush=True)
    else:
        parser=argparse.ArgumentParser()
        g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
        parser.add_argument('--out',type=Path)
        args=parser.parse_args()
        if args.run:
            assert args.out
            run(args.out)
        check(args.out or HERE/'measured',args.run)
