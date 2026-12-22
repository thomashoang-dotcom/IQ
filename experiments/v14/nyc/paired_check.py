"""Check both methods on every NYC trial with no fitting or LP solver."""
from check import load,read_csv,ROWS,range_mask,floor_power,check_cut,masses,witness
from finish_check import pairs,Checker,inputs
from statistics import median
import json,argparse,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
def check(folder):
    X,h=inputs()
    V=[[tuple(floor_power(z,k,32) for k in (1,2,3)) for z in x] for x in X]
    prior=range_mask(load(BASE/'results/range.json.gz'),V,max(ROWS,key=lambda i:min(X[i])))
    old=load(BASE/'finish/proofs.json.gz')
    checker=Checker(X,old['cover'])
    env=load(folder/'environment.json')
    for n,s in env['files'].items():
        assert hashlib.sha256((BASE/n).read_bytes()).hexdigest()==s
    trials=read_csv(folder/'trials.csv')
    summ=read_csv(folder/'summary.csv')
    assert len(summ)==6 and {r['history'] for r in summ}==set(old['sets'])
    assert len(trials)==12*env['reps']
    for line in summ:
        tag=line['history']
        choices=pairs(h[tag])
        for method in ('box','row'):
            rows=[r for r in trials if r['method']==method and r['history']==tag]
            assert len(rows)==env['reps']
            obj=load(folder/(tag+'_'+method+'.json.gz'))
            kept=set(prior)
            seen=set()
            for what,x,*data in obj['objects']:
                assert x in kept-seen
                if what=='exclude':
                    cut,pi,lam=data
                    z=check_cut(X,h[tag],cut,masses(pi),lam)
                    if method=='row':
                        assert cut==[x]*4
                        kept.remove(x)
                    else:
                        kept={i for i in kept if any(a>b for a,b in zip(X[i],z))}
                    assert x not in kept
                    # Search serializes integer rival keys as decimal strings.
                    pi2=masses(pi)
                    pi.clear()
                    pi.update(pi2)
                else:
                    assert what=='witness'
                    members=witness(data[0],V,h[tag])
                    assert x in members
                    seen|=members
                assert seen<=kept
            assert sorted(kept)==obj['kept'] and sorted(seen)==obj['witnessed']
            for t,x,*data in obj['finish']:
                assert x in kept-seen
                if t=='w':
                    checker.witness(x,choices,*data)
                    seen.add(x)
                else:
                    assert t=='e'
                    checker.exclude(x,choices,data[0])
                    kept.remove(x)
            assert seen==kept and sorted(kept)==obj['end']==old['sets'][tag]['kept']
            proof=hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
            assert all(r['proof']==proof and int(r['size'])==len(kept) and float(r['seconds'])>=float(r['base'])>0 for r in rows)
            for k in ('tests','seconds','size'):
                assert float(line[method+'_'+k])==median(float(r[k]) for r in rows)
        assert abs(float(line['ratio'])-float(line['row_seconds'])/float(line['box_seconds']))<1e-10
        print(tag,'both exact, median row / ceiling time ratio',line['ratio'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=BASE/'paired')
    check(ap.parse_args().output)
