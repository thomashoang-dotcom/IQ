"""Regress the new range interface against the original archive."""
from certified import *
import json,gzip,csv,hashlib,argparse,io,collections,statistics
import ranges
from types import SimpleNamespace
BASE=Path(__file__).resolve().parent
OLD=ROOT/'v14'/'batch'
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
def check():
    for a,b,y in [(441,399,[True,False]),(441,400,[True,True]),(441,401,[True,True]),(0,0,[True,True])]:
        X=np.array([[a/1024]*6,[b/1024]*6])
        m,w,log=classify(X)
        assert m.tolist()==w.tolist()==y
        assert np.array_equal(classify(X,log)[0],w)
    # Competing axes: the (.16,.16) point requires a mixture.
    X=np.array([[1.,0.],[0.,1.],[.16,.16]])
    m,w,l=classify(X,solver=lambda *a,**k:SimpleNamespace(success=False))
    assert m.all() and not w[-1] and classify(X,l)[0].all()
    assert not classify(X)[0][-1]
    h=[(0,1,'tie'),(1,2,'abstain'),(0,2,'strict'),(1,2,'near')]
    assert parse(h,3)=={'cuts':[(0,1),(1,0),(0,2)],'strict':[(0,2)],'omitted':[(1,2,'abstain'),(1,2,'near')],'turns':5}
    assert witness_ok([1,1,0],h[:3]) and not witness_ok([1,1,1],h)
    assert not witness_ok([1,1,0],h)
    assert witness_ok([0,1],[(0,1,'abstain')])
    for bad in [[(0,1,0)],[(0,1,'tie')]*15]:
        try:parse(bad,2)
        except ValueError:pass
        else:raise AssertionError('Bad response accepted')
    for ev in [[],h,h[:1],h[:2]]:
        out,rec=filter_catalog(X,ev)
        assert np.array_equal(out,filter_catalog(X,ev,rec)[0])
    X=np.array([[441/1024,0],[0,441/1024],[0,400/1024]])
    m,w,l=classify(X)
    assert m.all() and w.all()
    assert witness_ok([21,21,20],[(0,1,'weak')]) and not witness_ok([21,21,20],[(0,1,'strict')])
    print('Threshold, zero, inconclusive, strict, tie, near, abstain and cap checks passed.')
def stat():
    obs=json.loads((OLD/'data/histories.json').read_bytes())
    keys={o['case_id']:(o['matrix'],json.dumps(o['history'],sort_keys=True)) for o in obs}
    by=collections.defaultdict(dict)
    for row in csv.DictReader((ROOT/'orders/measured/cases.csv').open()):
        if row['unit']=='LP' and row['budget']=='36':
            g=by[keys[row['case_id']]];val=float(row['fraction'])
            assert g.setdefault(row['arm'],val)==val and int(row['misses'])==0
    assert len(by)==36
    result=[]
    for a,b in [('box_up','dom_up'),('box_down','dom_down'),('box_up','dom_down')]:
        diff=[r[a]-r[b] for r in by.values()]
        result.append([a,b,len(diff),statistics.mean(r[a] for r in by.values()),statistics.mean(r[b] for r in by.values()),sum(i<0 for i in diff),sum(i==0 for i in diff),sum(i>0 for i in diff)])
    return result
def main(out,generate):
    check()
    out.mkdir(parents=True,exist_ok=True)
    matrices=dict(np.load(OLD/'data/matrices.npz',allow_pickle=False))
    result=[]
    for h,X in sorted(matrices.items()):
        assert hashlib.sha256(X.tobytes()).hexdigest()==h
        original=read(OLD/'results'/('range_'+h[:16]+'.gz'))['log']
        old=ranges.classify(X,original)[0]
        file=out/(h[:16]+'.gz')
        if generate:
            mask,seen,log=classify(X)
            file.write_bytes(gzip.compress(json.dumps(log,separators=(',',':')).encode(),mtime=0))
        m,w,_=classify(X,read(file))
        if generate:assert np.array_equal(m,mask) and np.array_equal(w,seen)
        assert np.array_equal(old,m) and np.array_equal(w,m)
        result.append([h,len(X),int(m.sum()),int((m&~w).sum()),int((old!=m).sum())])
    assert len(result)==28
    for name,keys,rows in [('range','matrix,rows,kept,unknown,changes',result),('orders','ceilings,dominance,distinct,mean_left,mean_right,lower,tie,higher',stat())]:
        f=out/(name+'.csv')
        data=io.StringIO();wr=csv.writer(data);wr.writerow(keys.split(','));wr.writerows(rows)
        if generate:f.write_text(data.getvalue())
        else:assert list(csv.reader(f.open()))==list(csv.reader(data.getvalue().splitlines()))
    print(len(result),'range masks unchanged. All rows resolved.',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    if a.run and not a.out:ap.error('Supply --out with a fresh path.')
    main(a.out or BASE/'measured',a.run)
