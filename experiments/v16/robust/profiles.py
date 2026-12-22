"""Freeze new entropy interviews separately from the online verification timers."""
from pathlib import Path
import json,sys,os
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'transfer'))
import collect as c
from collect import np
plan=json.loads((HERE/'plan.json').read_text())
def generate():
    X=np.array(c.fixture['X'])
    m=dict(opening=dict(text=c.design['opening'],schema=c.fixture['names']),range_answer=c.design['range_answer'])
    cat=c.Housing(X,c.fixture['names'])
    for seed in plan['new_weights']:
        m['learner']=9000000+seed
        rng=np.random.default_rng(seed)
        w=rng.dirichlet(np.ones(4))
        for name,p in [('linear',np.ones(4)),('nonlinear',rng.uniform(.5,1.5,4))]:
            y=c.iq.score_values(X,w,p)
            _,out,_=c.base.run_adaptive('entropy',m,cat,c.user(y))
            h=out['transcript']
            assert len(h)==14 and all(a in [-1,1] and a==c.user(y)(i,j) for i,j,a in h)
            yield dict(id=str(seed)+name[0],seed=seed,truth=name,history=h,scores=y.tolist(),w=w.tolist(),p=p.tolist(),acquisition=out)
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for row in generate():
        print(row['id'],flush=True)
        rows.append(row)
    path=out/'profiles.json'
    path.with_suffix('.part').write_text(json.dumps(rows,separators=(',',':')))
    path.with_suffix('.part').replace(path)
