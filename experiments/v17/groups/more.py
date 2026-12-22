"""New NYC sessions using the filtered 80-step entropy selector."""
from bench17 import *
from unittest.mock import patch
sys.path.insert(0,str(BASE/'v16/selector'))
import collect_v16 as cv

def buyer(X,index):
    rng=np.random.default_rng(961701+index//2)
    w=rng.dirichlet(np.ones(4))
    p=rng.uniform(.5,1.5,4)
    family='nonlinear' if index%2 else 'linear'
    if not index%2:p=np.ones(4)
    tag=f'{961701+index//2}-{family}'
    return tag,dict(weights=w.tolist(),powers=p.tolist(),history=tag,family=family),X**p@w

def interview(X,index):
    tag,_,scores=buyer(X,index)
    respond=cv.old.user(scores)
    cat=cv.old.Housing(X,cv.old.fixture['names'])
    m=dict(learner=8400000+index//2,opening=dict(text=cv.old.design['opening'],schema=cv.old.fixture['names']),
           range_answer=cv.old.design['range_answer'])
    with patch.object(cv.iq,'_Learner',cv.base.MoreSteps),patch.object(cv.iq,'propose_joint_pairs',cv.filtered):
        _,out,_=cv.base.run_adaptive('entropy',m,cat,respond)
    assert all(cv.eligible(X[i],X[j]) and s==respond(i,j) and s in (-1,1) for i,j,s in out['transcript'])
    return tag,out

def identity():
    return {p.name:file_hash(p) for p in (HOME/'more.py',HOME/'EXTENSION.md',BASE/'v16/selector/collect_v16.py',BASE/'transfer/collect.py', BASE/'v14/acquisition/ablate.py')}

def measure(args):
    dest,cpu,groups,args0=args
    os.sched_setaffinity(0,{cpu})
    X=inputs('NYC')[0]
    H=args0['histories'];selected=args0['leaf']
    simplex(np.eye(4))
    start=clock()
    c=Catalog(X)
    tm=clock()
    c.fit_range()
    t=clock()
    checker=Checker(X,c.sky.tolist())
    done=clock()
    assert np.flatnonzero(c.pre).tolist()==load(dest.parent/'NYC/setup.gz')['pre']
    setup=dict(cpu=cpu,construction=tm-start,range_s=t-tm,checker_s=done-t,common_s=done-start)
    trees={};cost={}
    for method in FIELDS:
        mark=clock()
        tree=tree_index(c.X,c.pre,method,selected[method])
        cost[method]=clock()-mark
        trees[method]=tree
    setup['tree']=cost
    (dest/f'prep-{cpu}.json').write_text(json.dumps(setup,indent=2))
    rows=[]
    for i,tag in groups:
        checks={}
        for rep in range(4):
            k=(i+rep)%4
            for pos,method in enumerate(ARMS[k:]+ARMS[:k]):
                leaf=selected.get(method,0)
                key=f'{tag}_{method}{leaf}'
                obj,r=solve(c,trees.get(method),H[tag],tag,rep,method,checker)
                assert checks.setdefault(key,r['proof'])==r['proof']
                if not rep:write(dest/f'{key}.gz',obj)
                row=dict(tag=tag,phase='test',rep=rep,position=pos,method=method,leaf=leaf,**r)
                row['tree_s']=cost.get(method,0.)
                row['prepared_s']=r['cached_s']+setup['common_s']+row['tree_s']
                row['cpu']=cpu
                rows.append(row)
                csv_save(dest/f'trials-{cpu}.csv',rows)
                print(cpu,tag,rep,method,r['row_tests'],r['node_tests'],round(r['cached_s'],3),r['size'],r['unresolved'],flush=True)
    return rows

def execute(path):
    dest=path/'additional';dest.mkdir(exist_ok=False,parents=True)
    X=np.asarray(inputs('NYC')[0])
    H={}
    for index in range(12):
        tag,out=interview(X,index)
        H[tag]=out['transcript']
        print(tag,digest(H[tag])[:12],out['point_seconds'],flush=True)
        (dest/f'{tag}.json').write_text(json.dumps(out,indent=1,default=lambda n:n.item()))
    aliases={}
    for tag in sorted(H):
        aliases.setdefault(digest(H[tag]),tag)
    tags=sorted(aliases.values())
    print('New unique histories',len(tags),flush=True)
    cpus=sorted(os.sched_getaffinity(0))[:2]
    env=dict(histories=H,tags=tags,leaf=load(path/'NYC/selected.json'),sources=identity(),cpus=cpus)
    (dest/'design.json').write_text(json.dumps(env,indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        allrows=list(pool.map(measure,[(dest,cpu,list(enumerate(tags))[i::len(cpus)],env) for i,cpu in enumerate(cpus)]))
    csv_save(dest/'trials.csv',[row for part in allrows for row in part])
    for cpu in cpus:(dest/f'trials-{cpu}.csv').unlink()
if __name__=='__main__': execute(Path(sys.argv[1]))
