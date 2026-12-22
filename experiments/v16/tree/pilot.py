"""Post hoc portability check on the 128-row NYC 2023 catalog, run in a fresh process."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import json, platform
import bench as b
from bench import np,clock,HOME,load,csv_save,digest,file_hash
SRC=HOME.parents[1]/'transfer'
CERT=HOME.parents[1]/'cert23'
sys.path.insert(0,str(CERT))
import verify23 as v
class IndexCatalog(v.SmallCatalog):
    # The 2023 wrapper sets expansion for the whole run. Restore the v14 call
    # with an explicit flag for each attempt, including fixed synthetic corners.
    proof_box=b.Catalog.proof_box

def histories():
    # No hidden scores or oracle utility parameters passed to any search routine.
    raw=load(SRC/'interviews.json')
    cases=[(i,row['id'],row['history']) for i,row in enumerate(raw) if row['arm']=='entropy']
    groups={}
    for pos,case,h in cases:
        assert len(h)==14 and all(abs(a)==1 for i,j,a in h)
        tag=digest(h)
        unit=groups.setdefault(tag,dict(label=case,history=h,ids=[]))
        unit['ids'].append((pos,case))
    assert len(cases)==36 and len(groups)==31
    return list(groups.values())

def job(arg):
    cpu,tasks,dest,reps=arg
    os.sched_setaffinity(0,{cpu})
    X=load(SRC/'fixture.json')['X']
    b.simplex(np.eye(4))
    start=clock()
    c=IndexCatalog(X)
    c.order=c.order[::-1]
    t=clock()
    info=c.fit_range()
    after=clock()
    checker=b.Checker(X,b.cover(c.X))
    u=clock()
    tree=b.make_tree(c.X,c.pre)
    end=clock()
    meta=dict(cpu=cpu,catalog_s=t-start,range_s=after-t,cover_s=u-after,tree_s=end-u,
              common_s=u-start,range_info=info,tree_bytes=b.size_tree(tree),nodes=len(tree),
              index=digest([[k,node[0].tolist(),node[1]] for k,node in tree.items()]))
    (dest/f'preparation-{cpu}.json').write_text(json.dumps(meta,indent=2))
    assert np.flatnonzero(c.pre).tolist()==load(CERT/'measured/range.gz')['proofs']['pre']
    rows=[]
    for i,case in tasks:
        tag=case['label']
        sigs={}
        for rep in range(reps):
            for pos,name in enumerate(b.arms(i,rep)):
                obj,stats=b.solve(c,tree,case['history'],tag,rep+1,name,checker)
                assert sigs.setdefault(name,stats['proof'])==stats['proof']
                if rep==0:b.write(dest/f'{tag}_{name}.json.gz',obj)
                row=dict(history=tag,rep=rep+1,position=pos+1,arm=name,cpu=cpu,
                         cold_sum_s=stats['cached_s']+meta['common_s']+(meta['tree_s'] if name=='tree' else 0),**stats)
                rows.append(row)
        print(cpu,tag,stats['size'],stats['unresolved'],flush=True)
        csv_save(dest/f'partial-{cpu}.csv',rows)
    return rows

def launch(dest):
    main=load(dest/'environment.json')
    dest=dest/'pilot'
    dest.mkdir(exist_ok=False)
    cpus=main['cpus']
    reps=main['reps']
    tasks=list(enumerate(histories()))
    if main['smoke']:tasks=tasks[:1]
    env=dict(program=file_hash(Path(__file__)),bench=file_hash(HOME/'bench.py'),wrapper=file_hash(CERT/'verify23.py'),
             input_sha256={f:file_hash(SRC/f) for f in ('fixture.json','interviews.json')},cpus=cpus,reps=reps,
             transfer_ids=[c['label'] for i,c in tasks],leaf=b.LEAF,smoke=main['smoke'],
             python=sys.version,os=platform.platform(),numpy=np.__version__,scipy=b.scipy.__version__)
    (dest/'environment.json').write_text(json.dumps(env,indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        sets=list(pool.map(job,[(cpu,tasks[i::len(cpus)],dest,reps) for i,cpu in enumerate(cpus)]))
    csv_save(dest/'trials.csv',[row for group in sets for row in group])
    for cpu in cpus:(dest/f'partial-{cpu}.csv').unlink()
if __name__=='__main__':launch(Path(sys.argv[1]))
