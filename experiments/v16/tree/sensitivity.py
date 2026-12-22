"""Post hoc fixed-index sensitivity. This separate experiment rotates three additional leaf sizes."""
import sys
sys.dont_write_bytecode=True
import bench as b
import os, json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from bench import clock, np
SIZES=(2,32,128)
def order(i,rep):
    r=(i+rep)%3
    return SIZES[r:]+SIZES[:r]

def job(arg):
    cpu,tags,dest,reps=arg
    os.sched_setaffinity(0,{cpu})
    xx,h=b.inputs()
    b.simplex(np.eye(4))
    start=clock()
    c=b.Catalog(xx)
    c.order=c.order[::-1]
    t=clock()
    info=c.fit_range()
    after=clock()
    checker=b.Checker(xx,b.cover(c.X))
    u=clock()
    assert np.flatnonzero(c.pre).tolist()==b.load(b.NYC/'results/range.json.gz')['pre']
    meta=dict(cpu=cpu,catalog_s=t-start,range_s=after-t,cover_s=u-after,
              common_s=u-start,range_info=info,indices={})
    trees={}
    for size in order(cpu,0):
        b.LEAF=size
        begin=clock()
        tree=b.make_tree(c.X,c.pre)
        elapsed=clock()-begin
        trees[size]=tree
        meta['indices'][size]=dict(tree_s=elapsed,tree_bytes=b.size_tree(tree),nodes=len(tree),
              index=b.digest([[k,node[0].tolist(),node[1]] for k,node in tree.items()]))
    (dest/f'preparation-{cpu}.json').write_text(json.dumps(meta,indent=2))
    rows=[]
    for tag,i in tags:
        sigs={}
        for rep in range(reps):
            for pos,size in enumerate(order(i,rep)):
                obj,stats=b.solve(c,trees[size],h[tag],tag,rep+1,'tree',checker)
                assert sigs.setdefault(size,stats['proof'])==stats['proof']
                method=f'tree{size}'
                if rep==0:b.write(dest/f'{tag}_{method}.json.gz',obj)
                row=dict(history=tag,rep=rep+1,position=pos+1,arm=method,cpu=cpu,
                         cold_sum_s=stats['cached_s']+meta['common_s']+meta['indices'][size]['tree_s'],**stats)
                rows.append(row)
                print(tag,rep+1,method,stats['node_tests'],stats['row_tests'],round(stats['cached_s'],3),stats['size'],stats['unresolved'],flush=True)
                b.csv_save(dest/f'partial-{cpu}.csv',rows)
    return rows

def launch(dest):
    env=b.load(dest/'environment.json')
    assert env['program']==b.file_hash(b.HOME/'bench.py')
    groups=env['groups']
    cpus=env['cpus']
    reps=env['reps']
    dest=dest/'sensitivity'
    dest.mkdir(exist_ok=False)
    (dest/'design.json').write_text(json.dumps(dict(leaf_sizes=SIZES,reps=reps,program=b.file_hash(Path(__file__)),
      note='Post hoc tree-only sensitivity, same controls and proof routines as parent measurement.'),indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        sets=list(pool.map(job,[(cpu,t,dest,reps) for cpu,t in zip(cpus,groups)]))
    b.csv_save(dest/'trials.csv',[row for group in sets for row in group])
    for cpu in cpus:(dest/f'partial-{cpu}.csv').unlink()
if __name__=='__main__':launch(Path(sys.argv[1]))
