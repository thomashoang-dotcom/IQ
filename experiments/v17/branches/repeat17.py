"""Complete two additional rotations matching the first measurements."""
from search17 import *
def repeat(out,workers):
    x,_,jobs=inputs()
    cfg=read(out/'identity.json')
    assert cfg['workers']==workers and cfg['cpus']==sorted(os.sched_getaffinity(0))
    for k,d in cfg['digests'].items():assert sha(ROOT/k)==d
    for rep in (1,2):
        sub=out/('rep%d'%rep)
        (sub/'proofs').mkdir(exist_ok=True,parents=True)
        path=sub/'program.sha256'
        ident=sha(HERE/'repeat17.py')
        if path.exists():assert path.read_text()==ident
        else:path.write_text(ident)
        todo=[]
        for j,(ident,h) in enumerate(jobs.items()):
            k=(j+rep)%4
            order=ARMS[k:]+ARMS[:k]
            todo.append((ident,h,sub,j,order))
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(x,)) as pool:
            list(pool.map(run_one,todo))
if __name__=='__main__':repeat(Path(sys.argv[1]),int(sys.argv[2]))
