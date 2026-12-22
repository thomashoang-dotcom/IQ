"""Two fresh, single-worker replications of the observed downstream workload."""
from downstream import main
from batch import os,Path,argparse

def repeat(dest):
    for j in (2,3):
        rep=dest/('replicate%d'%j)
        rep.mkdir(exist_ok=True)
        for p in dest.glob('range_*.gz'):
            (rep/p.name).write_bytes(p.read_bytes())
        main(rep)
        # Proofs refer to the unchanged catalog masks in the parent directory.
        for p in dest.glob('range_*.gz'):
            assert (rep/p.name).read_bytes()==p.read_bytes()
            (rep/p.name).unlink()

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--cpu',type=int)
    args=p.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))})
    repeat(args.dest)
