"""Generate bounded filter records without giving the solver hidden measurements."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import itertools, hashlib, platform, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from iq20 import (filter_catalog, protect_catalog, np, ordinary, protected, ROOT,
                  canonical, _restore)
from collect19 import (sessions, rows, save, read, CAT, ADAPT, HARNESS, scipy)
from permutations19 import fixture
from iq19 import filter_catalog as previous

HERE = Path(__file__).resolve().parent
PAST = ROOT/'v19/interface/measured/cases.csv'
MODES = {'ordinary':filter_catalog, 'protected':protect_catalog}
ALL = list(itertools.permutations(range(5)))
SOURCES = [*HARNESS, Path(protected.__file__), ROOT/'v19/interface/iq19.py',
           ROOT/'v19/interface/collect19.py', ROOT/'v19/interface/permutations19.py',
           HERE/'PLAN.md', HERE/'iq20.py', HERE/'collect20.py', PAST]


def identity():
    return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in SOURCES}


def reorder(X, h, r, c):
    r = np.asarray(r)
    pos = r.argsort().tolist()
    return X[r][:, c].copy(), [[pos[i], pos[j], kind] for i, j, kind in h]


def layouts():
    X, h = fixture()
    for i in range(len(ALL)):
        r = list(ALL[i]) + list(range(5, len(X)))
        data, ev = reorder(X, h, r, ALL[0])
        yield 'rows', i, data, ev, r
    for i in range(1, len(ALL)):
        data, ev = reorder(X, h, np.arange(10), ALL[i])
        yield 'columns', i, data, ev, list(range(len(X)))
    for j, extra in enumerate(([.01,.02,.03,.04,.05], [.05,.04,.03,.02,.01])):
        Y = np.vstack([X, extra])
        rng = np.random.default_rng(20019 + j)
        for k in (0, 1):
            r, c = (([10]+list(range(10)), ALL[0]) if k == 0 else
                    (rng.permutation(11).tolist(), rng.permutation(5).tolist()))
            data, ev = reorder(Y, h, r, c)
            yield 'added', 2*j+k, data, ev, r


def execute(task):
    X, h, kind, prior_check = task
    checks = {}
    methods = list(MODES) if kind == 'layout' else ['ordinary']
    if prior_check:
        methods.append('v19')
    for method in methods:
        solve = previous if method=='v19' else MODES[method]
        start = time.perf_counter_ns()
        mask, record = solve(X, h, trusted=True)
        ns = time.perf_counter_ns()-start
        assert np.flatnonzero(mask).tolist() == record['retained']
        checks[method] = [record, ns]
    return checks


def measure(out):
    out.mkdir(exist_ok=True, parents=True)
    cpus = sorted(os.sched_getaffinity(0))
    config = dict(sources=identity(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, affinity=cpus, workers=min(3,len(cpus)), threads=1,
                  cpu=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                            if s.startswith('model name')),platform.processor()))
    file = out/'identity.json'
    if file.exists():
        if read(file) != config:
            raise ValueError('Resume requires the same code and runtime')
    else:
        if any(out.iterdir()):
            raise ValueError('Use a new directory')
        save(file, config)
    X = np.asarray(read(CAT)['X'])
    complete = sorted(sessions().items())
    with ProcessPoolExecutor(max_workers=config['workers']) as workers:
        def collect(name, jobs):
            path=out/(name+'.json.gz')
            if not path.exists():
                logs=[]
                for rec in workers.map(execute, jobs):
                    logs.append(rec)
                    if len(logs)%60==0:print(name,len(logs),'of',len(jobs),flush=True)
                save(path,logs)
            return read(path)
        logs=collect('nyc', [(X,h,'nyc',False) for key,h in complete])
        guards=[]
        for (key,h),rec in zip(complete,logs):
            truth=read(ROOT/'transfer/cases'/('i%02d.json'%key[2]))
            scores=np.array(truth['scores'])
            ids=set(np.flatnonzero(1.05*scores>=scores.max()-1e-12))
            if not ids <= set(rec['ordinary'][0]['retained']):
                guards.append((X,h,'layout',False))
        print('Recheck with protection',len(guards), 'ordinary misses',flush=True)
        collect('guards',guards)
        collect('layouts',[(x,h,'layout',group!='columns') for group,i,x,h,r in layouts()])


if __name__=='__main__':
    measure(Path(sys.argv[1]))
