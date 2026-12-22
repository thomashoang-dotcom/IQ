"""Time the two public filters on pre-recorded interviews."""
import os, platform, time, sys, json, csv, hashlib, gzip
from pathlib import Path
from collections import defaultdict
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from public_iq import ROOT, old, np, filter_catalog, v, ck
import scipy

HOME = Path(__file__).resolve().parent
ADAPT = ROOT/'v17/adaptive/measured'
CAT = ROOT/'transfer/fixture.json'
HARNESS = [Path(__file__), HOME/'public_iq.py',HOME/'PLAN.md', Path(v.__file__),Path(old.__file__),
           Path(ck.__file__), CAT, ADAPT/'questions.csv',ADAPT/'secondary_cases.csv']
ARMS = ('v17','v18')


def digests():
    return {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in HARNESS}


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def save(path,obj):
    data=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(data,compresslevel=6,mtime=0) if path.suffix=='.gz' else data)
    tmp.replace(path)


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def sessions():
    histories=defaultdict(list)
    for row in rows(ADAPT/'questions.csv'):
        h=histories[row['condition'],row['arm'],int(row['index'])]
        assert int(row['question']) == len(h)+1
        a,b=int(row['a']),int(row['b'])
        y=row['recorded']
        assert y in ('-1','1','')
        h.append([b,a,'weak'] if y=='-1' else [a,b,'weak' if y else 'abstain'])
    assert len(histories)==324 and all(len(h)==14 for h in histories.values())
    return histories


def apply(name,X,h,record=None):
    if name=='v17':
        return old.filter_catalog(X,h,record)
    assert name=='v18'
    return filter_catalog(X,h,record,trusted=True)


def measure(out):
    out.mkdir(parents=True,exist_ok=True)
    env=dict(files=digests(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                  if s.startswith('model name')), platform.processor()),
        threads=1,workers=1,affinity=sorted(os.sched_getaffinity(0)),trials=2)
    if (out/'identity.json').exists():
        if read(out/'identity.json')!=env:
            raise ValueError('Runtime changed. Choose an unused destination.')
    else:
        if any(out.iterdir()):raise ValueError('Use an empty directory')
        save(out/'identity.json',env)
    records=out/'proofs'
    records.mkdir(exist_ok=True)
    X=np.asarray(read(CAT)['X'])
    # Solver warm-up on a separate five-home example. No retained catalog cache.
    tiny=np.array([[1.,0.],[0.,1.],[.25,0.],[0.,9/64],[1.,1.]])
    for m in ARMS:
        apply(m,tiny,[[0,1,'weak'],[3,2,'weak']])
    for j,(session,h) in enumerate(sorted(sessions().items())):
        key='-'.join(map(str,session))
        dest=records/(key+'.json.gz')
        if dest.exists():
            assert read(dest)['events']==h
            continue
        logs={}; times=[]
        for rep in range(2):
            for rank,m in enumerate(ARMS if (j+rep)%2==0 else ARMS[::-1]):
                stamp=time.perf_counter_ns()
                mask,proof=apply(m,X,h)
                elapsed=time.perf_counter_ns()-stamp
                ids=np.flatnonzero(mask).tolist()
                obj=dict(ids=ids,proof=proof)
                assert rep==0 or logs[m]==obj
                logs[m]=obj
                times.append(dict(rep=rep,position=rank,arm=m,ns=elapsed))
        save(dest,dict(events=h,measurements=times,plans=logs))
        if not j%40:print('Processed',j+1,'of 324',flush=True)
