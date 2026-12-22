"""Reconstruct all adaptive pairs and random indices on a common stream of draws."""
from inference import *
import csv,io
import interviews as iv

def checkpoint(job):
    i,out=job
    f=out/'parity'/f'i{i:02}.json.gz'
    if f.exists():
        assert read(f)['i']==i
        return
    changed=read(path(out,i))
    records=[]
    for arm,sc in itertools.product(ARMS,('clean',*VARIANTS)):
        reference_record=reference(i)[arm] if sc=='clean' else next(r for r in changed if r['arm']==arm and r['scenario']==sc)
        choices=[]
        def record(*args,**kwargs):
            pairs,info=filtered(*args,**kwargs)
            assert len(pairs)==32 and len(pairs)==len(set(pairs)) and not set(pairs).intersection(args[2])
            choices.append(pairs.copy())
            return pairs,info
        with patch.object(iv,'filtered',record):
            generated=trial(i,arm,sc)
        assert len(choices)==14 and generated['transcript']==reference_record['transcript']
        assert generated['point']['ids']==reference_record['point']['ids']
        assert generated['empirical']['ids']==reference_record['empirical']['ids']
        assert np.allclose(generated['point_scores'],reference_record['point_scores'],atol=1e-10,rtol=0)
        seq=[choices[j].index((a,b)) for j,(a,b,y) in enumerate(generated['transcript'])]
        if arm=='random':
            rng=np.random.default_rng(generated['learner']+47001)
            assert rng.integers(32,size=14).tolist()==seq
        records.append(dict(arm=arm,condition=sc,indices=seq,pool_digests=[key(pairs) for pairs in choices],transcript=generated['transcript'],
                            point_ids=generated['point']['ids'],empirical_ids=generated['empirical']['ids']))
    save(f,pack(dict(i=i,records=records)))
import itertools
def regenerate(out,workers):
    f=out/'parity.json'
    record=dict(generator=sha(Path(__file__).read_bytes()),inputs=files(out),workers=workers)
    content=json.dumps(record,sort_keys=True,indent=1).encode()
    if f.exists():assert content==f.read_bytes()
    else:save(f,content)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        begin=time.perf_counter()
        for j,_ in enumerate(pool.map(checkpoint,[(i,out) for i in range(36)]),1):
            if j==1 or j%6==0:print('parity',j,round(time.perf_counter()-begin,2),flush=True)

def verify(out):
    d=json.loads((out/'parity.json').read_bytes())
    assert d['generator']==sha(Path(__file__).read_bytes()) and d['inputs']==files(out)
    lookup={(i,a,c):r for i,a,c,r in stream(out)}
    checked=0
    for i in range(36):
        doc=read(out/'parity'/f'i{i:02}.json.gz')
        assert doc['i']==i
        runs={(r['arm'],r['condition']):r for r in doc['records']}
        assert len(runs)==9
        for (arm,sc),r in runs.items():
            orig=lookup[i,arm,sc]
            assert r['point_ids']==orig['point']['ids'] and r['empirical_ids']==orig['empirical']['ids']
            assert r['transcript']==orig['transcript']
            ref=runs[arm,'clean']
            assert len(r['pool_digests'])==len(r['indices'])==14
            assert ref['pool_digests'][:3]==r['pool_digests'][:3]
            assert ref['indices'][:3]==r['indices'][:3]
            if arm=='random':
                seed=old.case(i)[5]['learner']
                assert r['indices']==np.random.default_rng(seed+47001).integers(32,size=14).tolist()
            for t in range(14):
                if ref['indices'][t]==r['indices'][t] and ref['pool_digests'][t]==r['pool_digests'][t]:
                    assert ref['transcript'][t][:2]==r['transcript'][t][:2]
            checked+=1
    assert checked==324
    print('Checked 324 trajectory replay records, including matched random indices.',flush=True)
if __name__=='__main__':
    regenerate(Path(sys.argv[1]),int(sys.argv[2]))
    verify(Path(sys.argv[1]))
