"""Post hoc regressions on ordinary filter misses. No performance inference."""
from protected_iq import protect_catalog
from collect import HOME, ADAPT, CAT, read, save, rows, sessions, np
from pathlib import Path
import hashlib


def exercise(out,write):
    X=np.asarray(read(CAT)['X'])
    queries=sessions()
    solved={(r['arm'],int(r['index'])):r
            for r in rows(ADAPT/'secondary_cases.csv') if r['output']=='protected' and r['condition']=='flip'}
    extra=out/'one_error_regressions.json.gz'
    version=hashlib.sha256((HOME/'protected_iq.py').read_bytes()).hexdigest()
    data=dict(source=version,records=[]) if write else read(extra)
    assert data['source']==version
    count=lost=0
    for r in rows(out/'cases.csv'):
        if r['method']!='v18' or int(r['full']):
            continue
        assert r['condition']=='flip'
        k=r['selector'],int(r['index'])
        h=queries[('flip',)+k]
        ref=solved[k]
        y=np.asarray(read(HOME.parents[1]/'transfer/cases'/('i%02d.json'%k[1]))['scores'])
        targets=set(np.flatnonzero(1.05*y>=max(y)-1e-12))
        mask,log=protect_catalog(X,h,None if write else data['records'][count],
                                 trusted=True)
        full=set(map(int,ref['ids'].split()))
        assert log['turns']==15 and len(log['branches'])==14
        assert int(ref['exact'])==1 and targets<=full<=set(np.flatnonzero(mask))
        if write:data['records'].append(log)
        count+=1
        lost+=int(r['misses'])
    assert len(data['records'])==count
    if write:save(extra,data)
    print('Ordinary misses guarded by a bounded union in this post hoc check',count,'sessions',lost,'target occurrences')
