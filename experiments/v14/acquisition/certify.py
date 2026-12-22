"""Common numeric verifier, charged six-dimensional acquisition transcripts only."""
import argparse,gzip,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'checker'))
from batch import classify,np,v,propose,sha,hashmask

ARMS=['reinforce','random','entropy','gap_sd','reinforce80','no_feedback']

def digest(y):
    return sha(json.dumps(y,separators=(',',':')).encode())

def run(dest,check=False):
    if not __debug__:raise RuntimeError('Assertions required')
    proofs=dest/'proofs.json.gz'
    doc=json.loads(gzip.decompress(proofs.read_bytes())) if check else dict(matrices={},cases={})
    cache={}
    manifest=json.loads((root/'fixtures'/'manifest.json').read_text())
    for idx,m in enumerate(s for s in manifest['cases'] if s['case']['d']==6):
        key=m['case']['case_id']
        f=root/'fixtures'/(key+'.npz')
        assert sha(f.read_bytes())==m['fixture_sha256']
        X=np.load(f,allow_pickle=False)['features']
        h=sha(np.asarray(X,dtype='<f8').tobytes())
        a=json.loads((dest/'cases'/(key+'.json')).read_text())
        assert a['case']==m['case']
        if h not in cache:
            log=doc['matrices'][h]['log'] if check else None
            R,sol,stats=classify(X,log)
            if check:
                assert hashmask(R)==doc['matrices'][h]['mask']
            else:
                doc['matrices'][h]=dict(log=sol,stats=stats,mask=hashmask(R))
            cache[h]=R
        R=cache[h]
        if not check:
            doc['cases'][key]={}
        z=doc['cases'][key]
        i=idx%len(ARMS)
        for arm in ARMS[i:]+ARMS[:i]:
            trans=[] if arm=='no_feedback' else a['arms'][arm]['transcript']
            history=[dict(i=i0,j=j,answer=y) for i0,j,y in trans]
            if not check:
                obj=propose(X,R,history,'mixed',limit=12)
                assert len(obj['pivots'])==12
                z[arm]=dict(obj=obj,matrix=h,transcript=digest(trans))
            r=z[arm]
            assert r['matrix']==h and r['transcript']==digest(trans)
            obj=r['obj']
            out=v.replay(X,R,history,obj['proofs'])
            assert obj['live'].get('12',obj['live'].get(12))==hashmask(out)
            assert np.all(~out|R)
            if arm=='no_feedback':assert np.array_equal(R,out)
            if not check:
                r.update(mask=hashmask(out),ids=np.flatnonzero(out).tolist(),range_size=int(R.sum()),
                         additional=int(R.sum()-out.sum()),verifier_seconds=obj['ticks'][-1][0]/1e9)
            assert r['mask']==hashmask(out) and r['ids']==np.flatnonzero(out).tolist()
            assert r['range_size']==int(R.sum()) and r['additional']==int(R.sum()-out.sum())
        print(key, [z[arm]['additional'] for arm in ARMS],flush=True)
    assert len(cache)==9 and len(doc['cases'])==18
    if not check:
        proofs.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':')).encode(),mtime=0))
    return doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--check',action='store_true',help='Replay saved range and transfer proofs without an optimizer')
    args=p.parse_args()
    run(args.output,args.check)
