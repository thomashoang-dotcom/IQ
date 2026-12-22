"""Optional. Rebuild the compact fixed-transcript fixtures from the original run."""
import zipfile,sys,hashlib,json,gzip,base64
from pathlib import Path
import numpy as np
sha=lambda b:hashlib.sha256(b).hexdigest()
ARCHIVE='9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3'
SOURCE='5b75edd31bb51c2b97cc7da4a1fb31599f4e33471025917b8a218a346499524f'
RUN='29bc60ec1e2c8d5cc982544b76749605cec298742bb7e3e76172e5218acb0a7c'
SYNTHETIC='synthetic_controlled_n500_structured_nonlinear_s73137_neutral'
TARGETS=['point','empirical','outer','cuts_removed','range_only_envelope','return_all']

def extract(archive, output):
    assert sha(Path(archive).read_bytes())==ARCHIVE
    z=zipfile.ZipFile(archive)
    sums=json.loads(z.read('SHA256SUMS.json'))
    def read(name):
        v=z.read(name)
        assert sha(v)==sums[name]
        return v
    plan=json.loads(read('manifest.json'))
    assert plan['identity']==RUN and plan['source_sha256']==SOURCE==sha(read('source.zip'))
    assert plan['interval']==[.5,1.5] and plan['epsilon']==.05 and plan['absolute_tolerance']==1e-12
    matrices={}; observations=[]; evaluator={}; archived={}
    for c in plan['cases']:
        k=c['case_id']
        if not (k==SYNTHETIC or (c['protocol']=='serial' and c['city'] in ('London','Dallas','Denver') and c['input_mode']=='structured' and c['opening']=='neutral' and c['trusted'])): continue
        def raw(name):
            head,body=gzip.decompress(read('raw/'+k+'/'+name+'.json.gz')).split(b'\n',1)
            assert json.loads(head)==dict(run=RUN,case=k,name=name+'.json.gz',sha256=sha(body))
            return json.loads(body)
        inp=raw('inputs'); doc=raw('IQ-Full'); arm=doc['arm']; snap=arm['snapshots']['15']
        X=np.asarray(inp['features'],dtype='<f8')
        assert c==inp['case'] and inp['key']==doc['input_key']
        assert inp['range_answer']=='All my attribute powers lie between 0.5 and 1.5.' and not inp['opening']['evidence']
        assert X.shape==(c['n'],6) and c['trusted'] and inp['metadata']['observable_matrix_sha256']==inp['metadata']['reference_matrix_sha256']
        h=sha(X.tobytes())
        matrices[h]=X
        history=arm['transcript']
        assert [r['round'] for r in history]==list(range(1,15))
        assert len({tuple(sorted([e['i'],e['j']])) for e in history})==14
        observations.append(dict(case_id=k,city=c['city'],seed=c['seed'],n=c['n'],truth=c['truth'],profile=c['profile_id'],matrix=h,history=history))
        e=inp['evaluator_only']
        U=np.asarray(e['scores'])
        assert np.max(abs(X**np.asarray(e['powers'])@np.asarray(e['weights'])-U))<1e-12
        evaluator[k]=U
        for a in history:
            diff=U[a['i']]-U[a['j']]
            assert a['answer']==(0 if abs(diff)<=1e-12 else np.sign(diff))
        archived[k]={}
        for name in TARGETS:
            row=next(r for r in snap['rows'] if r['output']==name)
            packed=snap['packed'][name]
            bits=np.unpackbits(np.frombuffer(base64.b64decode(packed),dtype='u1'),bitorder='little')[:len(X)]
            assert row['returned']==int(bits.sum())
            assert row['range_questions']==1 and row['comparisons']==14 and row['charged_turns']==15 and row['volunteered']==0
            archived[k][name]=dict(mask=packed,archived_stage_s=row['output_seconds'],seconds_including_fitting=row['online_seconds'])
    assert len(observations)==55 and len(matrices)==28 and len(evaluator)==55
    output.mkdir(exist_ok=False)
    np.savez_compressed(output/'matrices.npz',**matrices)
    np.savez_compressed(output/'evaluator_only.npz',**evaluator)
    (output/'histories.json').write_text(json.dumps(observations,separators=(',',':')))
    (output/'archived.json.gz').write_bytes(gzip.compress(json.dumps(archived,separators=(',',':')).encode(),mtime=0))
    hashes={p.name:sha(p.read_bytes()) for p in sorted(output.iterdir())}
    (output/'hashes.json').write_text(json.dumps(hashes,indent=2))
    print(len(observations),'fixed transcripts.',len(matrices),'distinct normalized matrices.')
if __name__=='__main__':extract(sys.argv[1],Path(sys.argv[2]))
