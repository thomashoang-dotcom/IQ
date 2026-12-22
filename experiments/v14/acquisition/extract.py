"""Optional, regenerate minimized serial cases from the parent archive."""
import base64,gzip,hashlib,json,sys,zipfile
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
sha=lambda b:hashlib.sha256(b).hexdigest()
archive_sha=sha(src.read_bytes())
assert archive_sha=='9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3'
z=zipfile.ZipFile(src)
meta=json.loads(z.read('manifest.json'))
cases=[s for s in meta['cases'] if s['protocol']=='serial' and s['input_mode']=='structured' and
       ((s['city'] in ('London','Dallas','Denver') and s['n']==500) or s['d']==500)]
assert len(cases)==24
dest=root/'fixtures'
dest.mkdir(exist_ok=True)
manifest=dict(archive_sha256=archive_sha,**{k:meta[k] for k in ('identity','source_sha256','policy_sha256')},cases=[])
for s in cases:
    key=s['case_id']
    def get(label):
        raw=z.read(f"raw/{key}/{label}.json.gz")
        return sha(raw),json.loads(gzip.decompress(raw).split(b'\n',1)[1])
    input_hash,a=get('inputs')
    arm_hash,b=get('IQ-Full')
    assert a['key']==b['input_key'] and s['opening']=='neutral' and s['trusted'] and not a['opening']['evidence']
    assert a['reference_features'] is None
    arm=b['arm']
    ss=arm['snapshots']['15']
    transcript=[[r['i'],r['j'],r['answer']] for r in arm['transcript']]
    def unpack(k):
        x=np.frombuffer(base64.b64decode(ss['packed'][k]),dtype='uint8')
        return np.unpackbits(x,bitorder='little')[:s['n']].astype(bool)
    path=dest/(key+'.npz')
    obs=dict(features=a['features'],tie_order=np.argsort(np.argsort(np.asarray(a['ids'],dtype=str))),
             transcript=transcript,archived_scores=ss['snapshot']['scores'],
             archived_empirical=unpack('empirical'),archived_point=unpack('point'),**a['evaluator_only'])
    np.savez_compressed(path,**obs)
    manifest['cases'].append(dict(case=s,opening=a['opening'],range_answer=a['range_answer'],names=a['names'],
        learner=a['seeds']['learner'],input_key=a['key'],inputs_sha256=input_hash,arm_sha256=arm_hash,
        fixture_sha256=sha(path.read_bytes())))
manifest['engine_sha256']={str(p.relative_to(root)):sha(p.read_bytes()) for p in sorted((root/'engine').rglob('*'))
                           if p.is_file() and '__pycache__' not in str(p)}
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
