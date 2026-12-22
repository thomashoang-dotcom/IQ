"""Regenerate histories.json and evaluation.json using the two original archives."""
import base64, sys, zipfile, gzip, hashlib, json
from pathlib import Path

def checked(path, digest):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    return zipfile.ZipFile(path)
def write(name, data):
    Path(name).write_text(json.dumps(data,separators=(',',':'),sort_keys=True))
original = checked(sys.argv[1],"d89cb0f5fdbe98b01c6573939d17634b4171b43c694c7401c59e617257f87c08")
serial = checked(sys.argv[2],"9adecdb8aea8830af911a47b106823e26bfac0d4f62b64e2a6e5922b96f095d3")
cat=json.loads(original.read('catalogs/n17167.json'))
assert cat['X']==json.loads(Path('proof/catalog.json').read_bytes())['X']
visible={}
evaluation={}
iod={}
for prefix in sorted(n[:-len('inputs.json.gz')] for n in serial.namelist() if n.endswith('inputs.json.gz') and n.startswith(('raw/nyc24-','raw/stress_nyc_s84031_'))):
    def get(name):
        return json.loads(gzip.decompress(serial.read(prefix+name+'.json.gz')).split(b'\n',1)[1])
    inp,iq=get('inputs'),get('IQ-Full')
    assert inp['key']==iq['input_key'] and inp['features']==cat['X'] and inp['ids']==cat['ids']
    assert inp['case']['trusted'] and inp['case']['opening']=='neutral'
    cid=inp['case']['case_id']
    h=[[t['i'],t['j'],t['answer']] for t in iq['arm']['transcript']]
    mask=base64.b64decode(iq['arm']['snapshots']['15']['packed']['outer'])
    numerical=[x for x in range(len(cat['X'])) if (mask[x//8]>>(x%8))&1]
    ev=inp['evaluator_only']
    key='s84031' if 'stress' in cid else cid.split('-p')[1]
    if 'stress' not in cid:
        [f]=[n for n in original.namelist() if n.startswith('cases/'+cid+'/IQ/attempt-') and n.endswith('/result.json')]
        rec=json.loads(original.read(f))
        assert rec['answer_ledger'][0]['answer']==[.5,1.5] and rec['charged_turns']==15
        assert h==[[t['i'],t['j'],{'A':1,'B':-1}[t['answer']]] for t in rec['answer_ledger'][1:]]
        [g]=[n for n in original.namelist() if n.startswith('cases/'+cid+'/IOD/attempt-') and n.endswith('/result.json')]
        comp=json.loads(original.read(g))
        assert comp['charged_turns']==15 and comp['completed']
        iod[cid]=comp['outputs']['certified_outer']
        assert numerical==rec['outputs']['certified_outer']
        assert ev['scores']==json.loads(original.read('cases/'+cid+'/oracle.json'))['scores']
    assert len(h)==14 and all(t[2] in (-1,1) for t in h)
    assert visible.setdefault(key,h)==h
    best=max(ev['scores'])
    evaluation[cid]=dict(history=key,family=inp['case']['truth'],powers=ev['powers'],weights=ev['weights'],numerical=numerical,targets=[t for t,u in enumerate(ev['scores']) if 1.05*u+1e-12>=best])
assert len(visible)==7 and len(evaluation)==11
write("histories.json",visible)
write("evaluation.json",evaluation)
write("iod.json",iod)
print('All histories, matrices, and masks checked.',len(set(str(v) for v in visible.values())),'distinct transcripts')
