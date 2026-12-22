"""Independent integer checks and optional regeneration of the full adaptive interviews."""
from alternate_search import H,C,E,X,cases,ids,np,verify,generate
from unittest.mock import patch
from pathlib import Path
import sys,json
sys.path.insert(0,str(C.parent))
import collect18 as study

def check(out,refresh):
    data=json.loads((out/'alternates.json').read_bytes())
    raw=out/'replays.json'
    saved=[] if refresh else json.loads(raw.read_bytes())
    assert len(data)==len(set((r['index'],r['arm']) for r in data))
    if not refresh:assert len(saved)==len(data)
    for i,r in enumerate(data):
        k=r['index'],r['arm']
        O=cases[k,'observed']; P=cases[k,'protected']
        t,best=verify(H[k],r['powers'],r['mass'])
        assert r['original_truth']==O['truth']
        assert r['history']==O['history']==P['history']
        assert O['exact']==P['exact']=='1' and O['fallback']=='0'
        assert O['turns']==P['turns']=='15'
        assert t<=ids(P) and sorted(t-ids(O))==r['missed'] and r['missed']
        assert sorted(t)==r['true_targets'] and best==r['favorite']
        assert r['lost_favorite']==(best not in ids(O))
        assert r['first']==int(O['opportunity'])
        expected=[[int(q['a']),int(q['b']),int(q['recorded'])] for q in H[k]]
        assert study.key(expected)==r['history']
        x,w,p,scores,probe,m,truth,seed=study.old.case(k[0])
        assert np.array_equal(x,X) and int(O['seed'])==seed
        w=np.array(r['mass'],float)/sum(r['mass'])
        p=np.array(r['powers'],float)
        y=study.iq.score_values(X,w,p)
        assert list(np.flatnonzero(1.05*y>=max(y)-1e-12))==r['true_targets']
        if refresh:
            # Only the oracle and evaluator receive the alternate utility.
            with patch.object(study.old,'case',return_value=(x,w,p,y,probe,m,'alternate',seed)):
                actual=study.trial(*k,'flip')
            saved.append({f:actual[f] for f in ['i','arm','seed','charged_turns','first','transcript']})
        a=saved[i]
        assert (a['i'],a['arm'])==k and a['seed']==seed and a['charged_turns']==15
        assert a['transcript']==expected and a['first']==r['first']
    if refresh:raw.write_text(json.dumps(saved,indent=1)+'\n')
    print('Checked alternate profiles and signed interview records',len(saved),'regenerated',refresh,flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='run':generate(out/'alternates.json')
    check(out,sys.argv[2] in ['run','replay'])
