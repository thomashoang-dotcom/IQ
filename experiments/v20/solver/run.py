"""Measure or replay numerical and equality controls. No timing claims."""
from pathlib import Path
from io import StringIO
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import sys
import solve as s

HERE=Path(__file__).resolve().parent
TRANSFER=s.ROOT/'v19/transfer'
sys.path.insert(0,str(TRANSFER))
import study
from kernel import base

def sources():
    files=['run.py','solve.py','kernel.py','tie20.py','example.json','PLAN.md']
    return {**s.m.fingerprints(),
            **{str(p.relative_to(s.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [*[HERE/x for x in files],TRANSFER/'study.py',TRANSFER/'solve.py',
                         s.ROOT/'v18/scale/run.py']}}

def bounds():
    rng=random.Random(1912)
    values=[0.,1.,.1,1e-15,math.ulp(0.),2.**-96,2.**-97]
    values.extend(math.ldexp(1+rng.random(),-k) for k in range(1,1075))
    assert len(values)==1081
    for i,x in enumerate(values):
        a,b=x.as_integer_ratio()
        for k,(lo,hi) in enumerate(s.power_bounds(x),1):
            target=(a**k)<<192
            assert 0<=lo<=hi<=(1<<96)
            assert lo*lo*b**k<=target<=hi*hi*b**k and hi-lo<=1
            assert (lo+1)**2*b**k>target
            assert hi==0 or (hi-1)**2*b**k<target
            yield dict(index=i,binary64=x.hex(),k=k,lo=lo,hi=hi,exact=int(lo==hi))

def examples():
    sample=json.loads((HERE/'example.json').read_bytes())
    for label,x in [('reference',0.25),('at_96',2.**-96),('beyond_96',2.**-97),
                    ('decimal_1e-15',1e-15),('subnormal',math.ulp(0.))]:
        data=dict(sample,X=sample['X'][:-1]+[[x]*4])
        yield label,data,list(range(5)),'exact'
    two=[list(z) for z in itertools.product((0,1),repeat=4) if sum(z)==2]
    edges=[[0,1],[1,2],[2,0],[3,4],[4,5],[5,3]]
    cycle=dict(sample,X=two,answers=edges)
    yield 'two_cycles',cycle,list(range(6)),'exact'
    # At least one two-one vector scores positively for every simplex weight.
    # The origin cannot qualify. Uniform weights witness all six other IDs.
    yield 'cycles_and_origin',dict(cycle,X=two+[[0]*4]),list(range(6)),'exact'
    yield 'nonbinary_cycles',dict(cycle,X=[[a*.25 for a in row] for row in two]),list(range(6)),'exact'
    yield 'all_zero',dict(cycle,X=[[0]*4 for _ in two]),list(range(6)),'exact'
    # Two different zero rows outrank an all-ones row. Omitting one cannot help.
    conflict=dict(sample,X=[[0]*4,[1]*4,[0]*4],answers=[[0,1],[2,1]])
    yield 'conflict',conflict,[0,1,2],'conflict_fallback'

def generated(out,create):
    results=[]
    for label,data,ids,goal in examples():
        for arm in s.PLANS:
            path=out/f'{label}-{arm}.gz'
            if create:
                first,proof=s.checked(data,arm)
                assert first['status']==goal
                s.m.v.s.write(path,proof)
            record=s.m.v.check.load(path)
            assert record['arm']==arm
            reply=s.replay(data,record)
            assert reply['retained']==ids and reply['status']==goal
            if goal=='exact':
                assert reply['witnessed']==ids and not reply['unresolved']
            else:
                assert reply['unresolved']==ids and not reply['witnessed']
            results.append(dict(case=label,arm=arm,method=record.get('method','continuous'),
                                range_turns=1,pairs=len(data['answers']),volunteered=0,rows=len(data['X']),
                                status=reply['status'],kept=len(ids),witnessed=len(reply['witnessed']),
                                unresolved=len(reply['unresolved']),all_lp=record['all_lp'],
                                vertices_tested=record.get('candidates',0)))
            if label=='two_cycles':
                assert record['all_lp']==0
                prior=out/f'v19-{label}-{arm}.gz'
                if create:
                    old=base.solver(data,arm)
                    s.m.v.s.write(prior,old)
                old=s.m.v.check.load(prior)
                assert old['arm']==arm
                before=base.replay(data,old)
                assert before['status']=='outer' and before['unresolved']==ids
                assert old['all_lp']>0
                results.append(dict(results[-1],method='archived_engine',status='outer',witnessed=0,
                                    unresolved=6,all_lp=old['all_lp']))
    return results

def archived():
    for city in ['dallas','denver']:
        for key,(data,_) in study.make(city).items():
            expected=None
            for fname,arm,rep,pos in study.names(city,key):
                ledger=s.m.v.check.load(TRANSFER/'measured'/fname)
                assert (ledger['arm'],ledger['rep'],ledger['position'])==(arm,rep,pos)
                ans=s.replay(data,ledger)
                assert ans['status']=='exact' and ans['retained']==ledger['outer']
                if expected is None:
                    expected=ans
                assert ans==expected
                yield dict(city=city,history=key[:10],arm=arm,rep=rep,position=pos,kept=len(ans['retained']),
                           status=ans['status'],ids_sha256=s.digest(ans['retained']))

def table(out,name,rows,create):
    buffer=StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    p=out/(name+'.csv')
    if create:
        p.write_bytes(buffer.getvalue().encode())
    assert p.read_bytes()==buffer.getvalue().encode()

def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    if opt.run and not opt.out:
        p.error('Provide a fresh output path')
    out=opt.out or HERE/'measured'
    if opt.run:
        out.mkdir(parents=True,exist_ok=False)
        (out/'identity.json').write_text(json.dumps(dict(sources=sources(),host=s.m.environment()),indent=2)+'\n')
    assert json.loads((out/'identity.json').read_bytes())['sources']==sources()
    arithmetic=list(bounds())
    assert len(arithmetic)==3243
    table(out,'bounds',arithmetic,opt.run)
    print('Verified 3,243 rational-power enclosures over 1,081 binary64 probes.',flush=True)
    controls=generated(out,opt.run)
    table(out,'cases',controls,opt.run)
    print('Verified 20 new controls and two prior cycle ledgers.',flush=True)
    cross=list(archived())
    assert len(cross)==20
    table(out,'archived',cross,opt.run)
    print('Replayed 20 historical four-feature rental ledgers against revised enclosures.')

if __name__=='__main__':
    main()
