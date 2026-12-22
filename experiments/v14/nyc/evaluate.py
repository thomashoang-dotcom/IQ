"""Evaluate masks only after search. Unweighted means on the same pairs."""
from search import csv_save, loadfile, BASE
import argparse, pathlib, json, gzip, csv
from statistics import mean,median
import numpy as np
def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=pathlib.Path,default=BASE/'results')
    ap.add_argument('--output',type=pathlib.Path,default=BASE/'metrics')
    ap.add_argument('--finish',type=pathlib.Path,default=None)
    args=ap.parse_args()
    path=(args.finish or (BASE/'finish' if args.results==BASE/'results' else args.results/'finish'))/'proofs.json.gz'
    final=read(path)['sets'] if path.exists() else None
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    r=args.results
    X=np.array(loadfile('proof/catalog.json','da4abe889d28fd21571d347fb24f01a6242b0a384deccb2554fa1815ee2c8f90')['X'])
    ev=loadfile('evaluation.json','af50237bb0161a84ab95d19f16db1baccef1d3dff29ce0997834f628cc2640c8')
    iod=loadfile('iod.json','6a12cc552fc6c373e4c5df53edeba013fde6c0739ff2b1d35ce6b315bf6920d1')
    times=list(csv.DictReader((r/'times.csv').open()))
    prior=read(r/'range.json.gz')['pre']
    assert len(set(prior))==5426
    cases=[]
    for cid,cc in ev.items():
        if cid not in iod:continue
        tag=cc['history']
        family=tag.split('-')[1]
        u=X**cc['powers']@np.array(cc['weights'])
        diff=u.max()-1.05*u
        T=set(np.where(diff<=1e-12)[0])
        assert set(cc['targets'])==T
        rec=read(r/(tag+'_box.json.gz'))
        assert set(rec['witnessed'])<=set(rec['kept'])<=set(prior)
        masks=dict(IOD=iod[cid],numerical=cc['numerical'],all=list(range(len(X))),range=prior,verified=rec['kept'])
        for stage in ('single32','single64','single'):
            [row]=[t for t in times if (t['history'],t['method'],t['rep'],t['stage'])==(tag,'box','1',stage)]
            mask=np.zeros(len(X),bool)
            mask[prior]=True
            for obj in rec['objects'][:int(row['proofs'])+int(row['profiles'])]:
                if obj[0]=='exclude': mask&=~(X<=X[obj[2],np.arange(4)]).all(axis=1)
            masks[stage]=np.flatnonzero(mask).tolist()
            assert len(masks[stage])==int(row['kept'])
        if final:
            z=final[tag]
            assert set(rec['witnessed'])<=set(z['witnessed'])==set(z['kept'])<=set(rec['kept'])
            masks['exact']=z['kept']
        ok=all(T<=set(S) for S in masks.values())
        assert ok, 'No alpha can be reported for this comparison'
        for m,S in masks.items():
            assert len(set(S))==len(S)
            num=len(T & set(S))
            cases.append(dict(case=cid,family=family,method=m,targets=len(T),kept=len(S),precision=num/len(S),recall=num/len(T),
                 misses=len(T)-num,joint=int(ok),alpha=max(0.,float(max(diff[S]))) if ok else '',
                 witnessed=len(set(rec['witnessed'])) if m=='verified' else len(S) if m=='exact' else ''))
    csv_save(out/'cases.csv',cases)
    means=[]
    for f in ['linear','nonlinear']:
        ref={c['case']:c['alpha'] for c in cases if c['family']==f and c['method']=='IOD'}
        for m in masks:
            s=[z for z in cases if z['family']==f and z['method']==m]
            assert len(s)==len(ref)==3
            d=np.array([z['alpha']-ref[z['case']] for z in s if z['joint']])
            means.append(dict(family=f,method=m,eligible=len(s),joint=len(d),kept=mean(z['kept'] for z in s),
             precision=mean(z['precision'] for z in s),recall=mean(z['recall'] for z in s),misses=sum(z['misses'] for z in s),
             alpha=mean(z['alpha'] for z in s if z['joint']),lower=(d<-1e-12).sum(),tie=(abs(d)<=1e-12).sum(),higher=(d>1e-12).sum()))
    csv_save(out/'paired.csv',means)
    med=[]
    for tag,m,stage in dict.fromkeys((z['history'],z['method'],z['stage']) for z in times):
        runs=[z for z in times if (z['history'],z['method'],z['stage'])==(tag,m,stage)]
        med.append(dict(history=tag,method=m,stage=stage,**{c:median(float(z[c]) for z in runs) for c in list(times[0])[4:]}))
    csv_save(out/'timing.csv',med)
    print('NYC paired arithmetic checked. Evaluated slack reported on jointly covered cases only.')
if __name__=='__main__':main()
