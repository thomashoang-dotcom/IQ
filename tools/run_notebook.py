"""Run the self-contained IQ v20 notebook headlessly and check its export."""
import argparse
import json
import os
from pathlib import Path
import zipfile


def run(path,work,mode,label):
    os.environ.update(IQ_WORK=str(work.resolve()),IQ_MODE=mode,IQ_LABEL=label)
    notebook=json.loads(path.read_bytes())
    ids=[c['id'] for c in notebook['cells']]
    if len(ids)!=len(set(ids)):
        raise ValueError('Repeated cell ID')
    ns={'__name__':'__main__'}
    for c in notebook['cells']:
        if c['cell_type']=='code':
            exec(compile(''.join(c['source']),c['id'],'exec'),ns)
    src,job=ns['SRC'],ns['JOB']
    with zipfile.ZipFile(ns['EXPORT']) as z:
        saved=set(z.namelist())
        required={'current/complete.json','current/identity.json','current/comparison-reference.svg','current/delivery-reference.svg','SHA256SUMS'}
        reference={'reference/'+p.relative_to(src).as_posix() for p in src.rglob('*') if p.suffix in ('.csv','.png','.svg')}
        required.update(reference)
        if mode=='report':
            if job.exists():raise RuntimeError('Unexpected computation in report mode')
        else:
            required.update(('current/job/complete.json','current/job/runtime.json'))
            required.update('current/job/'+p.relative_to(job).as_posix() for p in job.rglob('*') if p.suffix in ('.log','.csv','.png','.svg'))
        if mode=='new':required.add('current/delivery-rerun.svg')
        if mode=='v19':
            required.add('current/comparison-rerun.svg')
        missing=required-saved
        if missing:raise RuntimeError('Export missing files '+str(sorted(missing)[:10]))
        print('Export audit passed',len(reference),'supplied CSV or image files,',len(saved),'total ZIP entries.')
    return ns['EXPORT']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--mode',choices=['smoke','verify','report','new','v19','v18','prior','v16','fresh','legacy'],default='smoke')
    parser.add_argument('--label',default='first')
    run(**vars(parser.parse_args()))
