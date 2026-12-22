"""One command per Colab stage. Serial adaptive trajectories, atomic case storage."""
from pathlib import Path
import argparse, dataclasses, datetime as dt, hashlib, importlib.metadata, json, os, platform
import shutil, sys, tempfile, time, traceback, uuid, zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info
import catalogs, measure, outcomes, journal, ample_engine, iq_engine
from journal import atomic, commit, encode, export, read, restore, sha, unpack, write
from measure import METHODS, BUDGETS, POLICY, POLICY_SHA, check, check_catalog, run_method
from v4_rental_inputs import Opening
from utility_compare.joint_data import preference_paragraph

HERE=Path(__file__).resolve().parent
NOW=lambda:dt.datetime.now(dt.timezone.utc).isoformat()
EXAMPLE='synthetic_controlled_n500_structured_nonlinear_s73137_neutral'

def environment(threads):
    versions={}
    for name in ('numpy','pandas','scipy','matplotlib','threadpoolctl','igraph','leidenalg','scikit-learn'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    proc=Path('/proc/cpuinfo')
    chip=next((s.split(':',1)[1].strip() for s in proc.read_text().splitlines() if s.startswith('model name')),'unknown') if proc.exists() else platform.processor()
    return dict(python=sys.version,system=platform.platform(),chip=chip,versions=versions,
                numeric_threads=threads,workers=1,device='CPU',pools=threadpool_info(),
                cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),utc=NOW(),pid=os.getpid())

def plans(scope,cscope):
    specs=catalogs.plan()
    standard=[s for s in specs if s['protocol']!='stress']
    supplemental=[s for s in specs if s['protocol']=='stress']
    # One primary anchor case goes first for immediate checks.
    standard.sort(key=lambda s:s['case_id']!=EXAMPLE)
    if scope=='pilot':
        # Keep one neutral structured case for every city and both utility families when available.
        standard=[s for s in standard if s['seed']==73137 and s['input_mode']=='structured'
                  and s['n']==min(x['n'] for x in standard if x['city']==s['city'])]
        supplemental=[s for s in supplemental if s['seed']==84031 and s['city']=='Controlled']
    elif scope=='smoke':
        standard=standard[:1];supplemental=[]
    elif scope!='full':raise ValueError(scope)
    c=[]
    if cscope!='off':
        for s in standard:
            if cscope=='panel' and (s['seed']!=73137 or s['input_mode']!='structured' or
               s['n']!=min(x['n'] for x in standard if x['city']==s['city'])):continue
            c.append(dict(s,phase='C',original=s['case_id'],case_id='runtime_'+s['case_id']))
        first=standard[0]
        c.append(dict(first,phase='C',original=first['case_id'],case_id='volunteered_'+first['case_id'],opening='volunteered'))
    return standard+supplemental,c

def signature(package,scope,cscope,threads):
    a,c=plans(scope,cscope)
    body=dict(format=1,source_sha256=package,policy_sha256=POLICY_SHA,scope=scope,
         c_scope=cscope,threads=threads,epsilon=.05,absolute_tolerance=1e-12,interval=[.5,1.5],
         horizon=15,iq_prefixes=BUDGETS,ample_prefixes=ample_engine.CHECKPOINTS,
         methods=METHODS,primary_iq_turns=[5,8,10,12],primary_reference='AMPLe 15',
         cases=a,c_cases=c,old_serial_policy_sha256='2e15ff22e2376c114d322cb581829f807af660779bd8c9afbfa737f374a5aa48',
         old_policy_notes="Serial checkpoint bytes were absent. We use the supplied NYC checkpoint and audit historical endpoints separately.",
         summary_scope='descriptive repeated simulated profiles',offline_training='pretrained frozen policy, no training charged to online timing')
    return dict(identity=sha(encode(body)),**body)

def mkdir_run(root,m,archive=None):
    root.mkdir(parents=True,exist_ok=True); f=root/'manifest.json'
    if f.exists():
        prior=read(f)
        check(prior['identity']==m['identity'] and prior==json.loads(encode(m)),
              "Plan, code, threads or scope changed. Use the original settings or a fresh RUN_NAME.")
    else:
        check(not (root/'raw').exists(),"Existing data without manifest. Choose a new run directory.")
        write(f,m)
    if archive:
        data=Path(archive).read_bytes()
        check(sha(data)==m['source_sha256'],'Package identity mismatch')
        if not (root/'source.zip').exists():atomic(root/'source.zip',data)
        else:check(sha((root/'source.zip').read_bytes())==m['source_sha256'],'Different saved source')
    if (HERE/'README.md').exists():atomic(root/'README.md',(HERE/'README.md').read_bytes())

def prepare(s):
    original=next(v for v in catalogs.plan() if v['case_id']==s.get('original',s['case_id']))
    p=catalogs.prepare(original)
    if s['opening']=='volunteered':
        ev=preference_paragraph(dict(weights=p.oracle.weights,powers=p.oracle.powers),p.catalog.names)
        opening=Opening(ev['text'],tuple(ev['schema']),tuple(ev['evidence']))
        p=dataclasses.replace(p,opening=opening,metadata={**p.metadata,'opening_policy':'volunteered',
           'opening_judgments':opening.count,'opening_charged_turns':0,'opening_provenance':ev['protocol']})
    return p

def dir_for(root,s):return root/'raw'/s['case_id']

def register(root,m,s,p):
    key=check_catalog(s,p)
    dest=dir_for(root,s)/'inputs.json.gz'
    if not dest.exists():commit(dest,measure.frozen_inputs(s,p,key),m['identity'])
    else:check(restore(dest,m['identity'])['key']==key,'A regenerated input does not match its checkpoint.')
    return key

def flag(root,s,method,e):
    path=dir_for(root,s)/(method+'.failure.json')
    write(path,dict(error=f'{type(e).__name__}: {e}',at=NOW(),traceback=traceback.format_exc()[-6000:]))
    print(f"ERROR {s['case_id']} {method} — {e}",flush=True)

def save_result(root,m,s,tag,record):
    d=dir_for(root,s)
    commit(d/(tag+'.json.gz'),record,m['identity'])
    (d/(tag+'.failure.json')).unlink(missing_ok=True)

def run_block(root,m,cases,methods,stage,epoch):
    started=time.perf_counter()
    tasks=[(s,[name for name in methods if not (dir_for(root,s)/(name+'.json.gz')).exists()]) for s in cases]
    count=sum(len(todo) for _,todo in tasks)
    print(f"{stage} | {len(cases)} cases · {count} remaining method runs",flush=True)
    done=failed=0
    for i,(s,todo) in enumerate(tasks):
        if not todo:continue
        # Cross over execution order. Individual feedback RNGs always start fresh.
        if i%2:todo=todo[::-1]
        try:
            p=prepare(s); key=register(root,m,s,p)
        except Exception as err:
            for tag in todo:flag(root,s,tag,err)
            failed+=len(todo)
            if done==0 and failed>=4:raise
            continue
        for name in todo:
            try:
                arm=run_method(s,p,name,epoch)
                save_result(root,m,s,name,dict(input_key=key,arm=arm))
                done+=1
            except Exception as err:
                flag(root,s,name,err);failed+=1
                if done==0 and failed>=4:raise
        if done<=4 or i%4==0 or done+failed==count:
            elapsed=time.perf_counter()-started
            print(f"{stage} · {done}/{count} saved · {failed} failures · {elapsed/60:.1f} min · {s['case_id']}",flush=True)
    return failed

def run_c(root,m,epoch,cache):
    todo=[(i,s) for i,s in enumerate(m['c_cases']) if not (dir_for(root,s)/'C.json.gz').exists()]
    if not todo:
        print('C has no pending pairs. Model setup skipped.',flush=True)
        return
    from qwen_assets import session
    print(f"C · {len(todo)} fresh paired runs. The two model arms share a warmed server.",flush=True)
    with session(cache,threads=m['threads']) as (model,setup):
        write(root/'epochs'/(epoch+'_cold.json'),setup)
        for j,(idx,s) in enumerate(todo,1):
            try:
                p=prepare(s);key=register(root,m,s,p)
                order=('qwen','bypass') if idx%2==0 else ('bypass','qwen')
                print(f"C {j}/{len(todo)} · {s['case_id']} · {order[0]} first",flush=True)
                arms={b:run_method(s,p,'IQ-Full',epoch,backend=b,model=model) for b in order}
                rec=dict(input_key=key,order='-'.join(order),**arms)
                pair=outcomes.c_pair(s,rec)
                check(pair['prompt_status'],'Unsafe or missed bypass')
                save_result(root,m,s,'C',rec)
                print(f"  Point seconds {pair['qwen_seconds']:.3f} → {pair['bypass_seconds']:.3f} · decisions match {pair['decision_parity']}",flush=True)
            except Exception as error:
                flag(root,s,'C',error)
                # A failed provider can invalidate the whole live comparison.
                # Never fabricate a timing or replace either arm with a cached run.
                raise

def selfcheck(package,quick=False):
    import gc
    check(sha(POLICY.read_bytes())==POLICY_SHA,'Policy checkpoint changed')
    m=signature(package,'smoke','off',1)
    s=m['cases'][0]
    check(s['case_id']==EXAMPLE and len(catalogs.plan())==249,'Unexpected plan')
    q=measure.metrics(np.array([1.,.96,.5]),[0,1,2])
    check(q['coverage_valid'] and abs(q['alpha']-.475)<1e-12 and q['tp']==2 and q['fp']==1, 'Additive alpha')
    check(measure.metrics(np.array([1.,.96,.5]),[0])['alpha'] is None,'A miss must invalidate alpha')
    check(measure.metrics(np.array([1.,1/1.05,1/1.05]),[0,1,2])['true_targets']==3, 'Boundary inclusion')
    check(measure.metrics(np.zeros(3),[0,1,2])['alpha']==0.,'All-zero optimum')
    if quick:return
    print('Preflight · equation checks, frozen case, all four adaptive models, checkpoint and export',flush=True)
    ample_test=ample_engine.preflight()
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);root=base/'run';mkdir_run(root,m)
        check(run_block(root,m,[s],METHODS,'Check','unit')==0,'Arm failure')
        totals=outcomes.build(root,m,charts=False)
        check(totals['complete'] and not totals['conditional_violations'],'Preflight failed')
        path=dir_for(root,s)/'IQ-Full.json.gz'
        first=sha(path.read_bytes())
        run_block(root,m,[s],METHODS,'Resume','unit2')
        check(sha(path.read_bytes())==first,'Resume changed an existing trajectory')
        t=pd.read_csv(root/'report/START_HERE.csv')
        check(list(sorted(t.iq_turns))==[5,8,10,12] and set(t.ref_turns)=={15} and (t.iq_comparisons==t.iq_turns-1).all(),'Wrong A budget table')
        check((t.joint==(t.iq_lower+t.tied+t.iq_higher)).all() and t.iq_alpha.isna().equals(t.joint.eq(0)),'Unpaired alpha')
        check(totals['archived_endpoint_checks']==3,'Missing reference endpoints')
        if totals['archive_differences']:
            print('Warning: numerical parity differs on a known case. Inspect archive_parity.csv and package versions.',flush=True)
        frozen=restore(path,m['identity'])['arm']
        p=prepare(s);feedback=p.oracle.new_feedback()
        def delayed(i,j):
            a=feedback(i,j)
            return a if len(feedback.log)<=4 else -a
        twin=iq_engine.run_iq(p.catalog,delayed,checkpoint=POLICY,seed=p.seeds['learner'],opening_text=p.opening.text,
          opening_schema=p.opening.schema,range_answer=p.range_answer,budgets=(5,15),certify=False)
        check(np.allclose(twin['snapshots'][5]['scores'],frozen['snapshots']['5']['snapshot']['scores'],rtol=0,atol=1e-12),
              'Prefix depends on answers past its cutoff')
        out=export(root,base/'smoke.zip')
        unpack(out,base/'copy')
        check(sha((base/'copy'/path.relative_to(root)).read_bytes())==first,'Export round trip')
        recovered=outcomes.build(base/'copy',m,charts=False)
        check(recovered==totals,'Recovered scorebook mismatch')
        try:restore(path,'different-run')
        except ValueError:pass
        else:raise AssertionError('Wrong identity accepted')
    gc.collect()
    print('Preflight passed.',flush=True)
    return dict(known_case=EXAMPLE,archive_endpoints=totals['archived_endpoint_checks'],parity_differences=totals['archive_differences'],
                ample=ample_test,budget_integrity=True,prefix_invariance=True,missing_alpha_check=True,export_recovery=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['preflight','inspect','ab','c','report','only_a','only_b','only_ample'])
    for name in ('root','source','cache','dest'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--scope',choices=['full','pilot','smoke'],default='full')
    parser.add_argument('--c-scope',choices=['all','panel','off'],default='all')
    parser.add_argument('--threads',type=int,choices=[1,2],default=2)
    args=parser.parse_args()
    root=args.root;package=sha(args.source.read_bytes())
    epoch=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    with threadpool_limits(limits=args.threads):
        selfcheck(package,quick=True)
        if args.action=='preflight':
            result=selfcheck(package)
            write(args.cache/'preflight.json',result)
            return
        if args.action in ('report','inspect'):
            m=read(root/'manifest.json')
            check(m['source_sha256']==package,'Use the notebook version matching these results')
            if args.action=='inspect':
                print(len(list((root/'raw').glob('*/*.json.gz'))),'checkpoint files including case inputs')
                if (root/'report/status.json').is_file():print('Last report',read(root/'report/status.json'))
                return
        else:
            m=signature(package,args.scope,args.c_scope,args.threads)
            mkdir_run(root,m,args.source)
            if (args.cache/'preflight.json').exists():atomic(root/'preflight.json',(args.cache/'preflight.json').read_bytes())
            write(root/'epochs'/(epoch+'.json'),dict(environment=environment(args.threads),action=args.action,
                resumed=(root/'raw').exists(),prior_report=(root/'report/status.json').exists()))
            if args.action=='ab' and (root/'report/status.json').is_file() and args.dest.exists():
                prior=read(root/'report/status.json')
                if prior['completed']-prior['runtime_pairs']==4*len(m['cases']) and not prior['failed']:
                    if all((dir_for(root,s)/(name+'.json.gz')).is_file() for s in m['cases'] for name in METHODS):
                        print('A and B are already saved. Reusing their report.',flush=True)
                        return
        failure=None
        try:
            if args.action in ('ab','only_a','only_b'):
                originals=[s for s in m['cases'] if s['protocol']!='stress']
                stress=[s for s in m['cases'] if s['protocol']=='stress']
                if args.action!='only_b':
                    need_a=any(not (dir_for(root,s)/(name+'.json.gz')).exists() for s in originals for name in METHODS[:2])
                    run_block(root,m,originals,METHODS[:2],'A · budget curves',epoch)
                    if args.action=='ab' and need_a:
                        print('Writing A before the additional model comparisons.',flush=True)
                        outcomes.build(root,m,charts=True)
                        export(root,args.dest)
                if args.action!='only_a':
                    run_block(root,m,originals,METHODS if args.action=='only_b' else METHODS[2:],'B · original profiles',epoch)
                    run_block(root,m,stress,METHODS,'B · curvature controls',epoch)
            if args.action=='only_ample':
                run_block(root,m,m['cases'],('AMPLe',),'AMPLe · baseline only',epoch)
            if args.action=='c':
                run_c(root,m,epoch,args.cache)
        except (Exception,KeyboardInterrupt) as err:
            failure=err
            write(root/'epochs'/(epoch+'_failure.json'),dict(error=str(err),trace=traceback.format_exc()[-6000:]))
        finally:
            counts=outcomes.build(root,m,charts=True)
            export(root,args.dest)
        if failure is not None:raise failure
        if counts['failed'] and args.action!='report':raise RuntimeError("A method failed. See report/completion.csv. Rerun to retry.")
if __name__=='__main__':main()
