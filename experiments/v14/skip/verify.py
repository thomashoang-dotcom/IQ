"""Validate measured proof artifacts and positive and negative controls offline."""
from skip import BASE, DATA, sha256, require, proposal, eligible, preflight, check, Fraction
from large import input_matrix, certify
from statistics import median
import numpy as np
import argparse, json, csv

LOG = BASE/'results'
def rows(name):
    with (LOG/name).open() as f: return list(csv.DictReader(f))
def check_rejected(test, msg):
    try: test()
    except ValueError: return
    raise RuntimeError(msg)

def small_catalogs():
    preflight()
    archived = json.loads((DATA/'recorded.json').read_text())
    grouping = json.loads((DATA/'index.json').read_text())
    require(len(grouping)==3 and len(archived)==21,'serial cardinalities')
    certs = rows('certificates.csv')
    require(len(certs)==6,'certificates')
    for key, cases in grouping.items():
        with np.load(DATA/(key[:10]+'.npz'),allow_pickle=False) as mat: X=mat['X']
        require(X.shape==(128,500) and sha256(X.tobytes()).hexdigest()==key,'matrix')
        require(len(cases)==7 and all(eligible(X,archived[c],key) for c in cases),'catalog cases')
        one=archived[cases[0]]
        for invalid in [dict(one,volunteered=1),dict(one,transcript=one['transcript']*2),
          dict(one,transcript=[dict(i=0,j=1,answer=1),dict(i=0,j=1,answer=-1)])]:
            require(not eligible(X,invalid,key),'ineligible')
        for mode in ('rank','cutoff'):
            cell, = [r for r in certs if (r['matrix'],r['mode'])==(key,mode)]
            require(0<=Fraction(cell['eta'])<1 and Fraction(cell['minimum'])>Fraction(cell['correction'])>=0,'bound')
            # Floating proposals may vary. Each regenerated certificate must close.
            check(X,mode,proposal(X,mode))
    batches=rows('batches.csv')
    trials=rows('trials.csv')
    require(len(batches)==20 and len(trials)==420,'serial batches')
    for cell in rows('medians.csv'):
        match=lambda z: (z['mode'],z['path'])==(cell['mode'],cell['path'])
        r=[b for b in batches if match(b)]
        require(len(r)==5 and median(float(z['ms_per_interview']) for z in r)==float(cell['ms_per_interview']),'batch summary')
        for b in r:
            t=[z for z in trials if match(z) and z['trial']==b['trial']]
            require({z['case'] for z in t}==set(archived) and len(t)==21 and all(int(z['returned'])==128 for z in t),'serial output')
            require(sum(int(z['built']) for z in t)==int(b['builds'])==(3 if cell['path']=='reuse' else 21),'build count')
            require(abs(float(b['batch_ms'])/21-float(b['ms_per_interview']))<1e-10,'time denominator')
    print('Passed 6 regenerated catalog proofs, 21 transcripts, and 20 measured batch checks.')

def l4(small):
    saved=json.loads((LOG/'large_profiles.json').read_text())
    trials=rows('large_trials.csv')
    summary=rows('large_medians.csv')
    require(len(saved)==len(summary)==9 and len(trials)==27,'L4 counts')
    if small: summary=summary[:1]
    margins=[]
    for top in summary:
        case=top['case']
        m=json.loads((DATA/'l4'/(case+'.json')).read_text())
        X=input_matrix(m,None)
        obj=saved[case]
        proof=certify(X,m,obj)
        check_rejected(lambda:certify(X,m,dict(obj,mass=[1]*m['d'])),'uniform masses violate strict order')
        check_rejected(lambda:certify(X,m,dict(obj,twice_power=[2]*m['d'])),'all unit powers violate named curvature')
        reverse=dict(m)
        reverse['transcript']=[dict(q,answer=-q['answer']) for q in m['transcript']]
        reverse['wins']=[pair[::-1] for pair in m['wins']]
        check_rejected(lambda:certify(X,reverse,obj),'reversed answers')
        t=[z for z in trials if z['case']==case]
        require(len(t)==3 and all(int(z[k])==v for z in t for k,v in proof.items()),'logged certificate')
        require(median(float(z['total_s']) for z in t)==float(top['total_s']),'L4 summary')
        margins.append([proof['order_numerator']/proof['mass'],proof['choice_numerator']/proof['choice_denominator'],
                        proof['target_numerator']/proof['target_denominator']])
        del X
    print('Passed',len(summary),'offline L4 proofs and negative controls. Minimum order, choice and spread bounds',np.min(margins,axis=0))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--small',action='store_true',help='Check one L4 proof and all small catalog proofs.')
    a=ap.parse_args()
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        digest,path=line.split('  ',1)
        require(sha256((BASE/path).read_bytes()).hexdigest()==digest,path)
    small_catalogs()
    l4(a.small)
