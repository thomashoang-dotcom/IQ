"""Self-checks for the released adaptive study and its post hoc extension."""
from pathlib import Path
from collections import defaultdict
import json,gzip,csv,unittest

M=Path(__file__).resolve().parent/'measured'
def load(n):
    with (M/n).open(newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(gzip.decompress(p.read_bytes()))

class AdaptiveTests(unittest.TestCase):
    def test_trajectory(self):
        rows=load('questions.csv')
        self.assertEqual(len(rows),324*14)
        grouped=defaultdict(list)
        for r in rows:grouped[r['index'],r['arm'],r['condition']].append(r)
        self.assertEqual(len(grouped),324)
        for (index,arm,sc),g in grouped.items():
            self.assertEqual(len(g),14)
            self.assertEqual(len({(r['a'],r['b']) for r in g}),14)
            for r in g:
                expected=r['truthful']
                if r['question']=='3':
                    if sc=='abstain':expected=''
                    if sc=='flip':expected=str(-int(expected))
                self.assertEqual(r['recorded'],expected)
                if int(r['question'])<=3:self.assertEqual(r['pair_changed'],'0')
        for i in range(36):
            records=read(M/'parity'/f'i{i:02}.json.gz')['records']
            self.assertEqual(len(records),9)
            indices={tuple(r['indices']) for r in records if r['arm']=='random'}
            self.assertEqual(len(indices),1)
    def test_coverage_and_conflicts(self):
        data=load('secondary_cases.csv')
        self.assertEqual(len(data),324*4)
        for r in data:
            self.assertEqual(r['turns'],'15')
            self.assertEqual(r['signed_replies'],'13' if r['condition']=='abstain' else '14')
            self.assertEqual(r['alpha']=='',int(r['misses'])>0)
            if r['output']=='protected':
                self.assertEqual((r['exact'],r['full'],r['misses']),('1','1','0'))
            if r['range_fallback']=='1':
                self.assertEqual((r['output'],r['condition'],r['exact'],r['size']),('observed','flip','0','63'))
        g=[r for r in data if r['output']=='observed' and r['condition']=='flip']
        self.assertEqual([sum(int(r[k]) for r in g) for k in ('full','misses','range_fallback','exact')],[86,48,27,81])
    def test_primary_secondary(self):
        a,b=load('cases.csv'),load('secondary_cases.csv')
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x['history'],y['history'])
            self.assertEqual(x['output'],y['output'])
            self.assertTrue(set(y['ids'].split())<=set(x['ids'].split()))
            self.assertEqual(x['missed_ids'],y['missed_ids'])
            if x['output'] in ('observed','protected'):
                self.assertLessEqual(int(x['witnessed']),int(y['witnessed']))
        tab=load('secondary_checks.csv')
        self.assertEqual(sorted(r['decision'] for r in tab),['e']*4+['w'])
        for name in ('paired_alpha.csv','secondary_alpha.csv'):
            for r in load(name):
                self.assertEqual(r['eligible'],'18')
                self.assertEqual(int(r['joint']),sum(int(r[k]) for k in ('lower','tied','higher')))
                self.assertIn(r['truth'],('linear','nonlinear'))
if __name__=='__main__':unittest.main()
