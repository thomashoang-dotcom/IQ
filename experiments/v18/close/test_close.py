"""Fast regression tests for the supplied records. No scientific dependencies."""
import unittest,csv
from collections import defaultdict
from pathlib import Path
from fractions import Fraction
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from edge import examples

def data(table):
    with (HERE/'measured'/(table+'.csv')).open(newline='') as f:return list(csv.DictReader(f))

class TestClose(unittest.TestCase):
    def test_first_opportunity(self):
        sessions=defaultdict(list)
        for q in data('questions'):
            sessions[q['index'],q['arm'],q['condition']].append(q)
        self.assertEqual(len(sessions),324)
        counts=defaultdict(int)
        for (idx,arm,s),g in sessions.items():
            self.assertEqual(len(g),14)
            hit=next((q['question'] for q in g if int(q['close'])),None)
            self.assertEqual([q['question'] for q in g if int(q['opportunity'])],[] if hit is None else [hit])
            for q in g:
                if q['question']!=hit or s=='clean':self.assertEqual(q['recorded'],q['truthful'])
                elif s=='flip':self.assertEqual(int(q['recorded']),-int(q['truthful']))
                else:self.assertEqual(q['recorded'],'')
            counts[arm,s]+=int(hit is not None)
        for arm,n in [('random',29),('reinforce',24),('entropy',36)]:
            for s in ('clean','flip','abstain'):self.assertEqual(counts[arm,s],n)

    def test_protection(self):
        rows=data('cases')
        flip=[r for r in rows if r['condition']=='flip' and r['protocol']=='first' and r['segment']=='trigger']
        self.assertEqual(len(flip),178)
        self.assertTrue(all(r['full']==r['timed_exact']=='1' and r['fallback']=='0' for r in flip))
        old=[r for r in rows if r['condition']=='flip' and r['protocol']=='third' and r['output']=='observed']
        self.assertEqual(sum(int(r['misses']) for r in old),48)
        self.assertEqual(sum(int(r['lost_favorite']) for r in old),10)
        self.assertEqual(sum(int(r['lost_all']) for r in old),5)
        self.assertTrue(all(r['segment']=='separated' for r in old if int(r['misses'])))
        self.assertTrue(all(bool(r['alpha'])==bool(int(r['full'])) for r in rows))

    def test_closeness_is_insufficient(self):
        checks=list(examples())
        self.assertEqual(len(checks),17)
        self.assertEqual(str(Fraction(1,1001)),checks[-1]['observed_recall'])
        self.assertLess(Fraction(checks[-1]['normalized_pair_gap']),Fraction(1,10**12))
        self.assertEqual(checks[-1]['lost'],1000)

    def test_fallback_split_and_joint_counts(self):
        s=[r for r in data('summary') if r['protocol']=='third' and r['condition']=='flip'
            and r['arm']=='entropy' and r['segment']=='all']
        table={r['status']:r for r in s}
        self.assertEqual(int(table['regular']['sessions']),27)
        self.assertEqual(int(table['fallback']['sessions']),9)
        for k in ('regular','all'):
            delta=float(table[k]['prot_mean_rows'])-float(table[k]['obs_mean_rows'])
            self.assertEqual(delta>0,k=='regular')
        for r in data('paired_alpha'):
            counts=sum(int(r[k]) for k in ('protected_lower','tied','protected_higher'))
            self.assertEqual(counts,int(r['joint']))
            self.assertLessEqual(counts,int(r['eligible']))
            self.assertEqual(bool(counts),bool(r['observed_alpha']) and bool(r['protected_alpha']))

if __name__=='__main__':unittest.main()
