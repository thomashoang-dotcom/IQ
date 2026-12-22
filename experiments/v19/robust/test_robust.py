"""Fast tests of the released witnesses and algebra. Use run.py --verify for ledger replay."""
import csv
import json
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rational import construction

class Robustness(unittest.TestCase):
    @staticmethod
    def rows(name):
        with (HERE/'measured'/name).open() as f:return list(csv.DictReader(f))

    def test_all_gap_examples(self):
        for k in (5,8,16,42):
            small=construction(k,1)
            self.assertEqual(F(small['relative_gap']),F(21,24*2**k-21))
            self.assertEqual(small['ordinary_kept'],0)
            self.assertEqual(construction(k,1000)['protected_kept'],1001)

    def test_alternates(self):
        rows=self.rows('adaptive_cases.csv')
        self.assertEqual(len(rows),49)
        self.assertEqual(len({r['history'] for r in rows}),40)
        self.assertEqual(sum(int(r['ordinary_missed']) for r in rows),82)
        self.assertTrue(all(int(r['ordinary_missed'])>0 and r['protected_missed']=='0' for r in rows))
        self.assertEqual(sum(int(r['targets']) for r in rows),520)
        records=json.loads((HERE/'measured/replays.json').read_bytes())
        self.assertEqual(len(records),len(rows))
        self.assertTrue(all(r['charged_turns']==15 and len(r['transcript'])==14 for r in records))

    def test_signed_ledger(self):
        pairs=self.rows('fixed_pairs.csv')
        self.assertEqual(len(pairs),14)
        self.assertEqual([int(x['question']) for x in pairs if x['truthful']!=x['recorded']],[2])
        r=self.rows('fixed_cases.csv')
        self.assertEqual(len({x['history'] for x in r}),1)
        self.assertEqual([int(x['ordinary_missed']) for x in r],[0,0,45])
        self.assertTrue(all(x['protected_missed']=='0' for x in r))
        self.assertEqual(int(r[-1]['protected_kept']),109)

    def test_fixed_plans(self):
        w={r['arm']:r for r in self.rows('fixed_work.csv')}
        self.assertEqual([int(w[a]['exact_size']) for a in ('single','omit','omit_share')],[86,221,221])
        self.assertEqual([int(w[a]['row_lp']) for a in ('single','omit','omit_share')],[352,3966,874])
        self.assertTrue(all(row['conflicts']=='0' for row in w.values()))

if __name__=='__main__':unittest.main()
