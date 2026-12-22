"""Lightweight checks on the supplied release, without optimization."""
import csv,gzip,hashlib,json,unittest
from pathlib import Path

BASE=Path(__file__).resolve().parent/'measured'
def read(name):
    with (BASE/name).open(newline='') as fp:
        return list(csv.DictReader(fp))
def data(name):
    return json.loads(gzip.decompress((BASE/name).read_bytes()))

class TestScale(unittest.TestCase):
    def test_progress(self):
        s=data('snapshots.gz')
        for digest,ids in s['sets'].items():
            self.assertEqual(ids,sorted(set(ids)))
            self.assertEqual(digest,hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest())
        for trial,stages in s['by_trial'].items():
            earlier=None
            for point in ('1','5','30','finish'):
                o,w=[set(s['sets'][stages[point][k]]) for k in ('outer','witnessed')]
                self.assertTrue(w<=o)
                if earlier:
                    a,b=earlier
                    self.assertTrue(o<=a and b<=w)
                earlier=o,w

    def test_fixed_history(self):
        out={}
        for r in read('times.csv'):
            self.assertEqual(sum(int(r[t+'_lp']) for t in ('row','screen','witness','box')),int(r['all_lp']))
            if r['limit']!='finish':continue
            key=(r['tag'],r['condition'],r['arm'])
            self.assertEqual(out.setdefault(key,r['outer_hash']),r['outer_hash'])
            if r['arm']=='single' and r['condition']=='last':
                self.assertEqual((r['fallback'],r['exact'],r['kept']),('1','0','5426'))
            else:
                self.assertEqual(r['outer_hash'],r['witness_hash'])
                self.assertEqual(r['exact'],'1')
        for (tag,condition,arm),result in out.items():
            if arm=='omit':self.assertEqual(result,out[tag,condition,'omit_share'])
        self.assertEqual(out['73141-linear','last','omit'],out['73141-linear','clean','single'])

    def test_target_ids(self):
        seen={}
        for r in read('cases.csv'):
            ids=set(map(int,r['retained_target_ids'].split()))
            self.assertEqual(len(ids),int(r['targets']))
            self.assertEqual(ids,seen.setdefault((r['city'],r['case']),ids))
            self.assertEqual(r['missed_ids'],'')
            self.assertEqual(int(r['turns']),{'range':1,'all':0}.get(r['arm'],15))
        self.assertEqual(len(seen),8)
        for r in read('paired_alpha.csv'):
            self.assertEqual(int(r['eligible']),1 if r['city']=='NYC' else 3)
            self.assertEqual(r['eligible'],r['joint'])
            if r['right']=='omit' and r['limit']=='finish':self.assertEqual(r['joint'],r['tie'])

    def test_transfer_scope(self):
        for row in read('support.csv'):
            if row['tag']!='73141-linear' or row['arm']!='omit_share':continue
            if row['condition']=='clean':
                self.assertEqual(int(row['ceiling_proofs']),428)
                self.assertEqual(int(row['transferred_row_branch_pairs']),59395)
            else:
                self.assertEqual(int(row['viable_or_undecided']),1)
                self.assertEqual(int(row['transferred_row_branch_pairs']),0)

if __name__=='__main__':unittest.main()
