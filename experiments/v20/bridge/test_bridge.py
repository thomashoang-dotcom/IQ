"""Boundary checks for the integrated experiment. Run python -B test_bridge.py."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D))
spec = importlib.util.spec_from_file_location("audit_bridge",D/"run.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Contract(unittest.TestCase):
    def setUp(self):
        self.key,(self.data,self.group) = next(iter(audit.study.make("dallas").items()))
        self.batch = audit.read(D/f"measured/dallas-{self.key[:10]}-0.gz")["batch"]

    def test_changed_answer_rejects_proof(self):
        mismatched = copy.deepcopy(self.data)
        mismatched["answers"][0].reverse()
        for r in self.batch[2:]:
            with self.assertRaises(AssertionError):
                audit.verify_ids(mismatched,audit.np.array(mismatched["X"]),r,{})

    def test_missing_target_leaves_alpha_undefined(self):
        _,_,y = self.group[0]
        rows = audit.score("dallas",self.key,self.group,"single",[int(y.argmin())])
        self.assertIsNone(rows[0]["alpha"])
        self.assertEqual(rows[0]["full"],0)
        self.assertEqual(rows[0]["alpha_reason"],"missed targets")

    def test_protected_set_between_ordinary_and_screen(self):
        all_rows,screen,ordinary,shared,separate = [set(r["ids"]) for r in self.batch]
        self.assertEqual(shared,separate)
        self.assertTrue(ordinary < shared < screen < all_rows)

    def test_duplicate_screen_rival_rejected(self):
        r = self.batch[1]
        r["proof"]["ids"][0] = r["proof"]["ids"][1]
        with self.assertRaises(AssertionError):
            audit.verify_ids(self.data,audit.np.array(self.data["X"]),r,{})


if __name__=="__main__":
    unittest.main()
