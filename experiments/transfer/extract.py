"""Regenerate the transformed 2023 matrix from the original 2024 experiment export. No parcel identifiers are kept."""
import sys,json,hashlib,zipfile
from pathlib import Path
p=Path(sys.argv[1])
digest=hashlib.sha256(p.read_bytes()).hexdigest()
assert digest=='d89cb0f5fdbe98b01c6573939d17634b4171b43c694c7401c59e617257f87c08'
member='catalogs/n17167.json'
with zipfile.ZipFile(p) as z:obj=z.read(member)
src=json.loads(obj)
assert len(set(src['holdout_ids']))==len(src['holdout_X'])==128
assert len(set(src['ids']))==len(src['X'])==17167
assert set(src['holdout_ids']).isdisjoint(src['ids'])
assert all(len(row)==4 and all(0<=x<=1 for x in row) for row in src['holdout_X'])
fixture=dict(X=src['holdout_X'],names=src['features'],source_sha256=digest,member=member,member_sha256=hashlib.sha256(obj).hexdigest(),key='holdout_X',year=2023,scale_year=2024,rows=128,scale_rows=17167,parcel_overlap=0)
output=json.dumps(fixture,indent=2,allow_nan=False)+'\n'
Path(sys.argv[2]).write_text(output)
print(hashlib.sha256(output.encode()).hexdigest())
