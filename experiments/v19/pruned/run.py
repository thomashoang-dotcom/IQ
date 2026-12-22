"""Run or replay the two balanced redundancy-screened plans on the v18 records."""
import argparse,subprocess,sys,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Use assertions')
parser=argparse.ArgumentParser()
g=parser.add_mutually_exclusive_group(required=True)
g.add_argument('--verify',action='store_true')
g.add_argument('--run',action='store_true')
parser.add_argument('--out',type=Path)
a=parser.parse_args()
if a.run and not a.out:parser.error('Supply a new --out directory for measurements')
out=(a.out or here/'measured').resolve()
with tempfile.TemporaryDirectory(prefix='iq-trial-') as tmp:
    # Preserve the unmodified trial program even if the notebook unpacks
    # the experiment tree under a randomly generated name.
    (Path(tmp)/'experiments').symlink_to(here.parents[1],target_is_directory=True)
    if a.run:
        out.mkdir(parents=True,exist_ok=False)
        subprocess.run([sys.executable,'-B',here/'compare.py',tmp,'run',out/'trials'],check=True)
    subprocess.run([sys.executable,'-B',here/'verify.py',tmp,out/'trials'],check=True)
