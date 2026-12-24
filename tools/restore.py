"""Restore the original study cohort from immutable public files, without deleting user data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess,urllib.parse
ROOT=Path(__file__).resolve().parents[1]
REV='40f164d5b8f1d249bf95a6df8b74b577fd8e519d'
PREFIX='data/experiments/'
files=json.loads((ROOT/'release/inputs.json').read_text())
if len(files)!=264:raise ValueError('Unexpected manifest')
def restore(k):
    if not k.startswith(PREFIX) or '..' in k:raise ValueError(k)
    path=ROOT/k
    raw=path.read_bytes() if path.exists() else subprocess.check_output(['curl','-fsSL','--max-time','45','--retry','2','https://raw.githubusercontent.com/SWE-bench/experiments/'+REV+'/'+urllib.parse.quote(k[len(PREFIX):])])
    if hashlib.sha256(raw).hexdigest()!=files[k]:
        raise ValueError('Checksum mismatch, no overwrite: '+k)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:list(pool.map(restore,files))
    extra=[p.relative_to(ROOT).as_posix() for p in (ROOT/PREFIX).glob('evaluation/*/*/results/results.json') if p.relative_to(ROOT).as_posix() not in files]
    if extra:raise ValueError('Use a clean checkout; unlisted results present: '+str(extra[:3]))
    print('Verified',len(files),'pinned inputs')
