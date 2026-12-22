"""Single writer. A transaction is a complete simulated arm, or both C arms."""
from pathlib import Path
import os, time, uuid, gzip, json, hashlib, zipfile, io, sys, tempfile
import numpy as np

def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    if isinstance(x,set):return sorted(x)
    raise TypeError(f"Cannot encode {type(x).__name__}")

def encode(x):
    return json.dumps(x,allow_nan=False,default=default,ensure_ascii=False,separators=(',',':')).encode()

def sha(raw):return hashlib.sha256(raw).hexdigest()

def atomic(p,raw):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('xb') as f:
            f.write(raw);f.flush()
            try:os.fsync(f.fileno())
            except OSError:pass
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)

def write(p,obj):atomic(p,encode(obj))

def read(p):return json.loads(Path(p).read_bytes())

def commit(p,obj,identity):
    # An inner checksum also detects misplaced or truncated checkpoints.
    raw=encode(obj)
    head=encode(dict(sha256=sha(raw),run=identity,name=p.name,case=p.parent.name))
    atomic(p,gzip.compress(head+b'\n'+raw,compresslevel=3,mtime=0))

def restore(p,identity):
    head,raw=gzip.decompress(p.read_bytes()).split(b'\n',1)
    h=json.loads(head)
    if h!=dict(sha256=sha(raw),run=identity,name=p.name,case=p.parent.name):
        raise ValueError("Wrong identity or damaged checkpoint: "+str(p))
    return json.loads(raw)

def export(root,dest):
    root=Path(root)
    dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name('.'+dest.name+'.partial')
    checks={}
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as out:
            for file in sorted(root.rglob('*')):
                if not file.is_file() or file.name.startswith('.') or file.name.endswith('.tmp'): continue
                key=file.relative_to(root).as_posix()
                if key=='SHA256SUMS.json':continue
                raw=file.read_bytes()
                checks[key]=sha(raw)
                out.writestr(key,raw,compress_type=zipfile.ZIP_STORED if key.endswith(('.gz','.png','.zip')) else zipfile.ZIP_DEFLATED)
            out.writestr('SHA256SUMS.json',encode(checks))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError("Archive validation failed")
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {dest} ({dest.stat().st_size/2**20:.1f} MiB).",flush=True)
    return dest

def unpack(src,target):
    target=Path(target).resolve()
    with zipfile.ZipFile(src) as z:
        if 'SHA256SUMS.json' not in z.namelist():raise ValueError("Select this notebook's result ZIP.")
        sums=json.loads(z.read("SHA256SUMS.json"))
        if set(sums)!=(set(z.namelist())-{'SHA256SUMS.json'}) or len(sums)+1!=len(z.namelist()):
            raise ValueError("Result manifest mismatch")
        for name,expected in sums.items():
            file=(target/name).resolve()
            if not file.is_relative_to(target) or Path(name).is_absolute():raise ValueError('Path outside run')
            payload=z.read(name)
            if sha(payload)!=expected:raise ValueError('Result integrity failure: '+name)
            atomic(file,payload)
