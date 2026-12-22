"""Small, dependency-free runtime diagnostics for long notebook sessions.

No framework or CUDA context is initialized here. A stale running heartbeat is
evidence of an interrupted process, not proof that its cause was an OOM kill.
Linux cgroup OOM counters are recorded separately when the host exposes them.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import threading
import time


def _text(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def _integer(value):
    try:
        number=int(value)
    except (ValueError, TypeError):
        return None
    return number if number >= 0 else None


def _memory_value(value):
    """Read cgroup limits, treating v1's huge unlimited sentinel as absent."""
    number=_integer(value)
    return number if number is not None and number < 1 << 60 else None


def _key_values(text, *, kilo=False):
    result={}
    for line in (text or "").splitlines():
        parts=line.replace(":", " ", 1).split()
        if len(parts) < 2:
            continue
        value=_integer(parts[1])
        if value is not None:
            result[parts[0]]=value*1024 if kilo and len(parts)>2 and parts[2]=="kB" else value
    return result


def _cgroup_directories(proc_root, cgroup_root):
    root=Path(cgroup_root)
    candidates=[]
    for line in (_text(Path(proc_root)/"self"/"cgroup") or "").splitlines():
        parts=line.split(":", 2)
        if len(parts)!=3:
            continue
        controllers=parts[1].split(",")
        relative=PurePosixPath(parts[2])
        if ".." in relative.parts:
            continue
        if parts[0]=="0" and not parts[1]:
            candidates.append(root/str(relative).lstrip("/"))
        elif "memory" in controllers:
            candidates.extend((root/"memory"/str(relative).lstrip("/"), root/str(relative).lstrip("/")))
    candidates.extend((root, root/"memory"))
    seen=set()
    result=[]
    for candidate in candidates:
        current=candidate
        while current==root or root in current.parents:
            if str(current) not in seen:
                seen.add(str(current));result.append(current)
            if current==root:
                break
            current=current.parent
    return result


def _cgroup_memory(proc_root, cgroup_root):
    rows=[]
    for directory in _cgroup_directories(proc_root,cgroup_root):
        maximum=_text(directory/"memory.max")
        current=_text(directory/"memory.current")
        version=2
        if maximum is None and current is None:
            maximum=_text(directory/"memory.limit_in_bytes")
            current=_text(directory/"memory.usage_in_bytes")
            version=1
        if maximum is None and current is None:
            continue
        limit=_memory_value(maximum.strip()) if maximum is not None else None
        usage=_integer(current.strip()) if current is not None else None
        events=_key_values(_text(directory/"memory.events"))
        if version==1:
            failures=_text(directory/"memory.failcnt")
            if failures is not None:
                events["failcnt"]=_integer(failures.strip())
        row={"path":str(directory),"version":version,"limit_bytes":limit,
             "current_bytes":usage,"available_bytes":max(0,limit-usage) if limit is not None and usage is not None else None,
             "events":events}
        rows.append(row)
    finite_limits=[row["limit_bytes"] for row in rows if row["limit_bytes"] is not None]
    finite_available=[row["available_bytes"] for row in rows if row["available_bytes"] is not None]
    return {"cgroup_memory_limit_bytes":min(finite_limits) if finite_limits else None,
            "cgroup_memory_current_bytes":rows[0]["current_bytes"] if rows else None,
            "cgroup_memory_available_bytes":min(finite_available) if finite_available else None,
            "cgroup_memory_events":rows[0]["events"] if rows else {},
            "cgroup_memory_hierarchy":rows}


def _gpu_snapshot(timeout):
    try:
        response=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=timeout,check=False)
    except FileNotFoundError:
        return {"status":"unavailable","reason":"nvidia-smi not installed","devices":[]}
    except subprocess.TimeoutExpired:
        return {"status":"unavailable","reason":"nvidia-smi timed out","devices":[]}
    except OSError as exc:
        return {"status":"unavailable","reason":type(exc).__name__,"devices":[]}
    if response.returncode:
        return {"status":"unavailable","reason":"nvidia-smi returned a nonzero status","devices":[]}
    devices=[]
    try:
        for row in csv.reader(response.stdout.splitlines(),skipinitialspace=True):
            if not row:
                continue
            if len(row)!=5:
                raise ValueError("unexpected GPU fields")
            index,name,total,used,free=row
            sizes=[int(float(value)*1024**2) for value in (total,used,free)]
            if min(sizes)<0:
                raise ValueError("negative GPU memory")
            devices.append({"index":int(index),"name":name,"total_bytes":sizes[0],"used_bytes":sizes[1],"free_bytes":sizes[2]})
    except (ValueError, OverflowError):
        return {"status":"unavailable","reason":"nvidia-smi output could not be parsed","devices":[]}
    return {"status":"ok" if devices else "unavailable","devices":devices}


def resource_snapshot(path=None, *, include_gpu=False, gpu_timeout=2.0,
                      proc_root="/proc", cgroup_root="/sys/fs/cgroup"):
    """Return JSON-safe host/process/container resources without importing torch.

    Effective available memory is the smaller known host/container allowance;
    unlike host RAM alone, it respects exposed finite ancestor cgroup limits.
    Values that the runtime does not expose remain None rather than zero.
    """
    if isinstance(gpu_timeout,bool) or not math.isfinite(gpu_timeout) or gpu_timeout<=0:
        raise ValueError("gpu_timeout must be positive and finite")
    process=_key_values(_text(Path(proc_root)/"self"/"status"),kilo=True)
    host=_key_values(_text(Path(proc_root)/"meminfo"),kilo=True)
    snapshot={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),
        "process_rss_bytes":process.get("VmRSS"),"process_peak_rss_bytes":process.get("VmHWM"),
        "system_memory_total_bytes":host.get("MemTotal"),"system_memory_available_bytes":host.get("MemAvailable"),
        "cpu_count":os.cpu_count(),"cpu_affinity_count":None,"disk_free_bytes":None}
    snapshot.update(_cgroup_memory(proc_root,cgroup_root))
    allowances=[snapshot[key] for key in ("system_memory_available_bytes","cgroup_memory_available_bytes") if snapshot[key] is not None]
    snapshot["effective_available_memory_bytes"]=min(allowances) if allowances else None
    try:
        snapshot["cpu_affinity_count"]=len(os.sched_getaffinity(0))
    except (AttributeError,OSError):
        pass
    directory=Path.cwd() if path is None else Path(path).expanduser()
    while not directory.exists() and directory!=directory.parent:
        directory=directory.parent
    try:
        snapshot["disk_free_bytes"]=shutil.disk_usage(directory).free
    except OSError:
        pass
    if include_gpu:
        snapshot["gpu"]=_gpu_snapshot(float(gpu_timeout))
    return snapshot


def require_memory(required_bytes, *, reserve_bytes=0, snapshot=None, path=None, stage="next stage"):
    """Fail before a known allocation when an exposed memory budget is too low.

    This guard cannot predict unmeasured framework/solver overhead. Unknown
    memory capacity is reported explicitly and never treated as zero capacity.
    """
    for value,name in ((required_bytes,"required_bytes"),(reserve_bytes,"reserve_bytes")):
        if isinstance(value,bool) or not isinstance(value,int) or value<0:
            raise ValueError(f"{name} must be a nonnegative integer")
    current=resource_snapshot(path) if snapshot is None else snapshot
    available=current.get("effective_available_memory_bytes")
    needed=required_bytes+reserve_bytes
    if available is not None and available<needed:
        gib=1024**3
        raise MemoryError(f"Insufficient available RAM before {stage}: {available/gib:.2f} GiB available; "
                          f"{needed/gib:.2f} GiB required including reserve. Reduce concurrent work or use a higher-RAM runtime.")
    return {"checked":available is not None,"available_bytes":available,"required_bytes":required_bytes,
            "reserve_bytes":reserve_bytes,"capacity_known":available is not None}


class RuntimeHeartbeat:
    """Persist the current stage and periodic resources for interruption review.

    Use update(stage="...", key=value) between stages. Diagnostics write errors
    remain available in write_error and never replace the scientific exception.
    External termination cannot run __exit__; its last record stays 'running'.
    """
    def __init__(self, output_dir, stage, *, interval_seconds=15., metadata=None, include_gpu=False):
        if not isinstance(stage,str) or not stage.strip():
            raise ValueError("stage must be nonempty text")
        if isinstance(interval_seconds,bool) or not math.isfinite(interval_seconds) or interval_seconds<=0:
            raise ValueError("interval_seconds must be positive and finite")
        self.output_dir=Path(output_dir)
        self.stage=stage
        self.interval_seconds=float(interval_seconds)
        self.metadata={} if metadata is None else dict(metadata)
        self.include_gpu=bool(include_gpu)
        self.status="running";self.error=None;self.write_error=None
        self._stop=threading.Event();self._lock=threading.RLock();self._thread=None
        self._started=time.monotonic()

    def _record(self):
        with self._lock:
            payload={"stage":self.stage,"status":self.status,"error":self.error,"metadata":dict(self.metadata),
                     "elapsed_seconds":time.monotonic()-self._started,
                     "resources":resource_snapshot(self.output_dir,include_gpu=self.include_gpu)}
            temporary=self.output_dir/f".runtime_health.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                self.output_dir.mkdir(parents=True,exist_ok=True)
                text=json.dumps(payload,indent=2,allow_nan=False)+"\n"
                temporary.write_text(text,encoding="utf-8")
                temporary.replace(self.output_dir/"runtime_health.json")
                with (self.output_dir/"runtime_health_events.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(payload,separators=(",",":"),allow_nan=False)+"\n")
            except (OSError,TypeError,ValueError) as exc:
                self.write_error=f"{type(exc).__name__}: {exc}"
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return payload

    def update(self, stage=None, **metadata):
        with self._lock:
            if stage is not None:
                if not isinstance(stage,str) or not stage.strip():
                    raise ValueError("stage must be nonempty text")
                self.stage=stage
            self.metadata.update(metadata)
            return self._record()

    def _run(self):
        while not self._stop.wait(self.interval_seconds):
            self._record()

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError("A heartbeat context cannot be reused")
        self._record()
        self._thread=threading.Thread(target=self._run,name="runtime-health",daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.)
        self.status="completed" if exception_type is None else "failed"
        self.error=None if exception_type is None else {"type":exception_type.__name__,"message":str(exception)}
        self._record()
        return False
