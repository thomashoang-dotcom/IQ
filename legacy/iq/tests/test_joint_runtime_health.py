"""Resource probes respect container limits and preserve diagnostic evidence."""
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from utility_compare.runtime_health import RuntimeHeartbeat, require_memory, resource_snapshot


class RuntimeHealthTests(unittest.TestCase):
    def write(self, root, name, value):
        path=Path(root)/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(value,encoding="utf-8")

    def test_container_ancestor_allowance_bounds_available_host_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proc=root/"proc";cgroup=root/"cgroup"
            self.write(proc,"self/status","VmRSS:\t120 kB\nVmHWM:\t200 kB\n")
            self.write(proc,"meminfo","MemTotal: 16000 kB\nMemAvailable: 8000 kB\n")
            self.write(proc,"self/cgroup","0::/team/job\n")
            self.write(cgroup,"team/job/memory.max","4000000\n")
            self.write(cgroup,"team/job/memory.current","1000000\n")
            self.write(cgroup,"team/job/memory.events","oom 1\noom_kill 1\n")
            self.write(cgroup,"team/memory.max","10000000\n")
            self.write(cgroup,"team/memory.current","9000000\n")
            self.write(cgroup,"memory.max","max\n")
            self.write(cgroup,"memory.current","12000000\n")
            with patch("utility_compare.runtime_health.subprocess.run") as gpu:
                snapshot=resource_snapshot(root,proc_root=proc,cgroup_root=cgroup)
            gpu.assert_not_called()
            self.assertEqual(snapshot["process_rss_bytes"],120*1024)
            self.assertEqual(snapshot["process_peak_rss_bytes"],200*1024)
            self.assertEqual(snapshot["cgroup_memory_limit_bytes"],4000000)
            self.assertEqual(snapshot["cgroup_memory_available_bytes"],1000000)
            self.assertEqual(snapshot["effective_available_memory_bytes"],1000000)
            self.assertEqual(snapshot["cgroup_memory_events"]["oom_kill"],1)
            self.assertGreater(snapshot["disk_free_bytes"],0)
            json.dumps(snapshot,allow_nan=False)

    def test_v1_limits_and_unlimited_sentinel_are_distinguished(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proc=root/"proc";cgroup=root/"cgroup"
            self.write(proc,"self/cgroup","5:memory:/worker\n")
            self.write(cgroup,"memory/worker/memory.limit_in_bytes","4096\n")
            self.write(cgroup,"memory/worker/memory.usage_in_bytes","1024\n")
            self.write(cgroup,"memory/worker/memory.failcnt","2\n")
            self.write(cgroup,"memory/memory.limit_in_bytes",str(1<<62))
            self.write(cgroup,"memory/memory.usage_in_bytes","8192\n")
            snapshot=resource_snapshot(root,proc_root=proc,cgroup_root=cgroup)
            self.assertEqual(snapshot["effective_available_memory_bytes"],3072)
            self.assertEqual(snapshot["cgroup_memory_events"]["failcnt"],2)
            self.assertEqual(snapshot["cgroup_memory_limit_bytes"],4096)

    def test_missing_metrics_remain_unknown_instead_of_zero_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            snapshot=resource_snapshot(temporary,proc_root=temporary,cgroup_root=temporary)
            self.assertIsNone(snapshot["process_rss_bytes"])
            self.assertIsNone(snapshot["effective_available_memory_bytes"])
            check=require_memory(1000000,snapshot=snapshot)
            self.assertFalse(check["checked"])

    def test_known_allocation_guard_counts_reserve(self):
        snapshot={"effective_available_memory_bytes":1024}
        self.assertTrue(require_memory(700,reserve_bytes=324,snapshot=snapshot)["checked"])
        with self.assertRaisesRegex(MemoryError,"before model load"):
            require_memory(700,reserve_bytes=325,snapshot=snapshot,stage="model load")
        for required,reserve in ((-1,0),(True,0),(1.,0),(0,-1)):
            with self.subTest(required=required,reserve=reserve),self.assertRaises(ValueError):
                require_memory(required,reserve_bytes=reserve,snapshot=snapshot)

    def test_optional_gpu_probe_is_bounded_and_parses_memory(self):
        response=subprocess.CompletedProcess([],0,stdout="0, NVIDIA L4, 23034, 2000, 21034\n",stderr="")
        with tempfile.TemporaryDirectory() as temporary,patch("utility_compare.runtime_health.subprocess.run",return_value=response) as run:
            snapshot=resource_snapshot(temporary,include_gpu=True,gpu_timeout=.2,proc_root=temporary,cgroup_root=temporary)
        self.assertEqual(run.call_args.kwargs["timeout"],.2)
        self.assertEqual(snapshot["gpu"]["status"],"ok")
        self.assertEqual(snapshot["gpu"]["devices"][0]["free_bytes"],21034*1024**2)
        with tempfile.TemporaryDirectory() as temporary,patch("utility_compare.runtime_health.subprocess.run",side_effect=subprocess.TimeoutExpired("nvidia-smi",.1)):
            snapshot=resource_snapshot(temporary,include_gpu=True,gpu_timeout=.1,proc_root=temporary,cgroup_root=temporary)
        self.assertEqual(snapshot["gpu"]["reason"],"nvidia-smi timed out")

    def test_heartbeat_records_live_stage_periodically_and_completion(self):
        periodic=threading.Event();calls=[]

        def snapshot(*args,**kwargs):
            calls.append(1)
            if len(calls)>=3:
                periodic.set()
            return {"process_rss_bytes":123}

        with tempfile.TemporaryDirectory() as temporary,patch("utility_compare.runtime_health.resource_snapshot",side_effect=snapshot):
            with RuntimeHeartbeat(temporary,"catalog",interval_seconds=.01,metadata={"case":4}) as heartbeat:
                heartbeat.update(stage="parse",rows=12)
                self.assertTrue(periodic.wait(timeout=2.))
                live=json.loads((Path(temporary)/"runtime_health.json").read_text())
                self.assertEqual(live["status"],"running")
                self.assertEqual(live["stage"],"parse")
            finished=json.loads((Path(temporary)/"runtime_health.json").read_text())
            events=[json.loads(line) for line in (Path(temporary)/"runtime_health_events.jsonl").read_text().splitlines()]
            self.assertEqual(finished["status"],"completed")
            self.assertEqual(finished["metadata"],{"case":4,"rows":12})
            self.assertGreaterEqual(len(events),4)
            self.assertIsNone(heartbeat.write_error)

    def test_heartbeat_preserves_original_failure_and_diagnostic_write_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError,"scientific failure"):
                with RuntimeHeartbeat(temporary,"fit",interval_seconds=60):
                    raise RuntimeError("scientific failure")
            finished=json.loads((Path(temporary)/"runtime_health.json").read_text())
            self.assertEqual(finished["status"],"failed")
            self.assertEqual(finished["error"],{"type":"RuntimeError","message":"scientific failure"})
            heartbeat=RuntimeHeartbeat(temporary,"fit",interval_seconds=60)
            with patch("utility_compare.runtime_health.Path.mkdir",side_effect=OSError("disk full")):
                with self.assertRaisesRegex(RuntimeError,"original exception"):
                    with heartbeat:
                        raise RuntimeError("original exception")
            self.assertIn("disk full",heartbeat.write_error)


if __name__=="__main__":unittest.main()
