"""System performance sampling during a run.

stdlib + macOS tools only — no psutil dependency for what `resource`, `os` and
`vm_stat` already provide.

On Apple Silicon there is no discrete VRAM and no per-process GPU meter without
sudo (`powermetrics`). Rather than print a fabricated number, GPU memory is
reported as the process's resident size against the unified pool, and labelled
as such.
"""

from __future__ import annotations

import os
import resource
import subprocess
import threading
import time


def _rss_bytes() -> int:
    # macOS reports ru_maxrss in bytes; Linux in kilobytes.
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if os.uname().sysname == "Darwin" else r * 1024


def _system_memory() -> dict:
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True,
                             timeout=3).stdout
        page = 16384
        vals = {}
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip().rstrip(".")
            if v.isdigit():
                vals[k.strip()] = int(v) * page
        free = vals.get("Pages free", 0) + vals.get("Pages inactive", 0)
        return {"system_free_gb": round(free / 1024**3, 2)}
    except Exception:
        return {}


class SystemMonitor(threading.Thread):
    """Samples on an interval; keeps the series so peaks are not lost."""

    def __init__(self, interval_s: float = 2.0) -> None:
        super().__init__(daemon=True, name="SystemMonitor")
        self.interval = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._t0 = time.perf_counter()
        self._cpu0 = time.process_time()

    def stop(self) -> None:
        self._stop.set()

    def sample(self) -> dict:
        wall = time.perf_counter() - self._t0
        cpu = time.process_time() - self._cpu0
        s = {
            "t": round(wall, 3),
            "process_rss_gb": round(_rss_bytes() / 1024**3, 3),
            "process_cpu_pct": round(100 * cpu / wall, 1) if wall > 0 else 0.0,
            "load_1m": round(os.getloadavg()[0], 2),
        }
        s.update(_system_memory())
        return s

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self.sample())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def summary(self) -> dict:
        if not self.samples:
            return {"note": "no samples"}
        rss = [s["process_rss_gb"] for s in self.samples]
        cpu = [s["process_cpu_pct"] for s in self.samples]
        load = [s["load_1m"] for s in self.samples]
        return {
            "peak_process_rss_gb": max(rss),
            "mean_process_cpu_pct": round(sum(cpu) / len(cpu), 1),
            "peak_load_1m": max(load),
            "n_samples": len(self.samples),
            # Honest about what cannot be measured here.
            "gpu_utilization": "unavailable without sudo powermetrics",
            "vram_gb": "n/a — Apple Silicon unified memory; see peak_process_rss_gb",
        }
