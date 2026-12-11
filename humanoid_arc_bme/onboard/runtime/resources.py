"""Resource monitor for the operator UI: CPU per core, clocks, RAM, GPU load, temperatures, and the processes that matter.

Read-only. psutil is used when it is importable; the /proc and /sys fallbacks keep the basics working without it.
Jetson sysfs paths (Orin NX, JetPack 6): GPU load /sys/devices/platform/gpu.0/load (per mille), thermal zones, cpufreq.
A snapshot is cached for `ttl_s` so several UI tabs do not multiply the cost.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

WATCH = ("g1_deploy_onnx_ref", "dlio", "livox", "humanoid_arc_bme", "composed_camera", "teleimager", "run_vla", "ros2", "yolo")
GPU_LOAD = ("/sys/devices/platform/gpu.0/load", "/sys/devices/platform/bus@0/17000000.gpu/load")


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cpu_times() -> list[tuple[int, int]]:
    out = []
    for line in (_read("/proc/stat") or "").splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            v = [int(x) for x in line.split()[1:]]
            out.append((sum(v), v[3] + (v[4] if len(v) > 4 else 0)))   # total, idle+iowait
    return out


class ResourceMonitor:
    def __init__(self, ttl_s: float = 1.0, clock=time.monotonic):
        self.ttl, self.clock = ttl_s, clock
        self._lock = threading.Lock()
        self._bg_lock, self._bg = threading.Lock(), None
        self._cache: tuple[float, dict] | None = None
        self._prev_cpu = _cpu_times()
        self._psutil = None
        try:
            import psutil

            self._psutil = psutil
            psutil.cpu_percent(percpu=True)       # prime the counters
        except ImportError:
            pass

    def _cpu_percent(self) -> list[float]:
        if self._psutil is not None:
            return [round(x, 1) for x in self._psutil.cpu_percent(percpu=True)]
        cur = _cpu_times()
        out = []
        for (t1, i1), (t0, i0) in zip(cur, self._prev_cpu):
            out.append(round(100.0 * (1.0 - (i1 - i0) / (t1 - t0)), 1) if t1 > t0 else 0.0)
        self._prev_cpu = cur
        return out

    def _temps(self) -> dict:
        out = {}
        for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            t, v = _read(str(z / "type")), _read(str(z / "temp"))
            if t and v and v.lstrip("-").isdigit():
                out[t] = round(int(v) / 1000.0, 1)
        return out

    def _gpu(self) -> dict:
        for p in GPU_LOAD:
            v = _read(p)
            if v is not None and v.isdigit():
                return {"load_pct": int(v) / 10.0, "freq_mhz": (int(_read("/sys/class/devfreq/17000000.gpu/cur_freq") or 0) // 1_000_000)}
        return {"load_pct": None, "freq_mhz": None}

    def _mem(self) -> dict:
        info = {}
        for line in (_read("/proc/meminfo") or "").splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) * 1024 if v.split() else 0
        total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
        sw_t, sw_f = info.get("SwapTotal", 0), info.get("SwapFree", 0)
        return {"total_mb": total // 2**20, "used_mb": (total - avail) // 2**20, "swap_used_mb": (sw_t - sw_f) // 2**20}

    def _procs(self) -> list[dict]:
        if self._psutil is None:
            return []
        out = []
        for p in self._psutil.process_iter(["pid", "name", "cmdline", "cpu_percent", "memory_info"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                if any(w in cmd or w in (p.info["name"] or "") for w in WATCH):
                    out.append({"pid": p.info["pid"], "cpu_pct": round(p.info["cpu_percent"] or 0.0, 1),
                                "rss_mb": (p.info["memory_info"].rss // 2**20) if p.info["memory_info"] else None, "cmd": cmd[:90]})
            except Exception:  # noqa: BLE001 - a process that exits while scanned
                continue
        return sorted(out, key=lambda r: -r["cpu_pct"])[:12]

    def latest(self) -> dict:
        """What the web request returns: the cached snapshot immediately, refreshed by a background thread, so a slow probe (process scan,
        sysfs) never holds a request slot (a hung /api/resources made heartbeats return 503 'busy' on 2026-11-13)."""
        with self._bg_lock:
            if self._bg is None or not self._bg.is_alive():
                if self._cache is None or self.clock() - self._cache[0] >= self.ttl:
                    self._bg = threading.Thread(target=self.snapshot, name="resources", daemon=True)
                    self._bg.start()
        if self._cache is None and self._bg is not None:
            self._bg.join(1.0)                         # only the very first call waits (bounded)
        c = self._cache
        return c[1] if c is not None else {"pending": True}

    def snapshot(self) -> dict:
        now = self.clock()
        with self._lock:
            if self._cache is not None and now - self._cache[0] < self.ttl:
                return self._cache[1]
            cur, mx = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"), _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
            disk = shutil.disk_usage("/")
            snap = {
                "cpu_pct": self._cpu_percent(),
                "cpu_mhz": int(cur) // 1000 if cur and cur.isdigit() else None,
                "cpu_max_mhz": int(mx) // 1000 if mx and mx.isdigit() else None,
                "load_avg": [round(x, 2) for x in os.getloadavg()],
                "mem": self._mem(), "gpu": self._gpu(), "temps_c": self._temps(),
                "disk_free_gb": round(disk.free / 2**30, 1), "procs": self._procs(),
            }
            snap["clocks_locked"] = bool(snap["cpu_mhz"] and snap["cpu_max_mhz"] and snap["cpu_mhz"] >= 0.9 * snap["cpu_max_mhz"])
            self._cache = (now, snap)
            return snap
