#!/usr/bin/env python3
"""Latency and memory of every ONNX model we run on the robot, on every onnxruntime execution provider found here.

    python3 scripts/jetson/onnx_bench.py [MODEL.onnx | NAME=MODEL.onnx ...] [--models-dir ~/g1_models]
        [--providers tensorrt,cuda,cpu] [--threads 2] [--warmup 10] [--runs 200] [--fp16] [--no-spin]
        [--background yolo11n-seg --background-hz 5 --rate-hz 20] [--out bench.json]

Without MODEL arguments it benches `yolo11n-seg.onnx` (YOLO11n-seg detector) and `minilm/model.onnx` (MiniLM sentence
embedder) from --models-dir (default ~/g1_models); a model that is not there is skipped and said so. Only onnxruntime,
numpy and the standard library are used; the execution providers (TensorRT, CUDA, CPU) that this onnxruntime build does
not have are reported and skipped, so the same command is a dry run on a PC and the real run on the Jetson.

What is measured, per model and provider (session options mirror onboard/perception/yolo_seg.py `_open_session`:
all graph optimisations, --threads intra-op threads, one inter-op thread):
  * warm-up calls (--warmup, discarded; the TensorRT provider builds its engine on the first call, which takes minutes
    the first time and is cached in ~/.cache/humanoid_arc/ort_trt afterwards), then --runs timed calls;
  * p50 / p90 / p99 / max latency of one `session.run` (ms, perf_counter), the session open time and the first call;
  * process RSS after the runs and its delta over the process before the session existed, and the system-wide drop of
    MemAvailable (/proc/meminfo). On the Jetson the CPU and GPU share one memory, so the MemAvailable drop includes
    the GPU buffers that RSS misses; other processes move it too, so read it as an estimate, and run one provider per
    invocation (--providers cuda) when you want a clean number, because a released CUDA arena may stay mapped. The memory
    columns of a --background row include the background session; take model sizes from the `alone` rows.
Inputs are synthetic but shaped as in production: YOLO 1x3x640x640 float32 in [0, 1]; text models a batch of 1 with
--tokens (default 24) int64 token ids framed by [CLS] 101 / [SEP] 102, attention mask 1, token types 0.

--background MODEL (a name or path among the models) is the compute rule's worst case: that model (YOLO) runs in a
background thread at --background-hz (default 5, capped: a slot that overruns is skipped, never queued) on the same
provider while every OTHER model is timed again, now at --rate-hz (default 20 calls/s, so the timed calls spread over
many background frames and the p99 sees the overlaps). Run it next to the SONIC loop together with
scripts/jetson/loop_jitter.py; see scripts/jetson/README.md (gate R1).

Output: a table on stdout and, with --out, the same numbers as JSON ({host, providers, args, results, skipped}).
Exit 0 when at least one measurement was made, 1 when none was, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy" / "scripts"))

import backends  # noqa: E402

PROVIDERS = {"tensorrt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
DEFAULT_MODELS = ("yolo11n-seg.onnx", "minilm/model.onnx")
IMAGE_SIZE = 640
CLS_ID, SEP_ID = 101, 102
TRT_CACHE = Path.home() / ".cache" / "humanoid_arc" / "ort_trt"


class ProviderUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- pure helpers (unit-tested)
def latency_stats(ms: Sequence[float]) -> dict[str, float | int]:
    """p50 / p90 / p99 / max / mean of latencies in milliseconds, rounded to 0.01 ms."""
    a = np.asarray(ms, dtype=np.float64)
    p50, p90, p99 = np.percentile(a, [50, 90, 99])
    return {"n": int(a.size), "p50_ms": round(float(p50), 2), "p90_ms": round(float(p90), 2),
            "p99_ms": round(float(p99), 2), "max_ms": round(float(a.max()), 2), "mean_ms": round(float(a.mean()), 2)}


def model_name(spec: str) -> tuple[str, Path]:
    """'NAME=path' -> (NAME, path); 'dir/model.onnx' -> ('dir', path); 'x/yolo.onnx' -> ('yolo', path)."""
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, Path(path).expanduser()
    p = Path(spec).expanduser()
    return (p.parent.name if p.stem == "model" and p.parent.name else p.stem), p


def make_feed(inputs, tokens: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic inputs for an onnxruntime session's `get_inputs()` list: see the module docstring for the shapes."""
    rng = np.random.default_rng(seed)
    feed: dict[str, np.ndarray] = {}
    for inp in inputs:
        shape = list(inp.shape)
        if inp.type == "tensor(float)" and len(shape) == 4:
            defaults = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
            dims = [d if isinstance(d, int) else defaults[i] for i, d in enumerate(shape)]
            feed[inp.name] = rng.random(dims, dtype=np.float32)
        elif inp.type in ("tensor(int64)", "tensor(int32)"):
            dtype = np.int64 if inp.type == "tensor(int64)" else np.int32
            dims = [d if isinstance(d, int) else (1 if i == 0 else tokens) for i, d in enumerate(shape)]
            if inp.name == "attention_mask":
                feed[inp.name] = np.ones(dims, dtype)
            elif inp.name == "token_type_ids":
                feed[inp.name] = np.zeros(dims, dtype)
            else:
                ids = rng.integers(1000, 20000, size=dims).astype(dtype)
                ids[..., 0], ids[..., -1] = CLS_ID, SEP_ID
                feed[inp.name] = ids
        else:
            raise ValueError(f"input {inp.name!r}: type {inp.type} shape {shape} has no synthetic input here")
    return feed


# ---------------------------------------------------------------- memory
def rss_mb() -> float | None:
    """Resident set of this process (MB) from /proc/self/status, None where there is no /proc."""
    return _proc_kb("/proc/self/status", "VmRSS:")


def mem_available_mb() -> float | None:
    """System MemAvailable (MB) from /proc/meminfo, None where there is no /proc."""
    return _proc_kb("/proc/meminfo", "MemAvailable:")


def _proc_kb(path: str, key: str) -> float | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(key):
                return round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _delta(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else round(after - before, 1)


# ---------------------------------------------------------------- sessions
def available_providers() -> dict[str, bool]:
    """Which of TensorRT, CUDA and CPU this onnxruntime build has."""
    import onnxruntime as ort

    have = set(ort.get_available_providers())
    return {short: full in have for short, full in PROVIDERS.items()}


def open_session(path: Path, provider: str, threads: int, fp16: bool = False, no_spin: bool = False):
    """InferenceSession on `provider` ('tensorrt' | 'cuda' | 'cpu'), refusing a silent fall back to another provider."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if no_spin:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    full = PROVIDERS[provider]
    trt_options: dict[str, Any] = {}
    if provider == "tensorrt":
        trt = backends.versions()["tensorrt"]
        if trt is not None:
            backends.require_trt_version(trt)
        TRT_CACHE.mkdir(parents=True, exist_ok=True)
        trt_options = {"trt_fp16_enable": bool(fp16), "trt_engine_cache_enable": True, "trt_engine_cache_path": str(TRT_CACHE),
                       "trt_timing_cache_enable": True, "trt_timing_cache_path": str(TRT_CACHE)}
    # operators the accelerator does not take run on the next provider, as in production
    after = {"tensorrt": ("cuda", "cpu"), "cuda": ("cpu",), "cpu": ()}[provider]
    have = ort.get_available_providers()
    chain = [full] + [PROVIDERS[p] for p in after if PROVIDERS[p] in have]
    options = [trt_options] + [{}] * (len(chain) - 1)
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=chain, provider_options=options)
    if sess.get_providers()[0] != full:
        raise ProviderUnavailable(f"{full} was requested but the session runs on {sess.get_providers()}")
    return sess


# ---------------------------------------------------------------- timing
class BackgroundLoad:
    """Runs one session in a thread at a capped rate: a slot that overruns is skipped, calls never queue up."""

    def __init__(self, session, feed: dict[str, np.ndarray], hz: float):
        self._session, self._feed, self._period = session, feed, 1.0 / hz
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="bench-background", daemon=True)
        self.latencies_ms: list[float] = []
        self.skipped_slots = 0

    def _loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self._session.run(None, self._feed)
            self.latencies_ms.append((time.perf_counter() - t0) * 1e3)
            next_t += self._period
            behind = time.monotonic() - next_t
            if behind > 0:
                self.skipped_slots += int(behind / self._period) + 1
                next_t = time.monotonic()
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    def __enter__(self) -> BackgroundLoad:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def report(self) -> dict[str, Any]:
        return {**(latency_stats(self.latencies_ms) if self.latencies_ms else {"n": 0}), "skipped_slots": self.skipped_slots}


def time_runs(session, feed: dict[str, np.ndarray], runs: int, rate_hz: float = 0.0) -> list[float]:
    """Latency in ms of `runs` calls; back to back, or one every 1/rate_hz seconds when rate_hz > 0."""
    out: list[float] = []
    next_t = time.monotonic()
    for _ in range(runs):
        if rate_hz > 0:
            next_t += 1.0 / rate_hz
            time.sleep(max(0.0, next_t - time.monotonic()))
        t0 = time.perf_counter()
        session.run(None, feed)
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def bench_model(name: str, path: Path, provider: str, a: argparse.Namespace, background: tuple[str, Path] | None = None) -> dict[str, Any]:
    """One result row: `name` timed on `provider`, alone or (with `background`) while that model runs in a thread."""
    gc.collect()
    rss0, avail0 = rss_mb(), mem_available_mb()
    row: dict[str, Any] = {"model": name, "provider": provider, "threads": a.threads,
                           "mode": "alone" if background is None else f"with {background[0]} at {a.background_hz:g} Hz"}
    t0 = time.perf_counter()
    sess = open_session(path, provider, a.threads, a.fp16, a.no_spin)
    row["open_s"] = round(time.perf_counter() - t0, 2)
    feed = make_feed(sess.get_inputs(), a.tokens)
    t0 = time.perf_counter()
    sess.run(None, feed)
    row["first_run_s"] = round(time.perf_counter() - t0, 2)
    for _ in range(a.warmup):
        sess.run(None, feed)
    if background is None:
        lat = time_runs(sess, feed, a.runs)
    else:
        bg_sess = open_session(background[1], provider, a.threads, a.fp16, a.no_spin)
        bg_feed = make_feed(bg_sess.get_inputs(), a.tokens)
        bg_sess.run(None, bg_feed)
        with BackgroundLoad(bg_sess, bg_feed, a.background_hz) as bg:
            lat = time_runs(sess, feed, a.runs, a.rate_hz)
        row["background"] = bg.report()
    row.update(latency_stats(lat))
    rss1, avail1 = rss_mb(), mem_available_mb()
    row.update(rss_mb=rss1, rss_peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
               rss_delta_mb=_delta(rss1, rss0), sys_mem_delta_mb=_delta(avail0, avail1))
    return row


# ---------------------------------------------------------------- report
def format_table(results: Sequence[dict[str, Any]]) -> str:
    head = f"{'model':<14}{'provider':<10}{'mode':<24}{'p50':>8}{'p90':>8}{'p99':>8}{'max':>8}{'rss MB':>9}{'d rss':>8}{'d sys':>8}"
    lines = [head, "-" * len(head)]
    for r in results:
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        lines.append(f"{r['model']:<14}{r['provider']:<10}{r['mode']:<24}{r['p50_ms']:>8.2f}{r['p90_ms']:>8.2f}{r['p99_ms']:>8.2f}"
                     f"{r['max_ms']:>8.2f}{f(r['rss_mb']):>9}{f(r['rss_delta_mb']):>8}{f(r['sys_mem_delta_mb']):>8}")
        if "background" in r:
            b = r["background"]
            lines.append(f"{'':<14}{'':<10}  background: {b['n']} calls, p50 {b.get('p50_ms', '-')} ms, p99 {b.get('p99_ms', '-')} ms, "
                         f"{b['skipped_slots']} slots skipped")
    lines.append("latencies in ms; d rss = process RSS growth, d sys = system MemAvailable drop (MB)")
    return "\n".join(lines)


def resolve_models(a: argparse.Namespace) -> tuple[list[tuple[str, Path]], list[str]]:
    specs = a.models or [str(Path(a.models_dir).expanduser() / m) for m in DEFAULT_MODELS]
    found, notes = [], []
    for spec in specs:
        name, path = model_name(spec)
        if path.is_file():
            found.append((name, path))
        else:
            notes.append(f"model {name}: {path} not found, skipped")
    return found, notes


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help="MODEL.onnx or NAME=MODEL.onnx (default: the two models in --models-dir)")
    ap.add_argument("--models-dir", default="~/g1_models")
    ap.add_argument("--providers", default="tensorrt,cuda,cpu", help="comma list of tensorrt, cuda, cpu; absent ones are reported and skipped")
    ap.add_argument("--threads", type=int, default=2, help="onnxruntime intra-op threads (yolo_seg uses 2)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--tokens", type=int, default=24, help="tokens per sentence for text models (16-32 is realistic)")
    ap.add_argument("--fp16", action="store_true", help="TensorRT provider: FP16 engines")
    ap.add_argument("--no-spin", action="store_true", help="session.intra_op.allow_spinning=0 (fewer busy CPU cores next to SONIC)")
    ap.add_argument("--background", help="name or path of the model to run in a background thread while timing the others")
    ap.add_argument("--background-hz", type=float, default=5.0)
    ap.add_argument("--rate-hz", type=float, default=20.0, help="call rate of the timed models in --background mode")
    ap.add_argument("--out", help="write the JSON report here")
    a = ap.parse_args(argv)
    if min(a.threads, a.warmup, a.runs, a.tokens) < 1 or min(a.background_hz, a.rate_hz) <= 0:
        ap.error("--threads, --warmup, --runs, --tokens, --background-hz and --rate-hz must be positive")
    wanted = [p.strip() for p in a.providers.split(",") if p.strip()]
    if not wanted or any(p not in PROVIDERS for p in wanted):
        ap.error(f"--providers: choose from {', '.join(PROVIDERS)}")
    try:
        have = available_providers()
    except ImportError:
        print("error: onnxruntime is not installed in this Python", file=sys.stderr)
        return 2
    models, skipped = resolve_models(a)
    background = None
    if a.background:
        bname, bpath = model_name(a.background)
        background = next(((n, p) for n, p in models if n == bname or p == bpath), None)
        if background is None:
            ap.error(f"--background {a.background}: not among the models to bench")

    print("providers in this onnxruntime build: " + ", ".join(f"{p}={'yes' if have[p] else 'NO'}" for p in PROVIDERS))
    results: list[dict[str, Any]] = []
    for provider in wanted:
        if not have[provider]:
            skipped.append(f"provider {provider}: not in this onnxruntime build, skipped")
            continue
        for name, path in models:
            jobs = [(name, path, None)] + ([(name, path, background)] if background and (name, path) != background else [])
            for mname, mpath, bg in jobs:
                try:
                    results.append(bench_model(mname, mpath, provider, a, bg))
                except Exception as e:  # noqa: BLE001 - one failing model or provider must not hide the other numbers
                    skipped.append(f"{mname} on {provider}{'' if bg is None else ' with background'}: {type(e).__name__}: {str(e)[:200]}")
    for note in skipped:
        print(f"skipped: {note}")
    if results:
        print(format_table(results))
    report = {"host": backends.host_facts(), "providers": have, "args": vars(a), "results": results, "skipped": skipped}
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {a.out}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
