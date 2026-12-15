"""Decoupled demo video, the pure parts (numpy only, no Isaac): the state log, its interpolation, the frame grid and the panel stream.

A supervised session is recorded WITHOUT rendering its main view: the physics process logs the robot, the UI process logs the scene's movable
objects and door angles and the panel column; `scripts/isaac/replay_render.py` renders the video later, at an exact grid of simulation time.

Layout of `<run>/replay/` (all times are the PHYSICS process's simulation time, s):

    robot.json, robot.NNNNNN.npy     track "robot": rows (t, x y z, qw qx qy qz, joint positions...)   physics process, 100 Hz
    scene.json, scene.NNNNNN.npy     track "scene": rows (t, per movable object: x y z qw qx qy qz, per door: hinge angle)   UI process, 50 Hz
    panels.mp4, panels.t             the composed panel column (H.264, constant frame rate); line i of panels.t = time stamp of frame i
    meta.json                        scene folder, panel size, log rates (written by the UI process)

Contracts:
  * `TrackWriter.append(t, vec)` only copies into a preallocated block (no allocation, no I/O): a full block is handed to a writer thread, which
    writes `name.NNNNNN.npy` through a temporary file and a rename, so a process killed in mid-run leaves readable chunks (at most one block lost).
  * `Track.at(t)` interpolates between the two logged rows around `t`: linear for everything, SLERP for the quaternion blocks named in the
    track's meta (`quat`: start columns, within the row after t); outside the logged range it holds the first / last row; a gap of more than
    `max_gap_s` between rows is not interpolated (the earlier row is held: a pause or restart is not a motion).
  * `frame_times(t0, t1, fps)`: the video's grid, frame k at t0 + k / fps, k = 0 .. floor((t1 - t0) * fps).
  * `PanelIndex.at(t)`: the newest panel frame stamped <= t (the last one is held; before the first stamp the first frame).
"""

from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

REPLAY_DIR = "replay"


# ------------------------------------------------------------------------------------------------------------ interpolation
def slerp(q0, q1, f: float):
    """Spherical interpolation of unit quaternions along the shorter arc (any component order); nlerp where they almost coincide."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + f * (q1 - q0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    return (math.sin((1.0 - f) * th) * q0 + math.sin(f * th) * q1) / s


def interp_row(t_arr: np.ndarray, rows: np.ndarray, t: float, quat_cols: tuple = (), max_gap_s: float = 0.25) -> np.ndarray:
    """The row of `rows` (sorted by `t_arr`) at time `t`: linear, slerp for the 4-column blocks starting at `quat_cols`; held outside the range
    and across a gap longer than `max_gap_s`."""
    n = len(t_arr)
    if n == 0:
        raise ValueError("empty track")
    if t <= t_arr[0] or n == 1:
        return rows[0].copy()
    if t >= t_arr[-1]:
        return rows[-1].copy()
    k = int(np.searchsorted(t_arr, t, side="right"))
    t0, t1 = t_arr[k - 1], t_arr[k]
    if t1 - t0 > max_gap_s:
        return rows[k - 1].copy()
    f = (t - t0) / (t1 - t0)
    a, b = rows[k - 1], rows[k]
    out = a + f * (b - a)
    for c in quat_cols:
        out[c:c + 4] = slerp(a[c:c + 4], b[c:c + 4], f)
    return out


def frame_times(t0: float, t1: float, fps: float) -> np.ndarray:
    """The video grid: frame k at t0 + k / fps for k = 0 .. floor((t1 - t0) * fps)."""
    n = int(math.floor((t1 - t0) * fps + 1e-9)) + 1
    return t0 + np.arange(max(n, 0)) / float(fps)


class PanelIndex:
    """Which panel frame is shown at video time t: the newest with stamp <= t, held; the first one before the first stamp."""

    def __init__(self, stamps):
        self.t = np.asarray(stamps, float)

    def __len__(self) -> int:
        return len(self.t)

    def at(self, t: float) -> int:
        if not len(self.t):
            return -1
        return max(0, int(np.searchsorted(self.t, t + 1e-9, side="right")) - 1)


# ------------------------------------------------------------------------------------------------------------ the tracks
class TrackWriter:
    """Append-only log of fixed-width float64 rows (`width` columns including the time), written in blocks by a thread. `meta` goes to `name.json` at once (and is rewritten at close)."""

    def __init__(self, folder, name: str, width: int, meta: dict | None = None, block_rows: int = 2048):
        self.dir, self.name, self.width, self.block_rows = Path(folder), name, int(width), int(block_rows)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta or {}, width=self.width)
        (self.dir / f"{name}.json").write_text(json.dumps(self.meta))
        self._buf = np.empty((self.block_rows, self.width))
        self._n = 0
        self._chunk = 0
        self.rows = 0
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def append(self, t: float, vec) -> None:
        b = self._buf
        b[self._n, 0] = t
        b[self._n, 1:] = vec
        self._n += 1
        self.rows += 1
        if self._n == self.block_rows:
            self._flush()

    def _flush(self) -> None:
        if self._n:
            self._q.put((self._chunk, self._buf[:self._n].copy() if self._n < self.block_rows else self._buf))
            self._chunk += 1
            self._buf = np.empty((self.block_rows, self.width))
            self._n = 0

    def _writer(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            k, a = item
            tmp = self.dir / f"{self.name}.{k:06d}.tmp.npy"
            np.save(tmp, a)
            tmp.rename(self.dir / f"{self.name}.{k:06d}.npy")

    def close(self, extra_meta: dict | None = None) -> int:
        self._flush()
        self._q.put(None)
        self._thread.join(timeout=60)
        if extra_meta:
            self.meta.update(extra_meta)
            (self.dir / f"{self.name}.json").write_text(json.dumps(self.meta))
        return self.rows


class Track:
    """A logged track loaded from `folder`: `t`, `rows` (without the time column), the meta; `at(t)` interpolates."""

    def __init__(self, t: np.ndarray, rows: np.ndarray, meta: dict):
        order = np.argsort(t, kind="stable")
        self.t, self.rows, self.meta = t[order], rows[order], meta
        self.quat_cols = tuple(int(c) for c in meta.get("quat", ()))
        self.max_gap_s = float(meta.get("max_gap_s", 0.25))

    @classmethod
    def load(cls, folder, name: str) -> "Track":
        folder = Path(folder)
        meta = json.loads((folder / f"{name}.json").read_text())
        files = sorted(p for p in folder.glob(f"{name}.[0-9]*.npy") if ".tmp." not in p.name)
        if not files:
            raise FileNotFoundError(f"no rows of track {name!r} in {folder}")
        a = np.concatenate([np.load(p) for p in files])
        return cls(a[:, 0], a[:, 1:], meta)

    def __len__(self) -> int:
        return len(self.t)

    def at(self, t: float) -> np.ndarray:
        return interp_row(self.t, self.rows, t, self.quat_cols, self.max_gap_s)


# ------------------------------------------------------------------------------------------------------------ the panel stream
def panel_ffmpeg_command(path, width: int, height: int, fps: int, crf: int = 14, ffmpeg: str = "ffmpeg") -> list[str]:
    """raw rgb24 on stdin -> H.264 yuv420p at constant frame rate `fps` (the panel frames come at the sensor rate; their stamps are in the sidecar)."""
    return [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", "2", "-pix_fmt", "yuv420p", str(path)]


class PanelWriter:
    """Panel columns -> `panels.mp4` + `panels.t` (one stamp per line, flushed per frame). Frame bytes go to ffmpeg through a bounded queue
    and a writer thread; `put` blocks only if the encoder is more than `queue_frames` behind."""

    def __init__(self, folder, width: int, height: int, fps: int = 10, queue_frames: int = 16, ffmpeg: str = "ffmpeg"):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps
        self._stamps = open(self.dir / "panels.t", "w", buffering=1)
        self._ff = subprocess.Popen(panel_ffmpeg_command(self.dir / "panels.mp4", width, height, fps, ffmpeg=ffmpeg), stdin=subprocess.PIPE,
                                    stderr=subprocess.PIPE, bufsize=0)
        self._q: queue.Queue = queue.Queue(maxsize=queue_frames)
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()
        self.n = 0

    def _writer(self) -> None:
        while True:
            b = self._q.get()
            if b is None:
                return
            try:
                self._ff.stdin.write(b)
            except (BrokenPipeError, ValueError, OSError):
                return

    def put(self, t: float, column: np.ndarray) -> None:
        if column.shape != (self.height, self.width, 3):
            raise ValueError(f"panel column {column.shape} is not {(self.height, self.width, 3)}")
        self._stamps.write(f"{t:.4f}\n")
        self._q.put(np.ascontiguousarray(column, np.uint8).tobytes())
        self.n += 1

    def close(self) -> int:
        self._q.put(None)
        self._thread.join(timeout=60)
        try:
            self._ff.stdin.close()
        except OSError:
            pass
        try:
            self._ff.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self._ff.kill()
        err = (self._ff.stderr.read() or b"").decode(errors="replace").strip()
        self._ff.stderr.close()
        self._stamps.close()
        if err or self._ff.returncode:
            print(f"[replay] panel ffmpeg rc={self._ff.returncode} {err[:300]}", flush=True)
        return self.n


class PanelReader:
    """The panel stream decoded in order: `frame_at(t)` returns the column for video time t (non-decreasing t: the decoder only moves forward)."""

    def __init__(self, folder, width: int, height: int, ffmpeg: str = "ffmpeg"):
        d = Path(folder)
        txt = (d / "panels.t").read_text().split()
        n_video = self._count(d / "panels.mp4", ffmpeg)
        self.index = PanelIndex([float(s) for s in txt][:n_video] if n_video else [float(s) for s in txt])
        self.shape = (height, width, 3)
        self._size = height * width * 3
        self._ff = subprocess.Popen([ffmpeg, "-loglevel", "error", "-i", str(d / "panels.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                    stdout=subprocess.PIPE, bufsize=self._size * 4)
        self._k = -1
        self._img: np.ndarray | None = None

    @staticmethod
    def _count(path, ffmpeg: str) -> int:
        probe = ffmpeg.replace("ffmpeg", "ffprobe")
        try:
            out = subprocess.run([probe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                                  "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=120).stdout.strip()
            return int(out)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return 0

    def frame_at(self, t: float) -> np.ndarray:
        k = self.index.at(t)
        while self._k < k:
            b = self._ff.stdout.read(self._size)
            if len(b) < self._size:                                  # the stream ended early (a killed session): hold the last frame
                break
            self._img, self._k = np.frombuffer(b, np.uint8).reshape(self.shape), self._k + 1
        if self._img is None:
            return np.zeros(self.shape, np.uint8)
        return self._img

    def close(self) -> None:
        self._ff.kill()
        self._ff.wait()
        self._ff.stdout.close()
