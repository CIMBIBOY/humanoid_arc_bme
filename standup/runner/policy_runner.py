#!/usr/bin/env python3
"""The RL-policy (ONNX) controller of the get-up runner, restored as its own module.

getup_runner.py (the shipped engine) has no policy of its own: its safety state machine takes the controller from a subclass
(getup_scripted.py). Before the get-up engine cleanup the same file also loaded an ONNX policy; that path lives here now and is
used ONLY through this module, so the shipped runner stays byte-identical:

    policy_runner.py check   --layout L.yaml                                  # parse the layout, load the policy, time inference; no robot
    policy_runner.py dry-run --layout L.yaml --iface eth0 [--seconds 20]      # robot: READ ONLY
    policy_runner.py replay  --layout L.yaml --replay ls.npz [--keys 3.0:x]   # no robot: open-loop replay of a recorded lowstate file
    policy_runner.py run     --layout L.yaml --iface eth0 --allow-lowcmd      # robot: COMMANDS the motors (typed confirmation)
    (record and summary are getup_runner.py's)

A policy layout is a getup_runner layout plus the keys `policy` (ONNX path, relative to the layout file), `onnx_input` and
`policy_sha256` (`run`, except --ramp-only, refuses a layout without the hash and any other policy file). The policy path was
never run on a robot.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import getup_runner as g  # noqa: E402

LayoutError = g.LayoutError
_POLICY_KEYS = ("policy", "onnx_input", "policy_sha256")


@dataclasses.dataclass
class PolicyLayout(g.Layout):
    """getup_runner.Layout plus the ONNX policy's keys."""
    policy_path: Path | None = None
    onnx_input: str | None = None
    policy_sha256: str | None = None


def layout_from_dict(d: dict, base_dir: Path | None = None) -> PolicyLayout:
    if not isinstance(d, dict):
        raise LayoutError("layout must be a mapping")
    base = g.layout_from_dict({k: v for k, v in d.items() if k not in _POLICY_KEYS})
    pol = d.get("policy")
    ppath = None
    if pol:
        ppath = Path(pol)
        if not ppath.is_absolute() and base_dir is not None:
            ppath = base_dir / ppath
    sha = str(d["policy_sha256"]).lower() if d.get("policy_sha256") else None
    return PolicyLayout(**{f.name: getattr(base, f.name) for f in dataclasses.fields(g.Layout)},
                        policy_path=ppath, onnx_input=d.get("onnx_input"), policy_sha256=sha)


def load_layout(path) -> PolicyLayout:
    p = Path(path)
    with open(p) as f:
        d = yaml.safe_load(f)
    return layout_from_dict(d, p.parent)


# ----------------------------------------------------------------------------------------------------------- policy
class OnnxPolicy:
    def __init__(self, path, obs_dim: int, n_act: int, input_name: str | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        ins = self.sess.get_inputs()
        if input_name is None:
            if len(ins) != 1:
                raise LayoutError(f"ONNX has {len(ins)} inputs {[i.name for i in ins]}: set onnx_input in the layout")
            input_name = ins[0].name
        self.inp = input_name
        shp = [i.shape for i in ins if i.name == input_name]
        if not shp:
            raise LayoutError(f"ONNX has no input {input_name}")
        if isinstance(shp[0][-1], int) and shp[0][-1] != obs_dim:
            raise LayoutError(f"ONNX input width {shp[0][-1]} != layout obs dim {obs_dim}")
        self.n_act = n_act
        a = self(np.zeros(obs_dim, np.float32))
        if a.shape != (n_act,):
            raise LayoutError(f"ONNX output {a.shape} != ({n_act},)")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.sess.run(None, {self.inp: obs.reshape(1, -1).astype(np.float32)})[0]
        return np.asarray(out, float).reshape(-1)


def time_policy(policy, obs_dim: int, n: int = 200) -> dict:
    x = np.zeros(obs_dim, np.float32)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        policy(x)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"median_ms": float(np.median(ts)), "p99_ms": float(np.percentile(ts, 99)), "max_ms": float(ts.max())}


def policy_clearance(path) -> dict:
    """sha256 of the ONNX and whether it may go on the robot as far as its exporter's <stem>_meta.json says. A missing, unreadable
    or non-object meta file, a truthy 'provisional' key, or the words provisional / not robust / do not use in its notes all count
    as provisional."""
    import hashlib
    p = Path(path)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    meta = p.with_name(p.stem + "_meta.json")
    if not meta.exists():
        return {"sha256": sha, "provisional": True, "note": f"no {meta.name} next to the policy"}
    try:
        m = json.loads(meta.read_text())
    except (OSError, ValueError):
        return {"sha256": sha, "provisional": True, "note": f"{meta.name} unreadable"}
    if not isinstance(m, dict):
        return {"sha256": sha, "provisional": True, "note": f"{meta.name} is not a JSON object"}
    note = " ".join(str(m.get(k, "")) for k in ("checkpoint_note", "status", "note")).strip()
    low = note.lower()
    provisional = bool(m.get("provisional")) or any(w in low for w in ("provisional", "not robust", "do not use"))
    return {"sha256": sha, "provisional": provisional, "note": note}


def policy_refusal(lay: PolicyLayout) -> str | None:
    """Why `run` (other than --ramp-only) must not use this policy, or None: its meta file must not mark it provisional, and the
    layout must pin its sha256."""
    cl = policy_clearance(lay.policy_path)
    print(f"policy sha256 {cl['sha256']}" + (f"; meta: {cl['note']}" if cl["note"] else ""))
    if cl["provisional"]:
        return (f"this policy is not cleared by its exporter ({cl['note'] or 'marked provisional'}): it failed or has not "
                "passed the sim-to-sim / hand-over checks; only --ramp-only may run with it")
    if not lay.policy_sha256:
        return "the layout has no policy_sha256: write the hash of the cleared policy into it"
    if cl["sha256"] != lay.policy_sha256:
        return f"the policy file's sha256 is not the one the layout pins ({lay.policy_sha256})"
    return None


def _load_policy(lay: PolicyLayout):
    if lay.policy_path is None:
        raise LayoutError("layout has no policy")
    pol = OnnxPolicy(lay.policy_path, lay.obs_dim(), lay.n_act, lay.onnx_input)
    tm = time_policy(pol, lay.obs_dim())
    print(f"policy {lay.policy_path}: obs {lay.obs_dim()}, actions {lay.n_act}, inference median {tm['median_ms']:.2f} ms, "
          f"p99 {tm['p99_ms']:.2f} ms")
    if tm["p99_ms"] > 0.3 * lay.dt * 1e3:
        raise LayoutError(f"inference p99 {tm['p99_ms']:.2f} ms > 30% of the {lay.dt * 1e3:.0f} ms tick")
    return pol


def main(argv=None) -> int:
    """The shipped runner's CLI with the ONNX controller; policy layouts load through this module's load_layout (the shipped
    load_layout is swapped only for the duration of this call)."""
    saved = g.load_layout
    g.load_layout = load_layout
    try:
        return g.main(argv, runner_cls=g.Runner, policy_loader=_load_policy, refusal=policy_refusal,
                      banner="Get-up runner, ONNX policy controller")
    finally:
        g.load_layout = saved


if __name__ == "__main__":
    sys.exit(main())
