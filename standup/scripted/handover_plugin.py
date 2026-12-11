"""The scripted get-up (player_core.Player + a trajectory npz) as a handover/handover_sim.py plug-in.
Uses only obs (q, dq, quat, gyro), like on the robot. Trajectory: env SCRIPTED_TRAJ (default traj/getup_v9.npz, the pinned plan).
    handover_sim.py ... --getup /var/lib/sim-cache/work/standup_overnight/scripted/handover_plugin.py:make
Optional env SCRIPTED_LOG=path.npz: per-step log (t, q, dq, quat, q_cmd, row, tilt, retries), written at every abort
and every 5 s."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from player_core import Player, load_traj  # noqa: E402


_PADS_DONE = False


def _isaac_hand_pads(mu):
    """SIMULATOR-ONLY test condition (the 'pads' case of README): bind a physics material with friction mu and combine
    mode max to every collider whose path contains 'hand' or 'wrist'. Also prints the scene's physics materials."""
    global _PADS_DONE
    if _PADS_DONE:
        return
    _PADS_DONE = True
    import omni.usd
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            m = UsdPhysics.MaterialAPI(prim)
            print("[scripted] scene material", prim.GetPath(), "static", m.GetStaticFrictionAttr().Get(),
                  "dynamic", m.GetDynamicFrictionAttr().Get(), flush=True)
    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/ScriptedHandPads"))
    mp = mat.GetPrim()
    api = UsdPhysics.MaterialAPI.Apply(mp)
    api.CreateStaticFrictionAttr(mu)
    api.CreateDynamicFrictionAttr(mu)
    api.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mp).CreateFrictionCombineModeAttr().Set("max")
    n = 0
    for prim in stage.Traverse():
        ps = str(prim.GetPath()).lower()
        if prim.HasAPI(UsdPhysics.CollisionAPI) and ("hand" in ps or "wrist" in ps):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            n += 1
    print(f"[scripted] hand pads: friction {mu} (combine max) bound to {n} hand/wrist colliders", flush=True)


class ScriptedGetUp:
    def __init__(self, api):
        self.api = api
        # SCRIPTED_TRAJ_LIST=a.npz,b.npz,...: trial k plays entry k (cycled) - many variants in one Kit process
        lst = [x for x in os.environ.get("SCRIPTED_TRAJ_LIST", "").split(",") if x]
        k_next = getattr(ScriptedGetUp, "n_made", -1) + 1
        path = lst[k_next % len(lst)] if lst else os.environ.get("SCRIPTED_TRAJ", os.path.join(HERE, "traj/getup_v9.npz"))
        print(f"[scripted] trial {k_next}: {path}", flush=True)
        self.tele = None                     # entry "file.npz@row@pitch": start placed in the plan's pose at `row`
        if "@" in path:
            path, r, pch = path.split("@")
            self.tele = (int(r), float(pch))
        elif os.environ.get("SCRIPTED_TELEPORT_ROW"):
            self.tele = (int(os.environ["SCRIPTED_TELEPORT_ROW"]), float(os.environ.get("SCRIPTED_TELEPORT_PITCH", "0.44")))
        self.tr = load_traj(path)
        self.pl = Player(self.tr)
        if os.environ.get("SCRIPTED_NO_RETRY"):
            self.pl.retry_max = 0
        self.started = False
        self.aborted = None
        if not getattr(ScriptedGetUp, "limits_printed", False) and hasattr(api, "joint_limits"):
            ScriptedGetUp.limits_printed = True
            from player_core import JOINT_RANGE
            lim = np.asarray(api.joint_limits())
            diff = np.abs(lim - JOINT_RANGE).max(axis=1)
            print("[scripted] simulator joint limits differing from the player's table by > 0.02 rad:",
                  {j: (np.round(lim[j], 3).tolist(), JOINT_RANGE[j].tolist()) for j in np.where(diff > 0.02)[0]}, flush=True)
        if os.environ.get("SCRIPTED_ISAAC_HAND_MU"):
            _isaac_hand_pads(float(os.environ["SCRIPTED_ISAAC_HAND_MU"]))
        ScriptedGetUp.n_made = getattr(ScriptedGetUp, "n_made", -1) + 1
        lp = os.environ.get("SCRIPTED_LOG")
        self.log_path = lp.replace(".npz", f"_k{ScriptedGetUp.n_made}.npz") if lp else None
        _fa = os.environ.get("SCRIPTED_FORCE_ABORT_LIST", "").split(",")
        _e = _fa[ScriptedGetUp.n_made].strip() if ScriptedGetUp.n_made < len(_fa) else ""
        self.force_abort = float(_e) if _e else None
        self.L = {k: [] for k in ("t", "q", "dq", "quat", "q_cmd", "row", "tilt", "retries")}
        self.last_save = 0.0

    def _log(self, t, obs, c):
        if not self.log_path:
            return
        for k, v in (("t", t), ("q", obs["q"]), ("dq", obs["dq"]), ("quat", obs["quat"]), ("q_cmd", c["q"]),
                     ("row", c.get("row", -1)), ("tilt", c.get("tilt", -1.0)), ("retries", c.get("retries", 0))):
            self.L[k].append(np.asarray(v, float))
        if c.get("abort") or t - self.last_save > 5.0:
            self.last_save = t
            np.savez(self.log_path, **{k: np.array(v) for k, v in self.L.items()})

    def step(self, obs):
        t = float(obs["t"])
        if not self.started:
            row, pch = self.tele if self.tele else (0, 0.0)
            if row > 0:   # SIMULATOR-ONLY test: place the robot in the plan's pose at `row` (feet on the floor) and play from there
                qr = np.asarray(self.tr["q_ref"][row], float)
                self.api.teleport_standing(qr, pch)
                self.pl.start(qr, t - row * float(self.tr["dt"]))
                print(f"[scripted] teleported to plan row {row}", flush=True)
            else:
                self.pl.start(np.asarray(obs["q"], float), t)
            self.started = True
            self.t_start = t
        if self.force_abort is not None and not self.aborted and t - self.t_start >= self.force_abort:
            self.aborted = f"forced test abort at {self.force_abort} s"   # SCRIPTED_FORCE_ABORT_LIST: runner stop table, lying/rising -> DAMP
            print("SCRIPTED GET-UP ABORT:", self.aborted, flush=True)
            self._log(t, obs, {"q": obs["q"], "abort": self.aborted})
        if self.aborted:  # damping (kp 0, kd 8), like the runner's e-stop
            return {"q": np.asarray(obs["q"], float), "kp": np.zeros(29), "kd": np.full(29, 8.0)}
        c = self.pl.step(t, np.asarray(obs["q"], float), np.asarray(obs["dq"], float), np.asarray(obs["quat"], float),
                         np.asarray(obs["gyro"], float))
        self._log(t, obs, c)
        if c["abort"]:
            self.aborted = c["abort"]
            print("SCRIPTED GET-UP ABORT:", c["abort"], flush=True)
            return {"q": np.asarray(obs["q"], float), "kp": np.zeros(29), "kd": np.full(29, 8.0)}
        return {"q": c["q"], "kp": c["kp"], "kd": c["kd"]}

    def handover(self):
        pass


def make(api):
    return ScriptedGetUp(api)
