"""Hand-over harness: lying robot -> a get-up controller (pluggable) -> 'get-up finished' check -> SONIC deploy takes over -> stand 10 s.
Physics only (Isaac), the REAL deploy, no root hold by the harness at any time (a get-up stand-in may hold the root itself, see below).

Order per trial (PROTOCOL.md section 1):
  1. Robot placed lying on its back (joints zero). The deploy is started with SONIC_START_GATE_FILE (patched copy): it loads its models
     and waits, sending nothing. Until the get-up runs the motors get no command (simulator: passive damping).
  2. The get-up controller runs at 50 Hz: `step(obs) -> dict(q, dq, kp, kd, tau)` (29 motors, unitree motor order) or None.
     obs = {"t", "q", "dq", "quat" (w,x,y,z), "gyro", "accel"} = what rt/lowstate carries on the robot.
  3. FinishedCheck (handover_common.THRESH, robot-measurable signals only) must hold for hold_s; timeout -> FAIL "getup_timeout".
  4. Hand-over: the get-up controller's commands stop, the gate file is touched, the deploy's INIT ramp (SONIC_STANDING_START_RAMP_S)
     starts; the start message is sent at once and re-sent at 10 Hz for 1 s; planner IDLE (stand in place) at 20 Hz for --stand s.
     Abort check during the hand-over: tilt > --abort-tilt deg -> recorded as ABORT (the harness only records it; see PROTOCOL.md 4).
  5. PASS = no fall (truth pelvis z >= 0.6 m and tilt <= 20 deg) from the hand-over to the end AND final tilt <= 10 deg.

Plug-in: --getup module.py:factory; factory(api) returns an object with `step(obs)` and optional `handover()` (called at step 4).
`api` gives the simulator-only helpers a stand-in may need: api.teleport_standing(q), api.pin(on), api.dt. A learned get-up
policy should use only obs and return commands. Default: getup_teleport.py:make (teleport to SONIC's default stance, root pinned
until the deploy's first command = an ideal get-up controller that balances perfectly).

    handover_sim.py --scene S --deploy-dir D --deploy-ld L --out result.json [--getup FILE:FACTORY] [--n 3] [--ramp 0.5] [--stand 10]
"""

from __future__ import annotations
# scripted/handover_runner.py: copy of handover_rand.py in which the ROBOT-SIDE RUNNER (runner/getup_scripted.py ScriptedRunner on
# runner/getup_runner.py, unchanged, with runner/sonic_start.py ZMQ start sender) drives rt/lowcmd: runner gate, finished check,
# take-back logic and ZMQ start replace the harness's own gate and start messages. The harness only simulates and scores.
# handover_rand.py: COPY of handover/handover_sim.py (unchanged original) + per-trial randomisation (env RAND_SEED,
# RAND_LOWFRIC_FIRST): scene friction 0.4-1.2, torso mass -1..+3 kg, get-up PD gains x0.8-1.2, start yaw/pitch/roll and
# joint offsets +-0.15 (as the MuJoCo randomiser), a private SONIC debug port (--zmq-out-port), and a per-trial
# real-time factor (rt_trial).

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "standup/handover"
ap = argparse.ArgumentParser()
for a in ("--scene", "--deploy-dir", "--deploy-ld", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--getup", default=str(HERE / "getup_teleport.py") + ":make")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--pose", default="back", choices=["back", "front"], help="lying on the back (face up) or the front (face down)")
ap.add_argument("--settle-lying", type=float, default=1.0, help="seconds lying (no command) before the deploy is started")
ap.add_argument("--ramp", type=float, default=0.5, help="SONIC_STANDING_START_RAMP_S for the patched deploy (0 = stock ramp)")
ap.add_argument("--no-gate", action="store_true", help="stock start: no SONIC_START_GATE_FILE (the deploy starts after the get-up has finished)")
ap.add_argument("--stand", type=float, default=10.0)
ap.add_argument("--getup-timeout", type=float, default=60.0)
ap.add_argument("--abort-tilt", type=float, default=20.0)
ap.add_argument("--warmup-s", type=float, default=150.0, help="wall seconds of warm-up before trial 0")
ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up deploy start (the first deploy start in a process ran the simulation at 0.15-0.3 real time)")
ap.add_argument("--effort-limits", action="store_true", help="enforce the G1 motor torque limits (URDF / MuJoCo actuatorfrcrange, policy/standup/robot_params.EFFORT) on the 29 motors")
ap.add_argument("--check-override", default="", help='JSON merged into handover_common.THRESH, e.g. {"leg_err_max": 99} = no leg-error condition')
ap.add_argument("--match-policy", action="store_true", help="make the simulated robot match the get-up policy's training env (policy/standup/env_cfg.py): USD Physics variant 'PhysX' (44 collision links instead of 24), deploy armature, self-collisions on, solver velocity iterations 1, URDF effort limits, soft hand PD (2 / 0.1)")
ap.add_argument("--dc-motor", action="store_true", help="while the get-up commands the motors: explicit PD + Isaac Lab DCMotor torque-speed box (policy/standup/env_cfg.py groups), computed every physics step, instead of the PhysX implicit drive")
ap.add_argument("--gap-ms", type=float, default=0.0, help="silence between the get-up's last command and the gate opening")
args = ap.parse_args()

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("handover_sim", lidar=False)
X0, Y0 = 4.4, 1.2
R2 = math.sqrt(0.5)


def load_factory(spec: str):
    path, fn = spec.rsplit(":", 1)
    m = importlib.util.spec_from_file_location("getup_plugin", path)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    return getattr(mod, fn)


def Usd_range(stage, path):
    from pxr import Usd
    return Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())


def main() -> dict:
    import numpy as np

    import handover_common as HC
    from humanoid_arc_bme.isaac.lowlevel import LowCmd
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.runtime.groot_controller import MODE_IDLE, build_command_message, build_planner_message

    def _variant_hook(b):
        import omni.usd
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(b.robot.prim_path)
        vs = prim.GetVariantSets().GetVariantSet("Physics")
        print("[handover] Physics variant before:", vs.GetVariantSelection(), flush=True)
        vs.SetVariantSelection("PhysX")
        print("[handover] Physics variant now:", vs.GetVariantSelection(), flush=True)

    bench = Bench(args.scene, "/tmp/handover_sim_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=_variant_hook if args.match_policy else None)
    sim, robot, deploy, link = bench.sim, bench.robot, bench.deploy, bench.link
    art = robot.art
    try:
        _me = np.asarray(art.get_max_efforts())[0][robot.i_motor]
        print("[handover] motor max efforts in the asset (N m):", np.round(_me, 1).tolist(), flush=True)
    except Exception as e:  # noqa: BLE001
        print("[handover] get_max_efforts failed:", e, flush=True)
    if args.match_policy:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standup/policy"))
        from standup import robot_params as _RP
        n_dof = len(robot.dof_names)
        arm = np.asarray(art.get_armatures())[0].copy()
        arm[robot.i_motor] = np.asarray(_RP.ARMATURE, float)
        art.set_armatures(arm[None])
        art.set_enabled_self_collisions(np.array([True]))
        art.set_solver_velocity_iteration_counts(np.array([1]))
        robot._hand_gains = (np.full(len(np.concatenate(robot.i_hand)), 2.0), np.full(len(np.concatenate(robot.i_hand)), 0.1))
        robot._gains = None
        _me = np.asarray(art.get_max_efforts())[0].copy()
        _me[robot.i_motor] = np.asarray(_RP.EFFORT, float)
        _me[np.concatenate(robot.i_hand)] = 1.0
        art.set_max_efforts(_me[None])
        from pxr import UsdPhysics
        import omni.usd
        _stage = omni.usd.get_context().get_stage()
        _ncol = sum(1 for q in Usd_range(_stage, robot.prim_path) if q.HasAPI(UsdPhysics.CollisionAPI))
        print("[handover] match-policy: armature", np.round(np.asarray(art.get_armatures())[0][robot.i_motor], 4).tolist(),
              "self-collisions on, vel iters 1, efforts", np.round(np.asarray(art.get_max_efforts())[0][robot.i_motor], 0).tolist(),
              "collision prims under robot", _ncol, flush=True)
    if args.effort_limits:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standup/policy"))
        from standup import robot_params as _RP
        _all = np.asarray(art.get_max_efforts())[0].copy()
        _all[robot.i_motor] = np.asarray(_RP.EFFORT, float)
        art.set_max_efforts(_all[None])
        print("[handover] effort limits set:", np.round(np.asarray(art.get_max_efforts())[0][robot.i_motor], 1).tolist(), flush=True)
    factory = load_factory(args.getup)
    # ---- randomisation setup (handover_rand.py only) ----
    import subprocess as _sp, socket as _so
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade
    import omni.usd
    _stage = omni.usd.get_context().get_stage()
    def _free_port():
        for p in range(int(os.environ.get("RAND_PORT0", "5671")), 5999):
            with _so.socket() as s_:
                try:
                    s_.bind(("0.0.0.0", p)); return p
                except OSError:
                    continue
    _orig_popen = _sp.Popen
    class _Popen(_orig_popen):
        def __init__(self, argv, *a, **kw):
            if isinstance(argv, list) and argv and str(argv[0]).endswith("g1_deploy_onnx_ref"):
                p = _free_port(); argv = list(argv) + ["--zmq-out-port", str(p)]
                print("[rand] deploy debug port", p, flush=True)
            super().__init__(argv, *a, **kw)
    _sp.Popen = _Popen
    _mat = UsdShade.Material.Define(_stage, Sdf.Path("/World/RandFloorMat"))
    _mapi = UsdPhysics.MaterialAPI.Apply(_mat.GetPrim())
    _mapi.CreateStaticFrictionAttr(1.0); _mapi.CreateDynamicFrictionAttr(1.0); _mapi.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(_mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    _nb = 0
    for _p in _stage.Traverse():
        if _p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(_p).Bind(_mat, UsdShade.Tokens.strongerThanDescendants, "physics"); _nb += 1
    print("[rand] friction material (combine min) bound to", _nb, "colliders (robot + scene)", flush=True)
    _bn = list(getattr(art, "body_names", []) or [])
    _ti = _bn.index("torso_link") if "torso_link" in _bn else None
    _m0 = None
    try:
        _m0 = np.asarray(art.get_body_masses()).reshape(-1)
        print("[rand] torso_link index", _ti, "mass", None if _ti is None else round(float(_m0[_ti]), 3), flush=True)
    except Exception as e:  # noqa: BLE001
        print("[rand] get_body_masses failed:", e, flush=True)
    _rs = int(os.environ.get("RAND_SEED", "1"))
    # ---- robot-side runner (handover_runner.py only) ----
    import threading as _th
    _RUN = Path(__file__).resolve().parents[2] / "standup/runner"
    sys.path.insert(0, str(_RUN))
    import getup_runner as G
    import getup_scripted as GS
    from sonic_start import SonicStarter, ZmqTransport
    _LAY = str(_RUN / "layout_scripted_g1.yaml")
    _tr, _probs, _sha = GS.load_checked(os.environ["SCRIPTED_TRAJ"])
    _pin = (G.load_layout(_LAY).scripted or {}).get("traj_sha256")
    print("[runner] traj sha256", _sha, "pinned in layout:", _pin == _sha, "problems:", _probs, flush=True)
    try:
        deploy.tx._sock.close(0)                 # the harness's own ZMQ PUB: the runner's start sender binds this port instead
        print("[runner] harness ZMQ sender closed; runner's sender binds port", deploy.port, flush=True)
    except Exception as e:  # noqa: BLE001
        print("[runner] could not close the harness ZMQ sender:", e, flush=True)

    class IsaacLink:
        """Lockstep stand-in for the DDS link: the harness's 50 Hz control callback feeds lowstate; the runner thread's
        sleep_until() waits for it. publish() = the rt/lowcmd the motors get (they keep the last one, as on the robot)."""
        can_command = True

        def __init__(self):
            self.cv = _th.Condition()
            self.s = None
            self.clock = 0.0
            self.cmd = None
            self.published = 0
            self.foreign = 0
            self.waiting_until = None
            self.stop_flag = False
            self.done = False
            self.keys = []

        def now(self):
            return self.clock

        def feed(self, obs, t, tick):
            with self.cv:
                self.s = G.Sample(t=t, q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(),
                                  gyro=obs["gyro"].copy(), acc=np.asarray(obs["accel"], float).copy(), tick=tick,
                                  temp=np.full(29, 35.0), err=np.zeros(29, int))
                self.clock = t
                self.cv.notify_all()
                w0 = time.time()
                while not self.stop_flag and not self.done and (self.waiting_until is None or self.waiting_until <= t + 1e-9) and time.time() - w0 < 2.0:
                    self.cv.wait(0.05)

        def sleep_until(self, t):
            with self.cv:
                self.waiting_until = t
                self.cv.notify_all()
                while not self.stop_flag and self.clock + 1e-9 < t:
                    self.cv.wait(0.05)

        def end(self):
            return self.stop_flag

        def latest(self):
            return self.s

        def foreign_lowcmd(self):
            return self.foreign

        def poll_keys(self):
            out = [k_ for (tk, k_) in self.keys if tk <= self.clock]
            self.keys = [(tk, k_) for (tk, k_) in self.keys if tk > self.clock]
            return out

        def publish(self, cmd):
            self.cmd = cmd
            self.published += 1

        def close(self):
            pass

    class RunnerCtrl:
        def __init__(self, k, gate, dlog):
            self.link = IsaacLink()
            self.starter = SonicStarter(ZmqTransport(deploy.port, "127.0.0.1"))
            self.starter.start()
            GS.ScriptedRunner.traj = _tr
            self.log_path = str(Path(__file__).resolve().parent / "isaac" / f"{os.environ.get('RUNNER_NAME', 'runner')}_runner_k{k}.npz")
            Path(self.log_path).parent.mkdir(exist_ok=True)
            self.r = GS.ScriptedRunner(G.load_layout(_LAY), None, self.link, live=True, handover=True, log_path=self.log_path,
                                       verbose=False, gate_file=gate, sonic_log=dlog, starter=self.starter,
                                       # the Isaac start pose is the plan's own lying pose, not a random supine one: no reposition by default
                                       # (keeps the validated plan clock); STANDUP_REPOSITION=on exercises the REPOSITION phase in Isaac too
                                       reposition=os.environ.get("STANDUP_REPOSITION", "off"))
            self.th = None
            self.t_tick = 0
            self.code = None
            self.precheck = None
            self.last = None

        def _run(self):
            try:
                self.code = self.r.run()
            except Exception as e:  # noqa: BLE001
                self.code = f"exception {e!r}"
                traceback.print_exc()
            finally:
                self.link.done = True

        def step(self, obs):
            self.t_tick += 20
            if self.th is None:
                with self.link.cv:
                    self.link.s = G.Sample(t=obs["t"], q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(),
                                           gyro=obs["gyro"].copy(), acc=np.asarray(obs["accel"], float).copy(), tick=self.t_tick,
                                           temp=np.full(29, 35.0), err=np.zeros(29, int))
                    self.link.clock = obs["t"]
                self.precheck = self.r.precheck(self.link.latest(), 500.0, foreign_since=0)
                print("[runner] precheck:", self.precheck or "ok", flush=True)
                if self.precheck:
                    return None
                self.th = _th.Thread(target=self._run, daemon=True)
                self.th.start()
                with self.link.cv:
                    w0 = time.time()
                    while self.link.waiting_until is None and time.time() - w0 < 2.0:
                        self.link.cv.wait(0.05)
            else:
                self.link.feed(obs, obs["t"], self.t_tick)
            c = self.link.cmd
            if c is None:
                return self.last
            self.last = {"q": np.asarray(c.q, float), "kp": np.asarray(c.kp, float), "kd": np.asarray(c.kd, float)}
            return self.last

        def finish(self):
            self.link.stop_flag = True
            with self.link.cv:
                self.link.cv.notify_all()
            if self.th is not None:
                self.th.join(5.0)
            try:
                self.starter.stop()
            except Exception:  # noqa: BLE001
                pass
            r = self.r
            return {"phase": r.phase, "fault": r.fault, "exit": self.code, "precheck": self.precheck,
                    "done_t": None if r.done_t is None else round(float(r.done_t), 2), "gate_t": r.gate_t,
                    "events": [(round(float(t), 2), m[:160]) for t, m in r.events][-12:], "zmq": self.starter.summary(),
                    "published": self.link.published, "foreign": self.link.foreign}
    st = {"phase": "idle", "cmd": None, "ref": None, "t_first": None, "pin": None, "ctrl": None, "silent_until": None}

    class Api:
        dt = 0.02

        @staticmethod
        def teleport_standing(q, pitch: float = 0.0):
            z = HC.root_height(q, pitch)
            quat = np.array([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]])
            art.set_world_poses(np.array([[X0, Y0, z]]), quat)
            art.set_velocities(np.zeros((1, 6)))
            qa = np.zeros(len(robot.dof_names))
            qa[robot.i_motor] = q
            art.set_joint_positions(qa[None])
            art.set_joint_velocities(np.zeros((1, len(qa))))
            st["pin_pose"] = (np.array([[X0, Y0, z - 0.005]]), quat)

        @staticmethod
        def teleport_pose(q, quat_wxyz, z: float):
            """Place the root at (X0, Y0, z) with orientation quat_wxyz and the 29 motors at q (any stance)."""
            quat = np.asarray(quat_wxyz, float).reshape(1, 4)
            art.set_world_poses(np.array([[X0, Y0, z]]), quat)
            art.set_velocities(np.zeros((1, 6)))
            qa = np.zeros(len(robot.dof_names))
            qa[robot.i_motor] = q
            art.set_joint_positions(qa[None])
            art.set_joint_velocities(np.zeros((1, len(qa))))
            st["pin_pose"] = (np.array([[X0, Y0, z]]), quat)

        @staticmethod
        def joint_limits():
            lim = np.asarray(art.get_dof_limits())
            lim = lim.reshape(-1, len(robot.dof_names), 2)[0]
            return lim[robot.i_motor]

        @staticmethod
        def pin(on: bool):
            st["pin"] = st.get("pin_pose") if on else None

    def physics_cb(_s):
        if st["pin"] is not None:
            art.set_world_poses(*st["pin"])
            art.set_velocities(np.zeros((1, 6)))

    sim.every(sim.dt, physics_cb)

    def control_cb(_s):                                                   # 50 Hz: the get-up controller sees what rt/lowstate carries
        if st["phase"] not in ("getup", "handover", "deploy") or sim.state is None:
            return
        ls = sim.state
        obs = {"t": sim.t, "q": np.array(ls.q), "dq": np.array(ls.dq), "quat": np.array(ls.quat), "gyro": np.array(ls.gyro), "accel": np.array(ls.accel)}
        st["check"].update(sim.t, obs["q"], obs["dq"], obs["quat"], obs["gyro"])
        c = st["ctrl"].step(obs)
        if c is None:
            st["cmd"] = None
        else:
            z = np.zeros(29)
            st["cmd"] = LowCmd(np.asarray(c["q"], float), np.asarray(c.get("dq", z), float), np.asarray(c.get("tau", z), float),
                               np.asarray(c["kp"], float), np.asarray(c["kd"], float), None, sim.t)

    sim.every(0.02, control_cb)
    orig_read = link.read_cmd

    _dc = None
    if args.dc_motor:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standup/policy"))
        from standup import robot_params as _RP
        _sat, _vel = np.zeros(29), np.zeros(29)
        for i, j in enumerate(_RP.JOINTS):
            if any(k in j for k in ("hip_pitch", "hip_roll", "knee")):
                _sat[i], _vel[i] = 180.0, 20.0
            elif "hip_yaw" in j or j == "waist_yaw_joint":
                _sat[i], _vel[i] = 120.0, 32.0
            elif "ankle" in j or j in ("waist_roll_joint", "waist_pitch_joint"):
                _sat[i], _vel[i] = 70.0, 37.0
            elif "wrist_pitch" in j or "wrist_yaw" in j:
                _sat[i], _vel[i] = 7.0, 22.0
            else:
                _sat[i], _vel[i] = 35.0, 37.0
        _eff = np.asarray(_RP.EFFORT, float)
        _z = np.zeros(29)
        print("[handover] dc-motor: sat", _sat.tolist(), "vel", _vel.tolist(), flush=True)

        def _dc(c):
            if c is None:
                return None
            q = np.asarray(art.get_joint_positions())[0][robot.i_motor]
            dq = np.asarray(art.get_joint_velocities())[0][robot.i_motor]
            tau = np.asarray(c.kp) * (np.asarray(c.q) - q) + np.asarray(c.kd) * (np.asarray(c.dq) - dq) + np.asarray(c.tau)
            v = np.clip(dq, -_vel * (1 + _eff / _sat), _vel * (1 + _eff / _sat))
            hi = np.minimum(_sat * (1.0 - v / _vel), _eff)
            lo = np.maximum(_sat * (-1.0 - v / _vel), -_eff)
            return LowCmd(np.asarray(c.q, float), _z, np.clip(tau, lo, hi), _z, _z, None, sim.t)

    def read_cmd():
        c = orig_read()
        if st["phase"] in ("getup", "handover") and st.get("gate_touched") and c is not None and c is not st["ref"]:
            if st["phase"] != "deploy":
                st["phase"], st["t_first"] = "deploy", sim.t
        if st["phase"] == "deploy" and c is not None and c is not st.get("last_foreign"):
            st["last_foreign"] = c
            st["runner"].link.foreign += 1
        if st["phase"] == "getup":
            return _dc(st["cmd"]) if _dc is not None else st["cmd"]
        if st["phase"] == "handover":
            if st["ref"] is not None and c is not None and c is not st["ref"]:
                st["phase"], st["t_first"] = "deploy", sim.t
                if hasattr(st["ctrl"], "handover"):
                    st["ctrl"].handover()
                return c
            hold = st["cmd"] if st["silent_until"] is None or sim.t < st["silent_until"] else None
            return _dc(hold) if _dc is not None else hold
        if st["phase"] == "deploy":
            return c
        return None
    link.read_cmd = read_cmd

    trials = []
    if not args.no_warmup and not args.no_gate:                          # warm-up: one deploy load, then killed (nothing is commanded)
        Path("/tmp/handover_gate_warmup").unlink(missing_ok=True)
        os.environ["SONIC_START_GATE_FILE"] = "/tmp/handover_gate_warmup"
        deploy.log = "/tmp/handover_sim.warmup.deploy.log"
        deploy._spawn()
        w0 = time.time()
        while "[start-gate] loaded" not in Path(deploy.log).read_text(errors="replace") and time.time() - w0 < 240 and deploy.child.poll() is None:
            sim._wall0 = None
            sim.advance(0.1)
        while time.time() - w0 < args.warmup_s:                         # Kit + the first deploy load starve the CPU for 1-2 min after start
            sim._wall0 = None                                            # (measured: deploy loop 10x slower, guard load pauses, trial 0 fell)
            sim.advance(0.5)
        print("HANDOVER_SIM_WARMUP", round(time.time() - w0, 1), flush=True)
    for k in range(args.n):
        if deploy.child is not None and deploy.child.poll() is None:
            deploy.child.terminate()
            try:
                deploy.child.wait(5)
            except Exception:  # noqa: BLE001
                deploy.child.kill()
        st.update(phase="idle", cmd=None, ref=None, t_first=None, pin=None, silent_until=None)
        tr = {"k": k, "events": {}, "log": [], "result": None}
        # 1. lying (back: face up, quaternion pitch -90 deg; front: face down, pitch +90 deg)
        _pairs = [tuple(int(v) for v in x.split(":")) for x in os.environ.get("RAND_PAIRS", "").split(",") if x.strip()]
        _seed_k, _kk = _pairs[k] if k < len(_pairs) else (_rs, k)     # RAND_PAIRS "seed:k,...": replay those conditions
        _rng = np.random.default_rng(_seed_k * 1000 + _kk)
        cond = {"friction": float(_rng.uniform(0.4, 1.2)), "dmass": float(_rng.uniform(-1, 3)), "pd": float(_rng.uniform(0.8, 1.2)),
                "yaw": float(_rng.uniform(-math.pi, math.pi)), "dpitch": float(_rng.uniform(-0.1, 0.1)), "roll": float(_rng.uniform(-0.15, 0.15))}
        _jn = _rng.uniform(-0.15, 0.15, 29)
        cond["src"] = f"{_seed_k}:{_kk}"
        if _kk == 0 and os.environ.get("RAND_LOWFRIC_FIRST"):
            cond["friction"] = 0.4
        _mapi.GetStaticFrictionAttr().Set(cond["friction"]); _mapi.GetDynamicFrictionAttr().Set(cond["friction"])
        if _ti is not None and _m0 is not None:
            try:
                _mm = _m0.copy(); _mm[_ti] = _m0[_ti] + cond["dmass"]
                art.set_body_masses(_mm[None])
                cond["torso_mass_set"] = round(float(np.asarray(art.get_body_masses()).reshape(-1)[_ti]), 3)
            except Exception as e:  # noqa: BLE001
                cond["mass_error"] = str(e)[:120]
        print("[rand] trial", k, "cond", json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in cond.items()}), flush=True)
        _ctrl = factory(Api)
        class _Scaled:
            def __init__(self, c, s_):
                self.c, self.s_ = c, s_
                if hasattr(c, "lying_q"):
                    self.lying_q = c.lying_q
            def step(self, obs):
                r = self.c.step(obs)
                if r is not None:
                    r = dict(r); r["kp"] = np.asarray(r["kp"], float) * self.s_; r["kd"] = np.asarray(r["kd"], float) * self.s_
                return r
            def handover(self):
                if hasattr(self.c, "handover"):
                    self.c.handover()
        _dlog = f"/tmp/hr{os.getpid()}.k{k}.deploy.log"
        Path(_dlog).unlink(missing_ok=True)
        Path(f"/tmp/hr{os.getpid()}_gate_k{k}").unlink(missing_ok=True)
        Path(f"/tmp/hr{os.getpid()}_gate_k{k}.status").unlink(missing_ok=True)
        st["runner"] = RunnerCtrl(k, f"/tmp/hr{os.getpid()}_gate_k{k}", _dlog)
        st["ctrl"] = _Scaled(st["runner"], cond["pd"])
        _w0, _s0 = time.time(), sim.t
        qa = np.zeros(len(robot.dof_names))
        _lim = np.asarray(art.get_dof_limits()).reshape(-1, len(robot.dof_names), 2)[0][robot.i_motor]
        qa[robot.i_motor] = np.clip(getattr(st["ctrl"], "lying_q", np.zeros(29)) + _jn, _lim[:, 0], _lim[:, 1])
        def _qm(a_, b_):
            w1, x1, y1, z1 = a_; w2, x2, y2, z2 = b_
            return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
        _pt = (-math.pi / 2 if args.pose == "back" else math.pi / 2) + cond["dpitch"]
        _q = _qm(np.array([math.cos(cond["yaw"] / 2), 0, 0, math.sin(cond["yaw"] / 2)]),
                 _qm(np.array([math.cos(_pt / 2), 0, math.sin(_pt / 2), 0]), np.array([math.cos(cond["roll"] / 2), 0, 0, math.sin(cond["roll"] / 2)])))
        art.set_world_poses(np.array([[X0, Y0, 0.16]]), _q[None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))
        t0 = sim.t

        def sample(_s, tr=tr, t0=t0):
            t = robot.truth()
            tr["log"].append({"t": round(sim.t - t0, 3), "z": round(t["pos"][2], 4), "tilt": round(t["tilt_deg"], 2), "ph": st["phase"],
                              "chk": {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in st.get("check").last.items()} if st.get("check") else None})
        entry = (max(1, round(0.05 / sim.dt)), sample)
        st["check"] = HC.FinishedCheck(json.loads(args.check_override) if args.check_override else None)
        sim._every.append(entry)
        sim.advance(args.settle_lying)
        tr["lying"] = {"z": tr["log"][-1]["z"], "tilt": tr["log"][-1]["tilt"]}
        gate = f"/tmp/hr{os.getpid()}_gate_k{k}"
        Path(gate).unlink(missing_ok=True)
        os.environ.pop("SONIC_START_GATE_FILE", None)
        os.environ.pop("SONIC_STANDING_START_RAMP_S", None)
        if args.ramp > 0:
            os.environ["SONIC_STANDING_START_RAMP_S"] = str(args.ramp)
        if not args.no_gate:
            os.environ["SONIC_START_GATE_FILE"] = gate
            deploy.log = f"/tmp/hr{os.getpid()}.k{k}.deploy.log"
            deploy._spawn()
            tr["events"]["deploy_spawn"] = round(sim.t - t0, 2)
            w0 = time.time()
            while "[start-gate] loaded" not in Path(deploy.log).read_text(errors="replace") and time.time() - w0 < 240:
                sim.advance(0.1)
                if deploy.child.poll() is not None:
                    break
            tr["events"]["deploy_loaded"] = round(sim.t - t0, 2)
        # 2-3. get-up
        st["phase"] = "getup"
        tg = sim.t
        st["ref"] = getattr(link, "_cmd", None) or object()
        st["gate_touched"] = False
        while not Path(gate).exists() and sim.t - tg < args.getup_timeout and (st["runner"].th is None or st["runner"].th.is_alive() or sim.t - tg < 1.0):
            sim._wall0 = None
            sim.advance(0.02)
        st["gate_touched"] = Path(gate).exists()
        tr["events"]["getup_end"] = round(sim.t - t0, 2)
        tr["events"]["getup_s"] = round(sim.t - tg, 2)
        tr["finished_check"] = dict(st["check"].last)
        tr["q_getup_end"] = [round(float(v), 3) for v in sim.state.q] if sim.state is not None else None
        if not st["gate_touched"]:
            tr["result"] = "FAIL runner_gate_not_opened (runner phase %s, fault %s)" % (st["runner"].r.phase, st["runner"].r.fault)
        else:
            # 4. hand-over
            st["phase"] = "handover" if st["phase"] != "deploy" else "deploy"
            if args.gap_ms > 0:
                st["silent_until"] = sim.t
                sim.advance(args.gap_ms / 1000.0)
            sim._wall0 = None                                                # no catch-up sprint: the deploy runs on wall time
            if args.no_gate:
                deploy.log = f"/tmp/hr{os.getpid()}.k{k}.deploy.log"
                deploy._spawn()
            else:
                pass                                                     # the runner touched the gate
            tr["events"]["gate_open"] = round(sim.t - t0, 3)
            t_h = sim.t
            started = False
            abort = None
            while sim.t - t_h < 30 and st["phase"] != "deploy":
                sim.advance(0.01)
                if deploy.child.poll() is not None:
                    break
            if st["t_first"] is not None:
                tr["events"]["first_deploy_cmd"] = round(st["t_first"] - t0, 3)
                t_s, w_s = sim.t, time.time()
                while sim.t - t_s < args.stand + 3.0:
                    # start + planner IDLE messages come from the runner's sonic_start.SonicStarter (ZMQ), not from here
                    sim.advance(0.05)
                    tt = robot.truth()
                    if abort is None and tt["tilt_deg"] > args.abort_tilt:
                        abort = round(sim.t - st["t_first"], 2)
                        tr["events"]["abort_tilt"] = abort
            if st["t_first"] is not None:
                tr["rt_factor_stand"] = round((sim.t - t_s) / max(1e-6, time.time() - w_s), 2)   # sim s per wall s while SONIC ran
            post = [r for r in tr["log"] if st["t_first"] is not None and r["t"] >= st["t_first"] - t0]
            fell = any(r["z"] < 0.6 or r["tilt"] > 20 for r in post)
            ok = bool(post) and not fell and post[-1]["tilt"] <= 10
            tr["result"] = "PASS" if ok else ("FAIL no_deploy_cmd" if not post else "FAIL fell")
            if tr.get("rt_factor_stand") is not None and not 0.85 <= tr["rt_factor_stand"] <= 1.15:
                tr["result"] = "INVALID (simulation not real time: %.2f) " % tr["rt_factor_stand"] + tr["result"]
            tr["post"] = {"min_z": min((r["z"] for r in post), default=None), "max_tilt": max((r["tilt"] for r in post), default=None),
                          "final_z": post[-1]["z"] if post else None, "final_tilt": post[-1]["tilt"] if post else None,
                          "drift_m": None}
            if post:
                p = robot.truth()["pos"]
                tr["post"]["drift_m"] = round(math.hypot(p[0] - X0, p[1] - Y0), 3)
        sim._every.remove(entry)
        st["pin"] = None
        try:
            tr["deploy_log_tail"] = Path(deploy.log).read_text(errors="replace")[-1500:]
            tr["deploy_standing_start"] = [l for l in Path(deploy.log).read_text(errors="replace").splitlines() if "standing-start" in l or "start-gate" in l][:6]
            tr["q_final"] = [round(float(v), 3) for v in sim.state.q] if sim.state is not None else None
        except Exception:  # noqa: BLE001
            pass
        print("HANDOVER_SIM_TRIAL", k, tr["result"], json.dumps({"events": tr["events"], "post": tr.get("post")}), flush=True)
        tr["cond"] = cond
        tr["runner"] = st["runner"].finish()
        print("RUNNER_TRIAL", k, json.dumps(tr["runner"], default=str), flush=True)
        tr["rt_trial"] = round((sim.t - _s0) / max(1e-6, time.time() - _w0), 3)
        print("RAND_TRIAL", k, json.dumps({"cond": cond, "rt_trial": tr["rt_trial"], "result": tr["result"]}), flush=True)
        trials.append(tr)
    return {"args": vars(args), "trials": trials, "passed": sum(t["result"] == "PASS" for t in trials),
            "n": len(trials), "valid": sum(not t["result"].startswith("INVALID") for t in trials)}


try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, default=str))
    print("HANDOVER_SIM_DONE", f"{r['passed']}/{r['valid']} PASS (valid trials; {r['n']} run)", flush=True)
except Exception:
    print("HANDOVER_SIM_TRACE", traceback.format_exc(), flush=True)
finally:
    app.close()
