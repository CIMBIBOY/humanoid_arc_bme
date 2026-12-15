"""The real GR00T / GEAR-SONIC deploy (NVIDIA's `gear_sonic_deploy`) as the simulated G1's controller, in place of `DeployStandIn`.

The deploy is a separate process. It talks to the simulator over DDS (`DdsLink`: rt/lowstate, rt/secondary_imu in, rt/lowcmd out; loopback
only, tagged, a domain nobody else listens on) and takes the planner messages over ZMQ. This class owns that process and gives the rest of
the simulator the little surface `DeployStandIn` gave it: `running`, `status()`, `on_message(raw, now)`, `restart()`.

Hold: until the operator arms (the `start` message) the deploy commands nothing, so the root stays held, as on NVIDIA's elastic band; it is
released when the first fresh rt/lowcmd of the running policy arrives (releasing at `start` itself leaves the robot without torque for a moment).

Start-up: the deploy needs about 25 s to load its models and then ramps its joint targets from the pose it first sees. NVIDIA's own MuJoCo
deployment holds the robot up with an elastic band meanwhile; here the root is held kinematically (pose captured at the start of the hold,
velocities zeroed) from the first step until the deploy logs "Init Done", then released. The robot starts in SONIC's default stance.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

# gear_sonic_deploy policy_parameters.hpp default_angles, in the G1's motor order (legs, waist, left arm, right arm)
SONIC_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                          0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])

HOLD_AFTER_START_S = 1.0     # the root stays held this long after the policy's first fresh rt/lowcmd (NVIDIA's band is lowered gradually, too)
STAND_HEIGHT_M = 0.788       # pelvis height of the SONIC stance on the floor (measured: sonic_gate10 stand phase 0.789)
# gear_sonic_deploy policy_parameters.hpp upper_body_joint_isaaclab_order_in_mujoco_index: the deploy's upper_body_position[i] drives motor
# UB_ORDER_MOTOR[i] (waist, then left/right shoulder pitch, roll, yaw, elbow, wrist x3, interleaved). Our stack's order is UPPER_BODY_JOINTS
# (waist, left arm, right arm): motor 12 + j.
UB_ORDER_MOTOR = (12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
_DROP_ENV = ("HUMANOID_ARC_DDS_PATHS", "PYTHONHOME", "PYTHONPATH", "LD_PRELOAD")


def sonic_planner_controller_class():
    """GrootPlannerController whose upper-body field is in the deploy's joint order (everything else unchanged)."""
    from humanoid_arc_bme.isaac.planner_extras import build_planner_message_extras
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    class SonicPlannerController(GrootPlannerController):
        _message_builder = staticmethod(build_planner_message_extras)    # SIMULATION ONLY: also accepts vr_* / upper_body_trajectory (scripts/isaac/door_wrist.py etc.)
        # The upper-body reorder now lives in the onboard GrootPlannerController (upper_body_order="sonic", its default; robot-code change
        # 2026-11-26): this subclass no longer reorders (it would reorder twice). Same motor targets as before.

        def __init__(self, *a, **kw):
            kw["upper_body_order"] = "sonic"
            super().__init__(*a, **kw)

    return SonicPlannerController


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent() -> None:
    """Child side of the fork: the kernel sends SIGTERM when the simulator process ends, so no deploy is left behind."""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6").prctl(1, int(signal.SIGTERM))


class SonicDeploy:
    def __init__(self, deploy_dir: str, deploy_ld: str, log_path: str, domain: int, init_timeout_s: float = 300.0):
        from humanoid_arc_bme.onboard.runtime.groot_controller import ZmqPubTransport
        self.dir, self.ld, self.log, self.domain = Path(deploy_dir), deploy_ld, log_path, int(domain)
        self.init_timeout_s = init_timeout_s
        self.port = free_port()
        self.tx = ZmqPubTransport(f"tcp://127.0.0.1:{self.port}")
        self.child: subprocess.Popen | None = None
        self.holding = False
        self._hold_pose = None
        self.sim = self.robot = None
        self.exited = False
        self.stop_requested = False
        self.booted = False                                                   # set when boot() has finished: the deploy is initialised
        self.sent = 0
        self._t_prev, self.max_gap_s, self._wall0 = None, 0.0, time.perf_counter()
        self._release_on_cmd, self._cmd_ref, self._release_t = False, None, None

    # ------------------------------------------------------------------ the child process
    def _spawn(self) -> None:
        d = self.dir
        # HUMANOID_ARC_SONIC_VARIANT=sonic_v1_1: NVIDIA's v1.1 checkpoint (wrist-pose augmentation, heading-normalised targets) with its tested ankle-pitch gain x1.5
        variant = os.environ.get("HUMANOID_ARC_SONIC_VARIANT", "release")
        extra = ["--motor-kp-scale", "4,10=1.5", "--motor-kd-scale", "4,10=1.5"] if variant == "sonic_v1_1" else []
        env = {**{k: v for k, v in os.environ.items() if k not in _DROP_ENV}, "HUMANOID_ARC_DDS_DOMAIN": str(self.domain), "LD_LIBRARY_PATH": self.ld}
        self.child = subprocess.Popen(
            [str(d / "target/release/g1_deploy_onnx_ref"), "lo", f"policy/{variant}/model_decoder.onnx", "reference/example/",
             "--obs-config", f"policy/{variant}/observation_config.yaml", "--encoder-file", f"policy/{variant}/model_encoder.onnx",
             "--planner-file", "planner/target_vel/V2/planner_sonic.onnx", "--input-type", "zmq_manager", "--output-type", "all",
             "--zmq-host", "127.0.0.1", "--zmq-port", str(self.port), "--disable-crc-check", *extra],
            cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, preexec_fn=_die_with_parent)
        import threading
        threading.Thread(target=self._pump_log, args=(self.child, open(self.log, "w")), daemon=True).start()
        self.exited = False

    def _pump_log(self, child, f) -> None:
        """The deploy's output into the log file, each line stamped with the wall time (seconds since this object was made)."""
        for line in child.stdout:
            f.write(f"[w={time.perf_counter() - self._wall0:8.3f}] {line}")
            f.flush()
        f.close()

    def attach(self, sim, robot) -> None:
        """Called once the simulator exists: the hold runs in its physics callback, before every physics step."""
        self.sim, self.robot = sim, robot
        sim.every(sim.dt, self._hold_step)

    def _hold_step(self, _sim) -> None:
        now = time.perf_counter()
        if self._t_prev is not None:
            self.max_gap_s = max(self.max_gap_s, now - self._t_prev)         # wall time between two physics steps: the deploy gives up at 0.5 s of silence
        self._t_prev = now
        if self.holding and self._release_on_cmd:
            if self._release_t is None and self.sim._last_cmd is not self._cmd_ref and self.sim._last_cmd is not None:
                self._release_t = self.sim.t + HOLD_AFTER_START_S           # the policy's torques are running: let it stand loaded on the floor for a moment
                if self._hold_pose is not None:
                    self._hold_pose[0][0, 2] = min(self._hold_pose[0][0, 2], STAND_HEIGHT_M)   # feet on the floor (the hold was a centimetre above it)
            if self._release_t is not None and self.sim.t >= self._release_t:
                self.holding, self._release_on_cmd, self._release_t = False, False, None
        if not self.holding:
            return
        art = self.robot.art
        if self._hold_pose is None:
            p, q = art.get_world_poses()
            self._hold_pose = (np.array(p).reshape(1, 3), np.array(q).reshape(1, 4))
        art.set_world_poses(*self._hold_pose)
        art.set_velocities(np.zeros((1, 6)))

    def boot(self) -> dict:
        """Start the process and run the simulation, root held, until the deploy has initialised; then release. Returns timings."""
        t0 = time.time()
        self._hold_pose, self.holding = None, True
        self._spawn()
        sim = self.sim
        while "Init Done" not in Path(self.log).read_text() and time.time() - t0 < self.init_timeout_s:
            if self.child.poll() is not None:
                self.holding = False
                raise RuntimeError("the SONIC deploy exited while starting; see " + self.log)
            sim.advance(0.1)
        if "Init Done" not in Path(self.log).read_text():
            self.holding = False
            raise RuntimeError(f"the SONIC deploy did not finish initialising in {self.init_timeout_s:.0f} s; see {self.log}")
        sim.advance(1.0)                                                     # the root stays held until `start` arrives (see on_message)
        self.booted = True
        return {"init_done_after_s": round(time.time() - t0, 1), "max_step_gap_s": round(self.max_gap_s, 2), "rtf": round(sim.rtf(), 2)}

    # ------------------------------------------------------------------ what DeployStandIn offered
    @property
    def running(self) -> bool:
        return self.child is not None and self.child.poll() is None

    def status(self) -> dict:
        if self.child is not None and self.child.poll() is not None:
            self.exited = True
        st = {"running": self.running, "exited": self.exited, "mode": "sonic", "pid": None if self.child is None else self.child.pid, "sent": self.sent}
        if getattr(self, "_arm_override", False):                           # X3 diagnostics: did the gravity feed-forward run?
            st.update({"grav_ff_ok": bool(getattr(self, "_grav_ok", False)), "grav_ff_err": getattr(self, "_grav_err", None),
                       "grav_ff_last": getattr(self, "_grav_last", None)})
        return st

    # ------------------------------------------------------------------ X3 experiment: arm targets straight to the motors
    def enable_arm_override(self, timeout_s: float = 1.0) -> None:
        """SIMULATION EXPERIMENT (plan_review X3): after SONIC's policy step, replace the ARM motor position targets (motors 15-28) of every
        rt/lowcmd with the upper_body_position the planner message carries (kp/kd stay SONIC's, dq and tau for those motors 0). Waist and
        legs stay SONIC's. Equivalent to patching the deploy to overwrite the arm targets after the policy (or a lowcmd proxy on the robot);
        no deploy binary is changed. Off unless called."""
        import dataclasses
        self._arm_override, self._arm_tgt, self._arm_t, self._arm_timeout = True, None, -1e9, timeout_s

        def filt(cmd):
            if self._arm_tgt is None or self.sim.t - self._arm_t > self._arm_timeout:
                return cmd
            q, dq, tau = np.array(cmd.q, float), np.array(cmd.dq, float), np.array(cmd.tau, float)
            kp, kd = np.array(cmd.kp, float), np.array(cmd.kd, float)
            ks = float(os.environ.get("HUMANOID_ARC_ARM_KP_SCALE", "1.0"))     # optional stiffer arm PD for the experiment (kd scaled by sqrt)
            g = self._arm_gravity_ff() if os.environ.get("HUMANOID_ARC_ARM_GRAV_FF", "0") == "1" else None
            for m, v in self._arm_tgt.items():
                q[m], dq[m], tau[m] = v, 0.0, (0.0 if g is None else float(g[m]))
                kp[m], kd[m] = kp[m] * ks, kd[m] * ks ** 0.5
            return dataclasses.replace(cmd, q=q, dq=dq, tau=tau, kp=kp, kd=kd)
        self.sim.cmd_filter = filt

    def _arm_gravity_ff(self):
        """X3 variant: gravity-compensation torque per MOTOR index (PhysX generalized gravity forces at the current configuration, i.e. the
        simulator's own model = an optimistic, perfectly-identified feed-forward). Returns None if the tensor API does not provide it."""
        try:
            gf = np.asarray(self.robot.art._physics_view.get_generalized_gravity_forces(), float)[0]
            nd = len(np.asarray(self.robot.art.get_joint_positions()[0]))
            off = len(gf) - nd                                                # 6 for a floating base if the API includes the root DOFs
            im = np.asarray(self.robot.i_motor)
            self._grav_ok = True
            g = gf[off + im]
            self._grav_last = {"len_gf": int(len(gf)), "n_dof": int(nd), "arm_ff_nm": [round(float(v), 2) for v in g[15:29]]}
            return g
        except Exception as e:  # noqa: BLE001
            self._grav_err = repr(e)
            return None

    def on_message(self, raw: bytes, now: float) -> None:
        from humanoid_arc_bme.onboard.runtime.groot_controller import build_command_message
        if getattr(self, "_arm_override", False):
            try:
                from humanoid_arc_bme.onboard.runtime.groot_controller import decode_message
                topic, d = decode_message(raw)
                if topic == "planner" and "upper_body_position" in d:
                    ub = list(d["upper_body_position"])
                    self._arm_tgt = {m: float(ub[i]) for i, m in enumerate(UB_ORDER_MOTOR) if m >= 15}
                    self._arm_t = self.sim.t
            except Exception:  # noqa: BLE001 - experiment hook: never break the message path
                pass
        if self.holding and raw == build_command_message(True, False, True):
            if self._hold_pose is not None:
                self._hold_pose[0][0, 2] = min(self._hold_pose[0][0, 2], STAND_HEIGHT_M)   # feet on the floor at release (the hold was ~1.2 cm up: a kick)
            self.holding = False                                             # armed: release at once, as the passing physics-only gate does (a longer
                                                                             # loaded hold made the start less reliable: the policy's torques against a pinned root kick on release)
        if raw == build_command_message(False, True, True):
            self.stop_requested = True                                       # an operator stop: the exit is intended, nobody restarts it by itself
        if self.holding and raw == build_command_message(False, True, True):
            self.holding = False                                             # the controller is stopped: nothing will command the robot
        self.sent += 1
        self.tx.send(raw)

    def restart(self) -> None:
        """Scenario reset / "Reset robot": a controller that is still running just keeps running (the robot was put back in its stance);
        one that exited (stop-control) is started again, root held until it has initialised."""
        if not self.running:
            self.stop_requested = False
            self.boot()

    def reboot(self) -> dict:
        """Scenario reset under the real deploy: stop the running deploy (by its own PID) and boot a fresh one, root held until `start`.
        A deploy that keeps running across a teleport keeps its heading reference, gait phase and history from before the move (the
        controller resets its facing to 0 on every arm, which matches only a freshly started deploy) - on the robot the operator restarts it."""
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(5)
        self.stop_requested, self.booted = False, False
        self._release_on_cmd, self._release_t = False, None
        return self.boot()

    def close(self) -> None:
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()                                            # by PID: the process this object started
            try:
                self.child.wait(5)
            except subprocess.TimeoutExpired:
                self.child.kill()
        try:
            self.tx.close()
        except Exception:  # noqa: BLE001
            pass
