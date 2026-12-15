"""RobotSession: the robot's own software stack around the simulated G1, wired as `runtime/cli.py` wires it on the robot.

    OperatorRuntime (arming, hold-to-run deadman, S1 clamp, supervisor, obstacle stage)
      <- AutonomyLoop <- RobotStack <- SensorHub <- camera / lidar / localizer / hands   (the simulator's sensors)
      -> GrootPlannerController -> planner messages -> the deploy (stand-in) -> rt/lowcmd -> motors

Nothing in `humanoid_arc_bme.onboard` is changed or subclassed: the simulator supplies the same five objects the robot supplies (a
RobotIO, a camera source, a lidar source, a localizer, a hand feed) and a transport for the planner messages. Everything runs on the
simulation clock from G1Sim's physics callback: the runtime at 50 Hz, the heartbeat and the autonomy loop at 20 Hz.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from humanoid_arc_bme.isaac.rates import CONTROL_HZ, STACK_HZ
from humanoid_arc_bme.onboard.api.contract import Imu, RobotState
from humanoid_arc_bme.onboard.api.safety import SafetyLayer, Watchdog, load_limits
from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
from humanoid_arc_bme.onboard.pipeline.interfaces import LocalizerEstimate, yaw_pose
from humanoid_arc_bme.onboard.runtime.io.base import CommandRefused, RobotIO
from humanoid_arc_bme.onboard.runtime.types import StateMeta


def _sim_op_limits(lim):
    """SIM EXPERIMENT ONLY (2026-11-29, operator request): HAB_SIM_MAX_TILT_DEG loosens the pelvis tilt trip; never the shipped limit."""
    mt = os.environ.get("HAB_SIM_MAX_TILT_DEG")
    if not mt:
        return lim
    import dataclasses as _dc
    return _dc.replace(lim, max_tilt_deg=float(mt))



def sim_autonomy_config(autonomy_yaml=None) -> dict:
    """The autonomy config of an Isaac session: `autonomy_yaml`, else $HAB_SIM_AUTONOMY_YAML (a config COPY for sim experiments;
    e2e.sh writes the robot's config + the sim overlay there), else config/autonomy.yaml. One loader for the stack and the detector."""
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.runtime.autonomy_main import load_config
    return load_config(autonomy_yaml or os.environ.get("HAB_SIM_AUTONOMY_YAML") or (CONFIG_DIR / "autonomy.yaml"))

class SimRobotIO(RobotIO):
    """rt/lowstate as the runtime sees it. The controller (the deploy) owns rt/lowcmd, so joint targets are refused."""
    simulated = True

    def __init__(self, sim):
        self.sim = sim
        self.faults: dict = {}

    def read_state(self):
        st = self.sim.state
        if st is None or self.faults.get("state_lost"):
            return None
        if self.faults.get("state_frozen"):
            st = self.faults.setdefault("_frozen", st)                 # the link still delivers, the content no longer changes
        # the Dex3 joints are reported with the motors: the controller refuses arm/hand targets for joints the state does not report
        names = MOTOR_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS
        pos = tuple(map(float, st.q)) + tuple(map(float, st.hands_q[0])) + tuple(map(float, st.hands_q[1]))
        rs = RobotState(st.stamp, names, pos, tuple(map(float, st.dq)) + (0.0,) * (len(names) - len(st.dq)), (0.0, 0.0, 0.0),
                        Imu(tuple(map(float, st.quat)), tuple(map(float, st.gyro)), tuple(map(float, st.accel))), {})
        return rs, StateMeta(extra={"tick": st.tick})

    def send_joint_targets(self, names, targets, kp=None, kd=None):
        raise CommandRefused("the GR00T deploy owns rt/lowcmd")


class TruthLocalizer:
    """Ground-truth pose with white noise: the stand-in for a lidar-inertial odometry when none runs. `faults['lost']` makes it report
    an unhealthy estimate, `faults['silent']` makes it stop answering (both are how a real localizer fails)."""

    def __init__(self, robot, noise_m: float = 0.005, noise_rad: float = 0.003, seed: int = 0, drift_m_per_sqrt_s: float = 0.0, drift_rad_per_sqrt_s: float = 0.0):
        """`drift_*` (default 0 = the old behaviour): a random-walk bias added to the truth, sigma growing with sqrt(time) - a stand-in for
        odometry drift so the stack can be run without perfect localisation (sim parity switch; NOT a measured DLIO error model)."""
        self.robot, self.noise_m, self.noise_rad = robot, noise_m, noise_rad
        self.drift_m, self.drift_rad = drift_m_per_sqrt_s, drift_rad_per_sqrt_s
        self.rng = np.random.default_rng(seed)
        self.faults: dict = {}
        self._b, self._byaw, self._t = np.zeros(2), 0.0, None

    def estimate(self, stamp: float):
        if self.faults.get("silent"):
            return None
        tr = self.robot.truth()
        if (self.drift_m or self.drift_rad) and self._t is not None and stamp > self._t:
            dt = stamp - self._t
            self._b += self.rng.normal(0.0, self.drift_m * dt ** 0.5, 2)
            self._byaw += float(self.rng.normal(0.0, self.drift_rad * dt ** 0.5))
        self._t = stamp if self._t is None or stamp > self._t else self._t
        n = self.rng.normal(0.0, self.noise_m, 2) + self._b
        pose = yaw_pose(tr["pos"][0] + n[0], tr["pos"][1] + n[1], 0.0, tr["yaw"] + self._byaw + self.rng.normal(0.0, self.noise_rad))
        return LocalizerEstimate(stamp, pose, (self.noise_m ** 2,) * 3 + (self.noise_rad ** 2,) * 3, not self.faults.get("lost"),
                                 "sim_truth+drift" if (self.drift_m or self.drift_rad) else "sim_truth")


class DeployTransport:
    """Planner messages handed to the deploy in-process (lockstep). Same `send` / `close` as the ZMQ transport; keeps a count."""

    def __init__(self, deploy, clock):
        self.deploy, self.clock, self.sent = deploy, clock, 0

    def send(self, msg: bytes) -> None:
        self.sent += 1
        self.deploy.on_message(msg, self.clock())

    def close(self) -> None:
        pass


class RobotSession:
    def __init__(self, sim, robot, rig, deploy_transport, run_dir, mounts, semantics, localizer=None, lidar: bool = True, arm_tasks: bool = True,
                 autonomy_yaml=None, obstacle=None, ctrl_kwargs=None, ctrl_cls=None, behaviour_endpoint=None):
        lidar = lidar and rig.lidar is not None   # a rig without lidar gives an autonomy loop without one
        from humanoid_arc_bme.onboard.nav.obstacle_stage import (RECOMMENDED_CAP_FLIP_S, RECOMMENDED_CAP_FLIP_TICKS, RECOMMENDED_CONFIRM_FRAMES,
                                                                       RECOMMENDED_CONFIRM_S, RECOMMENDED_WALK_HOLD_S, ObstacleStage)
        from humanoid_arc_bme.onboard.pipeline.runner import RunnerClearance
        from humanoid_arc_bme.onboard.runtime.autonomy_main import build_arm, build_autonomy
        from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController
        from humanoid_arc_bme.onboard.runtime.operator import load_operator_limits
        from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime, RuntimeConfig
        from humanoid_arc_bme.onboard.runtime.path_follow import load_nav
        from humanoid_arc_bme.onboard.runtime.runlog import RunLog
        from humanoid_arc_bme.onboard.paths import CONFIG_DIR

        self.sim, self.robot, self.rig = sim, robot, rig
        clock = lambda: sim.t                                           # noqa: E731 - everything below lives on simulation time
        wall0 = time.time()
        limits = load_limits(os.environ.get("G1_SIM_LIMITS") or DEFAULT_LIMITS)   # G1_SIM_LIMITS: a limits file for the live sim UI (default unchanged)
        self.io = SimRobotIO(sim)
        self.transport = deploy_transport
        kw = dict(ctrl_kwargs or {})
        # 2026-11-28 command audit: the sim controller uses the SAME walk dead band / hysteresis as the robot (config/robot_runtime.yaml groot:
        # min_walk_speed 0.3, walk_hysteresis 0.3 / 0.1, hold 1.5 s); it used min_walk_speed 0 (every 0.03 m/s ramp tick was sent as a walk).
        # A caller (a scenario that needs the old behaviour) passes min_walk_speed / walk_hysteresis in ctrl_kwargs explicitly.
        import yaml
        gcfg = (yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text()) or {}).get("groot") or {}
        kw.setdefault("min_walk_speed", float(gcfg.get("min_walk_speed", 0.3)))
        if gcfg.get("walk_hysteresis"):
            kw.setdefault("walk_hysteresis", gcfg["walk_hysteresis"])
        # facing_resync follows the robot config (groot.facing_resync, shipped true); a caller overrides it with ctrl_kwargs={"facing_resync": False}.
        # (It only acts with yaw0 known, i.e. a controller built with facing_state_path.)
        kw.setdefault("facing_resync", bool(gcfg.get("facing_resync", False)))
        if ctrl_cls is None:                                               # plain controller = the stand-in / WBC receivers: STACK order (the onboard
            kw.setdefault("upper_body_order", "ours")                      # class default became "sonic" on 2026-11-26; SONIC passes its own subclass)
        self.ctrl = (ctrl_cls or GrootPlannerController)(deploy_transport, enabled=True, threaded=False, clock=clock, limits=limits, **kw)
        # Manual driving (UI teleop, waypoints) passes the runtime's obstacle stage, which needs a distance source: the pipeline runner's own
        # clearance ahead (camera + lidar + memory). Without it the stage reports NO SENSOR and walks the robot into a wall at the S1 speed.
        # No rear sensor: reversing is refused. `self.stack` is set below; the callable reads it lazily.
        self.obstacle = obstacle if obstacle is not None else ObstacleStage(
            distance=RunnerClearance(lambda: self.stack.runner, clock=lambda: sim.t), no_sensor_speed=float(limits.base_vel_max[0]),
            memory_confirm_frames=RECOMMENDED_CONFIRM_FRAMES, memory_confirm_s=RECOMMENDED_CONFIRM_S,
            cap_flip_ticks=RECOMMENDED_CAP_FLIP_TICKS, cap_flip_s=RECOMMENDED_CAP_FLIP_S, walk_hold_s=RECOMMENDED_WALK_HOLD_S)
        nav, self.nav_why = load_nav("humanoid_arc_bme.onboard.nav.runtime_hook", {}, clock)
        self.rt = OperatorRuntime(self.io, {"groot": self.ctrl}, _sim_op_limits(load_operator_limits(os.environ.get("G1_SIM_LIMITS") or DEFAULT_LIMITS, limits.base_vel_max)), SafetyLayer(limits, Watchdog(0.1)),
                                  RunLog(run_dir, wall=lambda: wall0 + sim.t), cfg=(RuntimeConfig.from_dict(yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())) if os.environ.get("G1_SIM_ROBOT_CONFIG") == "1" else RuntimeConfig()), nav=nav, default_controller="groot",
                                  clock=clock, wall=lambda: wall0 + sim.t, sleep=lambda s: None, disk_free=lambda p: 1e12, obstacle=self.obstacle)
        if os.environ.get("G1_SIM_ROBOT_CONFIG") == "1":      # the live sim UI with the robot's own runtime settings (robot_runtime.yaml: deadman inhibit, obstacle_stage ...)
            _ro = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text()) or {}
            if _ro.get("obstacle_stage") and hasattr(self.obstacle, "mode"):
                from humanoid_arc_bme.onboard.nav.obstacle_stage import configure
                configure(self.obstacle, _ro["obstacle_stage"])
        ramp_start = self.ctrl.wh_start if self.ctrl.wh_enabled else float(self.ctrl.min_walk_speed or 0.0)
        if gcfg.get("walk_start_floor", True) and ramp_start > 0.0:      # walk start without the 0.03 m/s ramp (same rule as the robot's cli)
            self.rt.sup.ramp.start_floor = ramp_start
        if hasattr(self.rt.obstacle, "walk_min_mps") and ramp_start > 0.0:
            self.rt.obstacle.walk_min_mps = max(0.3, ramp_start)
        self.localizer = localizer if localizer is not None else TruthLocalizer(robot)
        cfg = sim_autonomy_config(autonomy_yaml)
        over = mounts.autonomy_overrides("sim_sonic" if ctrl_cls is not None else "sim")       # ctrl_cls is only passed for the SONIC deploy                         # geometry comes from the one mounts file, never from autonomy.yaml
        cfg.update({"pelvis_height_m": over["pelvis_height_m"], "camera": {**cfg["camera"], **over["camera"]}, "lidar": {**cfg.get("lidar", {}), **over["lidar"]}})
        if not lidar:
            cfg["lidar"]["enabled"] = False                            # else build_autonomy falls back to the robot's ROS LivoxSource
            cfg.setdefault("runner", {})["camera_obstacles"] = True    # a rig without lidar is camera-only: the camera is then the obstacle sensor (the runner refuses to build with neither)
        print(f"[session] SAFETY obstacle sensors: {'lidar + camera' if lidar else 'camera only (this rig has no lidar)'}; operator runtime config: "
              f"{'config/robot_runtime.yaml (as the robot)' if os.environ.get('G1_SIM_ROBOT_CONFIG') == '1' else 'sim defaults (G1_SIM_ROBOT_CONFIG=1: robot_runtime.yaml)'}; "
              f"limits: {os.environ.get('G1_SIM_LIMITS') or DEFAULT_LIMITS}", flush=True)
        if behaviour_endpoint:                                          # the behaviour supervisor runs: the stack reports grab / walk to it (autonomy config `behaviour`)
            cfg["behaviour"] = {"endpoint": behaviour_endpoint}
        self.cfg = cfg
        camera = _Source(lambda: (rig.rgb("d435"), rig.depth("d435")))
        lidar_src = _Source(rig.lidar_frame) if lidar else None
        hands = _HandFeed(sim)
        self.loop = build_autonomy(self.rt, cfg, controller=None, camera=camera, lidar=lidar_src, localizer=self.localizer, hands=hands,
                                   semantics=semantics, arm=build_arm() if arm_tasks else None)
        self.loop.clock = clock
        self.stack = self.loop.stack
        # SIM EXPERIMENT (opt-in, owner decision 2026-12-13; defaults unchanged): door-width gate, in-place turn clearance, blind short reverse.
        #   G1_SIM_GATE_HALF_WIDTH  m, the gate's corridor half width (runner footprint_half_width_m, default 0.37)
        #   G1_SIM_TURN_CLEARANCE   m, a turn is blocked only by something closer than this (runner + stage turn_clearance_m, default 0.45)
        #   G1_SIM_REVERSE=1        the rear reading becomes a fixed 0.5 m (NO rear sensor exists: a blind, hold-to-run reverse, capped by the stage's own speed rule)
        #   G1_SIM_ARM_MASK_RADIUS  m, lidar and camera returns this close to the arm skeleton are the robot's own arms/hands (config 0.10; the live sim
        #                           flagged the swinging Dex3 hands while walking)
        _gw, _tc, _ar = os.environ.get("G1_SIM_GATE_HALF_WIDTH"), os.environ.get("G1_SIM_TURN_CLEARANCE"), os.environ.get("G1_SIM_ARM_MASK_RADIUS")
        if _gw or _tc or _ar:
            import dataclasses as _dc
            _kw = {**({"footprint_half_width_m": float(_gw)} if _gw else {}), **({"turn_clearance_m": float(_tc)} if _tc else {}),
                   **({"lidar_arm_radius_m": float(_ar), "camera_arm_radius_m": float(_ar)} if _ar else {})}
            self.stack.runner.cfg = _dc.replace(self.stack.runner.cfg, **_kw)
            if _tc and hasattr(self.obstacle, "turn_clearance_m"):
                self.obstacle.turn_clearance_m = float(_tc)
        # G1_SIM_MEMORY_RELEASE_S / G1_SIM_MEMORY_RELEASE_MIN_M: the stage's existing far-reading release (a remembered point goes when the LIVE fused reading
        # stayed clear/farther for this long). Robot config: 3.0 s and only for points >= 0.40 m (nearer is the camera's blind zone). Owner decision
        # 2026-12-13: also release nearer points after 1.5 s of live clear (a low box the lidar loses up close could be forgotten). Defaults unchanged.
        for _env, _attr in (("G1_SIM_MEMORY_RELEASE_S", "memory_release_s"), ("G1_SIM_MEMORY_RELEASE_MIN_M", "memory_release_min_m")):
            if os.environ.get(_env) and hasattr(self.obstacle, _attr):
                setattr(self.obstacle, _attr, float(os.environ[_env]))
        if os.environ.get("G1_SIM_REVERSE") == "1":
            _front = self.obstacle.distance

            class _BlindRear:
                heading_aware = getattr(_front, "heading_aware", False)

                def __call__(self, direction):
                    return 0.5 if direction < 0 else _front(direction)

                def why(self, direction=1):
                    return None if direction < 0 else _front.why(direction)

                def __getattr__(self, name):
                    return getattr(_front, name)
            self.obstacle.distance = _BlindRear()
        self.mode, self.held, self.teleop = "ros", True, (0.0, 0.0, 0.0)
        self.external_heartbeat = False        # True: a UI sends the operator's heartbeat (hold-to-run) itself, as on the robot
        self.tick_ms: list[float] = []
        self.heartbeat_errors: list[str] = []
        sim.every(1.0 / CONTROL_HZ, lambda s: self.rt.tick())
        sim.every(1.0 / STACK_HZ, self._stack_tick)

    def _stack_tick(self, _sim) -> None:
        a = time.perf_counter()
        if not self.external_heartbeat:
            try:                                                        # the operator's side: the UI heartbeat with the HOLD input
                vx, vy, wz = self.teleop
                self.rt.heartbeat({"mode": self.mode, "held": self.held, "vx": vx, "vy": vy, "wz": wz})
            except Exception as exc:  # noqa: BLE001 - a refused heartbeat is data for the scenario, not a crash
                self.heartbeat_errors.append(f"{type(exc).__name__}: {exc}"[:120])
        self.loop.tick()
        self.tick_ms.append((time.perf_counter() - a) * 1e3)

    # ------------------------------------------------------------------ the operator
    def arm(self) -> tuple[bool, str]:
        """Request and confirm arming, as the UI does; then one released heartbeat (the runtime wants a neutral input first)."""
        code = self.rt.request_arm()["code"]
        ok, why = self.rt.confirm_arm(f"ARM {code}")
        self.rt.heartbeat({"mode": self.mode, "held": False})          # heartbeat only: a second stack tick at the same stamp would (rightly)
        return ok, why                                                  # latch the pipeline runner's `bad_stamp` stop

    def say(self, text: str):
        return self.loop.say(text)

    def run(self, seconds: float, until=None) -> bool:
        """Advance up to `seconds`; stop early when `until(self)` is true (checked at the stack rate). Returns whether it was."""
        end = self.sim.t + seconds
        while self.sim.t < end:
            self.sim.advance(1.0 / STACK_HZ)
            if until is not None and until(self):
                return True
        return False

    def status(self) -> dict:
        st, rs = self.stack.executor.status, self.rt.status()
        return {"t": round(self.sim.t, 2), "task": {"state": st.state, "phase": st.phase, "message": st.message, "command": st.command},
                "safety": self.stack.safety, "reasons": list(self.stack.reasons), "armed": bool(self.rt.sup.armed), "fault": self.rt.fault,
                "last_cmd": [round(float(v), 3) for v in self.rt.last_cmd], "autonomy_error": self.loop.last_error, "runtime_state": rs.get("state")}


class _Source:
    """An object with `latest()`: what SensorHub asks every sensor source for."""

    def __init__(self, fn):
        self.latest = fn


class _HandFeed:
    """The simulated Dex3 hand feed (onboard/sensors/hub.HandFeed): joint positions and measured joint torque, as the robot's HandState_ gives them."""

    def __init__(self, sim):
        self.sim = sim

    def latest(self):
        st = self.sim.state
        return None if st is None else (tuple(map(float, st.hands_q[0])), tuple(map(float, st.hands_q[1])))

    def latest_tau(self):
        st = self.sim.state
        return None if st is None else (tuple(map(float, st.hands_tau[0])), tuple(map(float, st.hands_tau[1])))
