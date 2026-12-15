"""Physics and rendering in two processes, so the sensors can run at their own rate without stalling the controller.

The real GR00T deploy runs on the wall clock at 50 Hz. Camera and lidar renders stall the simulation loop for tens of milliseconds, which
the deploy does not tolerate (measured: an 80 ms stall every 0.17 s makes the robot fall; 30 ms every 0.17 s does not). So:

  P (physics process)   the scene, the simulated G1 with its DDS link to the deploy, NO sensors and no rendering: smooth wall-paced physics.
                        Publishes the robot's state over ZMQ (`StatePublisher`) and takes control messages (planner messages for the deploy,
                        reset, restart) from the other side.
  R (render process)    the same scene and robot asset, the sensor rig, the onboard stack and the web UI. The robot is posed from P's state
                        every physics step (`RemoteG1Sim`): it does not simulate the robot, it shows it. Planner messages go to P
                        (`RemoteDeploy`), which hands them to the deploy.

Loopback only. The state stream is read-only data (fixed float layout, no pickle). Control messages must carry the token written to the link
file (mode 600), so another local user cannot command the robot.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import time
from pathlib import Path

import numpy as np

from humanoid_arc_bme.isaac.lowlevel import LoopbackLink
from humanoid_arc_bme.isaac.pose_interp import SampleBuffer
from humanoid_arc_bme.isaac.sim import G1Sim
from humanoid_arc_bme.isaac.supervised import RESTART_NOTICE, Ports

HEAD = 20           # t, running, passive, ready, exited, pos(3), quat(4), vel(6) = 1+4+3+4+6 -> 18, [18] = deploy epoch, padded to 20
STALE_S = 0.5       # R: no state from P for this long (wall) = the robot's state is lost


def _bind_port(sock, port: int | None = None) -> int:
    if port:
        sock.bind(f"tcp://127.0.0.1:{port}")
        return port
    return sock.bind_to_random_port("tcp://127.0.0.1")


class StatePublisher:
    """P side: PUB socket for the robot state, PULL socket for control messages (token checked)."""

    def __init__(self, robot, link_file: str, supervisor=None):
        """`supervisor`: the `supervised.Ports` when the behaviour supervisor owns SONIC in this process; the link file tells the render process."""
        import zmq
        self.ctx = zmq.Context.instance()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.setsockopt(zmq.LINGER, 0)
        self.state_port, self.ctrl_port = _bind_port(self.pub), _bind_port(self.pull)
        self.token = secrets.token_urlsafe(16)
        self.robot = robot
        info = {"state_port": self.state_port, "ctrl_port": self.ctrl_port, "token": self.token, "n_dof": len(robot.dof_names),
                "supervisor": None if supervisor is None else supervisor.to_dict()}
        fd = os.open(link_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(info, f)
        self.rejected = 0
        self.epoch = 0               # counts the deploy restarts P did by itself (DEPLOY_LOST): R must reset its facing / disarm

    def publish(self, t: float, deploy) -> None:
        art = self.robot.art
        pos, quat = art.get_world_poses()
        vel = art.get_velocities()[0]
        q, dq = art.get_joint_positions()[0], art.get_joint_velocities()[0]
        st = deploy.status()
        head = np.zeros(HEAD)
        head[0:5] = (t, float(st["running"]), float(self.robot.passive), float(getattr(deploy, "booted", False)), float(st["exited"]))
        head[18] = float(self.epoch + int(getattr(deploy, "epoch", 0)))      # + the deploys a supervisor has started (SupervisedDeploy.epoch)
        head[5:8], head[8:12], head[12:18] = np.asarray(pos[0], float), np.asarray(quat[0], float), np.asarray(vel, float)
        self.pub.send(np.concatenate([head, np.asarray(q, float), np.asarray(dq, float)]).astype("<f8").tobytes(), 0)

    def poll_control(self) -> list[dict]:
        import zmq
        out = []
        while True:
            try:
                tok, body = self.pull.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return out
            if tok.decode(errors="replace") != self.token:
                self.rejected += 1
                continue
            try:
                m = json.loads(body)
            except ValueError:
                continue
            if m.get("type") == "planner":
                m["raw"] = base64.b64decode(m["raw"])
            out.append(m)

    def close(self) -> None:
        self.pub.close(0)
        self.pull.close(0)


class RemoteDeploy:
    """R side stand-in for the deploy object: the same small surface `DeployStandIn` and `SonicDeploy` have."""

    def __init__(self, link_file: str, wait_s: float = 600.0):
        import zmq
        t0 = time.time()
        while not Path(link_file).exists() and time.time() - t0 < wait_s:
            time.sleep(0.5)
        time.sleep(0.2)
        info = json.loads(Path(link_file).read_text())
        self.info, self.token = info, info["token"].encode()
        self.ctx = zmq.Context.instance()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(f"tcp://127.0.0.1:{info['state_port']}")
        self.push = self.ctx.socket(zmq.PUSH)
        self.push.setsockopt(zmq.LINGER, 0)
        self.push.connect(f"tcp://127.0.0.1:{info['ctrl_port']}")
        self.n_dof = int(info["n_dof"])
        self.supervisor = None if not info.get("supervisor") else Ports(**info["supervisor"])     # the supervisor owns SONIC in the physics process
        if self.supervisor is not None:
            self.restart_notice = RESTART_NOTICE
        self.last = None             # (array, wall receive time)
        self.sent = 0

    def poll(self):
        """Newest state message, or None; keeps the last one in `self.last`."""
        import zmq
        got = None
        while True:
            try:
                got = self.sub.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
        if got is not None:
            a = np.frombuffer(got, "<f8")
            if a.size == HEAD + 2 * self.n_dof:
                self.last = (a, time.perf_counter())
        return self.last

    def _send(self, body: dict) -> None:
        self.push.send_multipart([self.token, json.dumps(body).encode()])

    @property
    def epoch(self) -> int:
        """Number of deploy restarts the physics process did on its own (the robot was put back at home); 0 from an older physics process."""
        return 0 if self.last is None else int(self.last[0][18])

    @property
    def fresh(self) -> bool:
        return self.last is not None and time.perf_counter() - self.last[1] < STALE_S

    @property
    def running(self) -> bool:
        return self.fresh and bool(self.last[0][1])

    @property
    def ready(self) -> bool:
        return self.fresh and bool(self.last[0][3])

    def status(self) -> dict:
        a = None if self.last is None else self.last[0]
        return {"running": self.running, "exited": bool(a is not None and a[4]), "mode": "sonic", "remote": True, "sent": self.sent}

    def on_message(self, raw: bytes, now: float) -> None:
        self.sent += 1
        self._send({"type": "planner", "raw": base64.b64encode(raw).decode()})

    def reset_pose(self, pose) -> None:
        self._send({"type": "reset", "pose": [float(v) for v in pose]})

    def restart(self) -> None:
        self._send({"type": "restart"})

    def reboot(self, timeout_s: float = 600.0) -> dict:
        """A fresh deploy in the physics process (as SonicDeploy.reboot): wait until it has gone down and is ready again."""
        t0 = time.time()
        self._send({"type": "reboot"})
        went_down = False
        while time.time() - t0 < timeout_s:
            self.poll()
            if self.fresh:
                if not self.ready:
                    went_down = True
                elif went_down:
                    return {"remote_reboot_s": round(time.time() - t0, 1)}
            time.sleep(0.02)
        raise RuntimeError("the physics process did not restart the deploy")

    def send_door(self, door_id: str, angle: float) -> None:
        self._send({"type": "door", "id": str(door_id), "angle": float(angle)})

    def wait_ready(self, timeout_s: float = 600.0) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            self.poll()
            if self.ready:
                return {"remote_ready_after_s": round(time.time() - t0, 1)}
            time.sleep(0.1)
        raise RuntimeError("the physics process did not become ready")

    def close(self) -> None:
        self.sub.close(0)
        self.push.close(0)


class RemoteG1Sim(G1Sim):
    """G1Sim whose robot is driven by the physics process: every physics step the robot is posed from the newest state. Nothing is simulated for
    the robot here; the sensors, the stack and the UI see it where the physics process has it. Simulated time runs on this process's own clock
    (wall-paced when `realtime`, `G1Sim._pace`); the stack's state goes stale (None) when the physics process stops sending.
    The shown robot is the physics process's state INTERPOLATED to this process's own simulation time (`pose_interp.SampleBuffer`, `delay_s` behind
    the newest sample; 0 = the newest sample as it is): the motion in a recorded video is then continuous whatever the sample phase or a render stall."""

    def __init__(self, world, robot, remote: RemoteDeploy, rig=None, physics_hz=None, control_hz=None, realtime: bool = False, delay_s: float = 0.04):
        kw = {k: v for k, v in (("physics_hz", physics_hz), ("control_hz", control_hz)) if v is not None}
        super().__init__(world, robot, link=LoopbackLink(), controller=None, rig=rig, realtime=realtime, **kw)
        self.remote = remote
        self.buf = SampleBuffer(delay_s=delay_s) if delay_s > 0 else None
        try:                                                      # nothing here should push the shown robot around
            n = len(robot.art.body_names)
            robot.art.set_body_disable_gravities(np.ones((1, n), dtype=bool))
        except Exception:  # noqa: BLE001
            pass

    def _apply_remote(self) -> None:
        got = self.remote.poll()
        if got is None:
            return
        a = got[0]
        n = self.remote.n_dof
        vec = a[5:18]                                             # pos(3) quat(4) vel(6), then the joints and their velocities
        if self.buf is not None:
            self.buf.push(a[0], np.concatenate([vec, a[HEAD:]]))
            shown = self.buf.at(self.t)
            vec, jv = shown[:13], shown[13:]
        else:
            jv = a[HEAD:]
        art = self.robot.art
        art.set_world_poses(vec[0:3][None], vec[3:7][None])
        art.set_velocities(vec[7:13][None])
        art.set_joint_positions(jv[:n][None])
        art.set_joint_velocities(jv[n:][None])
        self.robot._passive = bool(a[2])

    def _before_physics(self, _step_size) -> None:
        self._apply_remote()
        for k, fn in self._every:
            if self.n % k == 0:
                fn(self)
        if self.n % self.decim == 0:
            if self.remote.fresh:
                self.state, self.sim_state = self.robot.state(self.t, self.dt * self.decim)
            else:
                self.state = None                                 # the stack sees a lost rt/lowstate
        if self.rig is not None:
            self.rig.sample_imu(self.t, self.dt)
        self.n += 1
        self.t = self.n * self.dt
        if self.realtime:
            self._pace()                                            # the same wall pacing as G1Sim: sleeps when ahead, slips (never sprints) when behind
