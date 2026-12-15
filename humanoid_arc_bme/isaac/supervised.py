"""Isaac run in which the behaviour supervisor owns SONIC (humanoid_arc_bme/behaviour, docs/behaviour_chain.md), as on the robot.

Isaac is only physics, the world and (optionally) the sensors, stack and web page. The supervisor is a separate process
(`python -m humanoid_arc_bme.behaviour run --sim-loopback`): it spawns the patched SONIC deploy behind its gates, runs the get-up, the
hand-over, the fall guard and the reflex. Both entry points use this module: `standup/sim/sup_chain.py` (headless harness that plays the
operator) and `scripts/isaac/sim_ui.py --behaviour` (the web page is the operator).

Contracts
- ports: one `Ports` block (four consecutive TCP ports on loopback: the deploy's own output, the supervisor's control socket, the gateway
  input, SONIC's input). The runtime's planner messages go to the gateway input, which forwards them to SONIC only in state SONIC.
- the simulated robot's rt/lowstate is published at 200 Hz (`finish_world`: the get-up runner's precheck needs >= 100/s).
- `stage_hook` runs before the physics views exist (Bench's `setup_hook`), `finish_world` after the Bench is built.
- everything started here is stopped by its own handle (Popen object / recorded pid), never by a name pattern.
SIM ONLY: the floor slabs are made 1 m thick, a robot lying on its side is turned onto its back by `spawn_lying` (teleport).
"""
from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOWSTATE_DECIM = 1                                      # physics steps per rt/lowstate (200 Hz)
FLOOR_FRICTION = 1.0                                    # static = dynamic, combine "min": what the get-up plans were fitted on


@dataclass(frozen=True)
class Ports:
    """The four loopback TCP ports of one supervised run (consecutive from `deploy_out`)."""
    deploy_out: int        # the deploy's own ZMQ output (--zmq-out-port); not 5557, which a second deploy would take
    control: int           # the supervisor's REP socket (get-up, stop, damp, status ...)
    input: int             # the gateway's SUB: the runtime's PUB connects here
    sonic: int             # SONIC's input: the gateway's PUB, the deploy connects

    @classmethod
    def from_base(cls, base: int) -> "Ports":
        return cls(base, base + 1, base + 2, base + 3)

    @property
    def control_endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.control}"

    @property
    def input_endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.input}"

    def busy(self) -> list[int]:
        """The ports something already listens on (a bind test with SO_REUSEADDR, as ZMQ binds: a TIME_WAIT leftover does not count)."""
        out = []
        for p in (self.deploy_out, self.control, self.input, self.sonic):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    s.bind(("127.0.0.1", p))
                except OSError:
                    out.append(p)
        return out


class SupervisorLink:
    """The control socket seen from the simulator process: a daemon thread polls `status` (so the simulator's step never waits on ZMQ)
    and `submit` sends one request without blocking. `pids` = every deploy pid the supervisor reported, in order of appearance."""

    def __init__(self, endpoint: str, poll_s: float = 0.2):
        from humanoid_arc_bme.behaviour.client import BehaviourClient
        self._client = BehaviourClient(endpoint, timeout_s=1.0)
        self.status: dict | None = None                 # the newest answer that carried a state
        self.status_t = 0.0                             # wall time of that answer
        self.pids: list[int] = []
        self._stop = threading.Event()
        self._poll_s = poll_s
        threading.Thread(target=self._poll, name="supervisor-link", daemon=True).start()

    def _poll(self) -> None:
        while not self._stop.wait(self._poll_s):
            st = self._client.status()
            if st.get("state"):
                self.status, self.status_t = st, time.time()
                pid = (st.get("sonic") or {}).get("pid")
                if pid and int(pid) not in self.pids:
                    self.pids.append(int(pid))

    @property
    def state(self) -> str | None:
        return (self.status or {}).get("state")

    def submit(self, op: str, **fields) -> dict:
        """Send one request from its own thread. Returns a box: {"done": False} until the reply arrives, then {"done": True, "rep": reply}."""
        box = {"done": False}

        def run() -> None:
            box["rep"] = self._client.request(op, **fields)
            box["done"] = True
        threading.Thread(target=run, name=f"supervisor-{op}", daemon=True).start()
        return box

    def close(self) -> None:
        self._stop.set()
        self._client.close()


RENDER_STATES = ("SONIC", "POLICY_HOLD")                 # supervisor states in which sensor frames may be drawn (see SupervisedDeploy.sensors_allowed)


class SupervisedDeploy:
    """What `Bench` holds in place of `SonicDeploy` when the supervisor owns SONIC: the same small surface (`on_message`, `running`, `status`),
    but the runtime's planner messages go to the supervisor's gateway input. `epoch` counts the deploys the supervisor has started: every
    deploy is a new heading frame, which `LiveSim` answers with a disarm and `confirm_deploy_restarted`."""
    restart_notice = "SONIC was (re)started by the supervisor: a new heading frame. Re-arm before commanding the robot."

    def __init__(self, ports: Ports):
        from humanoid_arc_bme.onboard.runtime.groot_controller import ZmqPubTransport
        self.tx = ZmqPubTransport(ports.input_endpoint, connect=True)
        self.link = SupervisorLink(ports.control_endpoint)
        self.sent = 0

    @property
    def epoch(self) -> int:
        return len(self.link.pids)

    @property
    def sensors_allowed(self) -> bool:
        """Draw sensor frames only while SONIC owns the robot. A frame stalls the physics for tens of ms of wall time; the get-up runner and the
        fall guard treat a silent rt/lowstate for more than 0.1 s as a fault (layout safety.stale_s), and SONIC tolerates it only sparsely.
        Callers set `sim.render_paused = not deploy.sensors_allowed` before each step; the page keeps the last frames meanwhile."""
        return self.link.state in RENDER_STATES

    @property
    def running(self) -> bool:                           # the supervisor owns the deploy: its state is the behaviour panel's business
        return True

    def status(self) -> dict:
        return {"running": True, "exited": False, "mode": "supervised", "pid": self.link.pids[-1] if self.link.pids else None, "sent": self.sent}

    def on_message(self, raw: bytes, now: float) -> None:
        self.sent += 1
        self.tx.send(raw)

    def close(self) -> None:
        self.link.close()
        self.tx.close()


# ---------------------------------------------------------------------------------------------------------- the world around the robot
def stage_hook(floor_thick: float):
    """`Bench(setup_hook=...)`: contact reports on every robot body, the arm / thigh / waist colliders `g1.usd` lacks, thick floor slabs."""
    def hook(bench) -> None:
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        from humanoid_arc_bme.isaac.colliders import add_extra_colliders
        stage = omni.usd.get_context().get_stage()
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(bench.robot.prim_path) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
        add_extra_colliders(stage, bench.robot.prim_path)
        for p in stage.Traverse():
            if "/Structure/Floors/" in str(p.GetPath()) and p.GetTypeName() == "Cube":
                ops = UsdGeom.Xformable(p).GetOrderedXformOps()
                m = Gf.Matrix4d(ops[0].Get())
                m[2][2], m[3][2] = float(floor_thick), -0.5 * float(floor_thick)      # top face stays at z = 0
                ops[0].Set(m)
    return hook


def finish_world(bench) -> None:
    """After the Bench is built: rt/lowstate at 200 Hz, self collisions on, friction 1.0 (combine min) on every collider."""
    import numpy as np
    import omni.usd
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade

    bench.sim.decim = LOWSTATE_DECIM
    bench.robot.art.set_enabled_self_collisions(np.array([True]))
    stage = omni.usd.get_context().get_stage()
    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/SupFloorMat"))
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr(FLOOR_FRICTION), mapi.CreateDynamicFrictionAttr(FLOOR_FRICTION), mapi.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def _qmul(a, b):
    import numpy as np
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def spawn_lying(bench, xy, yaw: float, rng) -> None:
    """Put the robot on its back at `xy`, heading `yaw`, in the back get-up plan's first pose (+- 0.05 rad per joint), then settle 10 ms."""
    import numpy as np
    from humanoid_arc_bme.behaviour import plans as P

    robot, art, sim = bench.robot, bench.robot.art, bench.sim
    back = P.load_plan(P.BACK_PLAN)
    lim = np.asarray(art.get_dof_limits()).reshape(-1, len(robot.dof_names), 2)[0][robot.i_motor]
    qa = np.zeros(len(robot.dof_names))
    qa[robot.i_motor] = np.clip(np.asarray(back.traj["q_ref"][0], float) + rng.uniform(-0.05, 0.05, 29), lim[:, 0], lim[:, 1])
    pt = -math.pi / 2
    q = _qmul(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]), np.array([math.cos(pt / 2), 0, math.sin(pt / 2), 0]))
    for z in (1.0, None):                                # first high up, then just above the floor from the posed links
        if z is None:
            z = 1.0 - float(np.min(np.asarray(art._physics_view.get_link_transforms())[0][:, 2])) + 0.04
        art.set_world_poses(np.array([[xy[0], xy[1], z]]), q[None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))
        sim.advance(0.01)


# ---------------------------------------------------------------------------------------------------------- the supervisor process
def sim_config(ports: Ports, sup_dir: Path, domain: int, deploy_dir: str, deploy_ld: str, overrun_factor: float = 0.0) -> dict:
    """The supervisor's config for a simulated run (JSON is YAML). `domain`: the simulator's private DDS domain (`bench.link.domain`); it names the
    supervisor's host lock (one supervisor per domain, so parallel Isaac instances do not refuse each other) and reaches the child's environment.
    `overrun_factor` > 0: the get-up runner's loop-overrun factor, SIM ONLY on a
    loaded shared PC (layout 2.0: one period > 3 dt or 3 > 2 dt = fault); 0 = the layout as pinned."""
    cfg = {"iface": "lo", "domain": int(domain), "run_dir": str(sup_dir), "control_endpoint": ports.control_endpoint, "sonic_input_endpoint": ports.input_endpoint,
           "sonic": {"deploy_dir": deploy_dir, "zmq_port": ports.sonic, "ld_library_path": deploy_ld, "exclusive_host": False,
                     "extra_args": ["--disable-crc-check", "--zmq-out-port", str(ports.deploy_out)]},
           "supervisor": {"auto_getup": False}, "fall_guard": {"cfg": {"tilt_step": 15}}}
    if overrun_factor:
        cfg["getup_layout_overrides"] = {"safety": {"overrun_factor": overrun_factor}}
    return cfg


def start_supervisor(cfg: dict, run_dir: Path, python_sh: str) -> subprocess.Popen:
    """Start `python -m humanoid_arc_bme.behaviour run --sim-loopback` under Isaac's python.sh in its own session (log: run_dir/supervisor.log,
    pid: run_dir/supervisor.pid). The simulator must be stepping (or about to): the supervisor waits for rt/lowstate."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "behaviour_sim.yaml").write_text(json.dumps(cfg, indent=1))
    dds_paths = list(filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.environ.get("ARC_DEPS", str(REPO / ".deps")), str(REPO), *dds_paths])
    env["LD_LIBRARY_PATH"] = os.environ.get("ARC_DDS_LD", "")
    env["HUMANOID_ARC_DDS_DOMAIN"] = str(cfg["domain"])
    with open(run_dir / "supervisor.log", "w") as log:
        sup = subprocess.Popen([python_sh, "-m", "humanoid_arc_bme.behaviour", "run", "--config", str(run_dir / "behaviour_sim.yaml"), "--sim-loopback"],
                               cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (run_dir / "supervisor.pid").write_text(str(sup.pid))
    return sup


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_supervisor(sup: subprocess.Popen, term_wait_s: float = 5.0, step=lambda: time.sleep(0.1)) -> bool:
    """SIGTERM to the supervisor's process group (python.sh + its python; the deploy has its own session). Is the group still alive after
    `term_wait_s`, it gets SIGKILL. `step` is called while waiting (a simulator keeps stepping so the supervisor still sees rt/lowstate).
    Returns whether SIGKILL was needed. Idempotent."""
    def alive() -> bool:
        sup.poll()                                       # reap the group leader: a zombie keeps its group "alive"
        return group_alive(sup.pid)
    if alive():
        os.killpg(sup.pid, signal.SIGTERM)
    w0 = time.time()
    while alive() and time.time() - w0 < term_wait_s:
        step()
    killed = alive()
    if killed:
        os.killpg(sup.pid, signal.SIGKILL)
        sup.wait(5)
    return killed


def shutdown_supervisor(sup: subprocess.Popen, link: SupervisorLink, step, damp_wait_s: float = 35.0, term_wait_s: float = 15.0) -> bool:
    """End a run cleanly: while SONIC owns the robot, ask the supervisor to damp and wait until it settles (SIGTERM alone is an operator stop
    that leaves SONIC balancing), then `stop_supervisor`. `step()` advances the simulator a little (it must keep publishing rt/lowstate).
    Returns whether SIGKILL was needed."""
    if link.state in ("SONIC", "POLICY_HOLD"):
        box = link.submit("damp")
        w0 = time.time()
        while time.time() - w0 < damp_wait_s and not (box["done"] and link.state in ("SETTLE", "LYING")):
            step()
    return stop_supervisor(sup, term_wait_s, step)


def supervisor_summary(sup_dir: Path) -> dict:
    """The newest run folder's summary.json of the supervisor (written when its loop ends): counters, unsafe_writes, loop (max_period_s,
    n_over_2dt, max_tick_s), state. {} when there is none."""
    files = sorted(Path(sup_dir).glob("*/summary.json"))
    return json.loads(files[-1].read_text()) if files else {}


def kill_deploys(pids, sonic_port: int) -> list[int]:
    """SIGKILL the deploys the supervisor reported that still run, each re-identified by its command line (the deploy binary with this run's
    private SONIC port), so a recycled pid is never touched. Returns the pids killed."""
    out = []
    for p in pids:
        try:
            argv = open(f"/proc/{int(p)}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"g1_deploy_onnx_ref") for a in argv) and str(sonic_port).encode() in argv:
            os.kill(int(p), signal.SIGKILL)
            out.append(int(p))
    return out
