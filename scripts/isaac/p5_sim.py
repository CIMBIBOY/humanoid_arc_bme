"""P5 (sim): turn swing clearance and braking under the real SONIC deploy. Adapted from sonic_gait_test.py. ORIGINAL DOC: SONIC gait test: how the real GEAR-SONIC deploy walks, stops and turns in Isaac, driven by planner messages sent straight to the deploy
(no onboard controller in the loop except the start command). Flat floor (house3 floors, walls and objects switched off), free pelvis, one deploy.
Measured with the PhysX tensor view (articulation root transforms/velocities), 20 Hz samples; speeds are a 0.5 s moving average of the pelvis
position difference (plus along-heading distances). Simulation only: this is NOT the real robot.

python.sh scripts/isaac/sonic_gait_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --exps 1,3 --repeats 3 --out gait_a.json
Experiments: 1 speed ramp, 2 start from rest, 3 braking, 4 turn in place, 5 diagonal + arcs, 6 heading hold 6 m, 7 mid-walk correction, 0 smoke."""
from __future__ import annotations

import argparse, json, math, os, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--exps", default="1,3")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--walk-mode", type=int, default=1, help="planner mode used for walking: 1 slow walk (0.1-0.8 m/s), 2 walk")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--exp2-speeds", default="0.3,0.35,0.4,0.5", help="commands for experiment 2 (start from rest)")
ap.add_argument("--budget-s", type=float, default=1e9, help="stop starting new runs after this much wall time")
ap.add_argument("--parts", default="a,b")
ap.add_argument("--nA", type=int, default=1)
ap.add_argument("--nB", type=int, default=5)
ap.add_argument("--dists", default="0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("p5_sim", lidar=False)
DT = 0.05
D2R = math.pi / 180.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main() -> dict:
    import numpy as np
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.runtime.groot_controller import build_planner_message
    from humanoid_arc_bme.isaac.sonic import SONIC_DEFAULT, sonic_planner_controller_class

    WALL_X = 5.0                                         # near face of the test wall (plane x = WALL_X), y 1.5..4.5, z 0..1.6

    def hook(b):                                         # a bare floor: walls, ceilings and objects off (house3 floors cover 8 x 6 m)
        import omni.usd
        st = omni.usd.get_context().get_stage()
        for p in ("/World/Scene/Structure/Walls", "/World/Scene/Structure/Ceilings", "/World/Scene/Objects"):
            pr = st.GetPrimAtPath(p)
            if pr:
                pr.SetActive(False)
        from isaacsim.core.api.objects import FixedCuboid
        from pxr import PhysxSchema
        b.wall = FixedCuboid("/World/TestWall", position=np.array([WALL_X + 0.05, 3.0, 0.8]), scale=np.array([0.1, 3.0, 1.6]), color=np.array([0.7, 0.7, 0.7]))
        PhysxSchema.PhysxContactReportAPI.Apply(b.wall.prim).CreateThresholdAttr().Set(0.0)

    bench = Bench(args.scene, args.out + "_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=hook)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    view = art._physics_view
    res = {"walk_mode": args.walk_mode, "runs": [], "notes": []}

    class Tx:
        def send(self, msg):
            deploy.on_message(msg, sim.t)
        def close(self):
            pass

    Ctl = sonic_planner_controller_class()
    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)

    # ---------------------------------------------------------------- measurement (PhysX tensor view)
    def read():
        tf = np.asarray(view.get_root_transforms(), float).reshape(-1)[:7]            # x y z qx qy qz qw
        vel = np.asarray(view.get_root_velocities(), float).reshape(-1)[:6]
        qx, qy, qz, qw = tf[3:7]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        up = 1.0 - 2.0 * (qx * qx + qy * qy)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        dq = np.asarray(art.get_joint_velocities()[0], float)
        leg = float(np.sqrt(np.mean(dq[robot.i_motor[:12]] ** 2)))
        return [sim.t, tf[0], tf[1], tf[2], yaw, tilt, float(np.hypot(vel[0], vel[1])), leg]

    def place(x, y, yaw0=None):
        p, q = art.get_world_poses()
        p = np.asarray(p, float).reshape(1, 3)
        q = np.asarray(q, float).reshape(1, 4)
        p[0, 0], p[0, 1] = x, y
        if yaw0 is not None:
            q = np.array([[math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]])
        art.set_world_poses(p, q)
        art.set_velocities(np.zeros((1, 6)))

    # ---------------------------------------------------------------- command stream
    def msg(par):
        mode, ang, speed, face = par["mode"], par.get("ang", 0.0), par.get("speed", -1.0), par.get("face", 0.0)
        f = (math.cos(face), math.sin(face), 0.0)
        if mode == 0:
            return build_planner_message(0, (0.0, 0.0, 0.0), f, -1.0, -1.0)
        return build_planner_message(mode, (math.cos(ang), math.sin(ang), 0.0), f, float(speed), -1.0)

    IDLE = lambda face=0.0: {"mode": 0, "face": face}
    WALK = lambda ang, speed, face=0.0: {"mode": args.walk_mode, "ang": ang, "speed": speed, "face": face}

    def tick(par):
        deploy.on_message(msg(par), sim.t)
        sim.advance(DT)
        return read()

    def hold(sec, par):
        return [tick(par) for _ in range(round(sec / DT))]

    def fallen(r):
        return r[3] < 0.45 or r[5] > 45.0

    def run(script, max_s):
        """script(t, rows) -> command dict, or None to end. Returns (trace array, fell)."""
        rows = [read()]
        t0 = rows[0][0]
        for _ in range(round(max_s / DT)):
            par = script(rows[-1][0] - t0, rows)
            if par is None:
                break
            rows.append(tick(par))
            if fallen(rows[-1]):
                return np.array(rows), True
        return np.array(rows), False

    def arm_and_stand():
        ctrl.on_arm(sim.t, None)
        hold(5.0, IDLE())

    START = {"xy": (0.6, 3.0)}

    def reset_after_fall():
        res["notes"].append(f"fall at sim t={sim.t:.1f}: robot reset and deploy rebooted")
        q0 = np.zeros(len(robot.dof_names))
        q0[robot.i_motor] = SONIC_DEFAULT
        art.set_joint_positions(q0[None])
        art.set_joint_velocities(np.zeros((1, len(q0))))
        art.set_world_poses(np.array([[START["xy"][0], START["xy"][1], 0.80]]), np.array([[1.0, 0, 0, 0]]))
        art.set_velocities(np.zeros((1, 6)))
        deploy.reboot()
        arm_and_stand()

    def recover(xy):
        """Idle with facing 0 until the heading is within 4 deg, teleport to the start point (yaw kept), settle."""
        START["xy"] = xy
        rows = hold(2.5, IDLE(0.0))
        for _ in range(round(8.0 / DT)):
            if abs(wrap(rows[-1][4])) < 4 * D2R and not fallen(rows[-1]):
                break
            rows += hold(DT, IDLE(0.0))
        if fallen(rows[-1]):
            reset_after_fall()
            return
        place(*xy)
        hold(2.0, IDLE(0.0))

    # ---------------------------------------------------------------- P5 measurement helpers
    import hashlib
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    res["tree"] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:12] for p in ("humanoid_arc_bme/isaac/sonic.py", "humanoid_arc_bme/onboard/runtime/groot_controller.py", "humanoid_arc_bme/onboard/nav/obstacle_stage.py")}
    contacts: dict = {}
    on = {"v": False}

    def on_contact(headers, data):
        if not on["v"]:
            return
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if "TestWall" not in a0 and "TestWall" not in a1:
                continue
            link = (a1 if "TestWall" in a0 else a0).split("/")[-1]
            imp = 0.0
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                v = data[i].impulse
                imp += math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            contacts[link] = max(contacts.get(link, 0.0), imp)

    sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    bn = list(art.body_names)
    GROUPS = {"hand_palm": [i for i, n in enumerate(bn) if "hand_palm" in n], "fingers": [i for i, n in enumerate(bn) if ("hand_" in n and "palm" not in n)],
              "wrist_forearm": [i for i, n in enumerate(bn) if "wrist" in n], "elbow": [i for i, n in enumerate(bn) if "elbow" in n],
              "shoulder": [i for i, n in enumerate(bn) if "shoulder" in n], "torso": [i for i, n in enumerate(bn) if "torso" in n], "pelvis": [i for i, n in enumerate(bn) if n == "pelvis"]}
    res["link_groups"] = {k: [bn[i] for i in v] for k, v in GROUPS.items()}

    def link_x():
        return np.asarray(view.get_link_transforms())[0][:, 0]

    def ma_speed(T, win=0.5):
        n = round(win / DT)
        v = np.full(len(T), np.nan)
        for i in range(n, len(T)):
            v[i] = math.hypot(T[i, 1] - T[i - n, 1], T[i, 2] - T[i - n, 2]) / (n * DT)
        return v

    def along(T, i, j, ang):
        return (T[j, 1] - T[i, 1]) * math.cos(ang) + (T[j, 2] - T[i, 2]) * math.sin(ang)

    def lateral(T, i, j, ang):
        return -(T[j, 1] - T[i, 1]) * math.sin(ang) + (T[j, 2] - T[i, 2]) * math.cos(ang)

    def idx(T, t):
        return int(min(len(T) - 1, max(0, round(t / DT))))

    def seq(segs):
        def f(t, rows):
            acc = 0.0
            for dur, c in segs:
                if t < acc + dur - 1e-9:
                    return c(t - acc) if callable(c) else c
                acc += dur
            return None
        return f

    def recover(xy):
        START["xy"] = xy
        rows = hold(2.5, IDLE(0.0))
        for _ in range(round(8.0 / DT)):
            if abs(wrap(rows[-1][4])) < 4 * D2R and not fallen(rows[-1]):
                break
            rows += hold(DT, IDLE(0.0))
        if fallen(rows[-1]):
            reset_after_fall()
            return
        place(xy[0], xy[1], 0.0)
        hold(2.0, IDLE(0.0))

    def turn_run(kind, D, deg, sign, wz):
        yaw0 = 0.0 if kind == "front" else math.pi / 2          # front: wall straight ahead (+x); side: wall on the robot's right
        place(WALL_X - D, 3.0, yaw0)
        hold(2.5, IDLE(yaw0))
        r0 = read()
        if fallen(r0):
            reset_after_fall()
            return {"kind": kind, "D": D, "deg": deg, "sign": sign, "wz": wz, "fell_before": True}
        psi0 = r0[4]
        p0 = (r0[1], r0[2])
        contacts.clear()
        on["v"] = True
        ang = deg * D2R
        mind = {k: 9.0 for k in GROUPS}
        drift, fell = 0.0, False
        n_turn = round((ang / wz) / DT)
        for k in range(n_turn + round(2.0 / DT)):
            face = psi0 + sign * min(wz * (k + 1) * DT, ang)
            r = tick(IDLE(face))
            lx = link_x()
            for g, ids in GROUPS.items():
                mind[g] = min(mind[g], float(min(WALL_X - lx[i] for i in ids)))
            drift = max(drift, math.hypot(r[1] - p0[0], r[2] - p0[1]))
            if fallen(r):
                fell = True
                break
        on["v"] = False
        rend = read()
        out = {"D_actual_m": round(WALL_X - p0[0], 3), "kind": kind, "D": D, "deg": deg, "sign": sign, "wz": wz, "contact": bool(contacts), "contact_links": {k: round(v, 3) for k, v in contacts.items()},
               "min_origin_to_wall_m": {k: round(v, 3) for k, v in mind.items()}, "pelvis_drift_m": round(drift, 3), "fell": fell, "yaw_rot_deg": round(math.degrees(wrap(rend[4] - psi0)), 1)}
        if fell:
            reset_after_fall()
        return out

    def exp_a():
        outs = []
        Ds = [float(x) for x in args.dists.split(",")]
        for rep in range(args.nA):
            for kind in ("front", "side"):
                for D in Ds:
                    for deg in (90, 180):
                        for sign in (1, -1):
                            for wz in (0.25, 0.5):
                                r = turn_run(kind, D, deg, sign, wz)
                                r["rep"] = rep
                                outs.append(r)
                                res["A"] = outs
                                Path(args.out).write_text(json.dumps(res, indent=1, default=str))
                                print("A", kind, D, deg, sign, wz, "contact", r.get("contact"), r.get("contact_links"), "drift", r.get("pelvis_drift_m"), flush=True)
        return outs

    def exp_b():
        outs = []
        for rep in range(args.nB):
            for v in (0.3, 0.4, 0.5):
                for how in ("idle", "guard_ramp"):
                    recover((0.6, 3.0))
                    TB = 5.5
                    if how == "idle":
                        brake = [(5.5, IDLE(0.0))]
                    else:
                        brake = [(0.5, lambda t, v=v: (WALK(0.0, v - 4.5 * t) if v - 4.5 * t >= 0.3 else IDLE(0.0))), (5.0, IDLE(0.0))]
                    T, fell = run(seq([(1.5, IDLE(0.0)), (4.0, WALK(0.0, v))] + brake + [(0.1, IDLE(0.0))]), 11.2)
                    r = {"v_cmd": v, "how": how, "rep": rep, "fell": bool(fell), "tilt_max": round(float(T[:, 5].max()), 1)}
                    if len(T) > idx(T, 10.5) and not fell:
                        m = ma_speed(T)
                        a, b = idx(T, 3.5), idx(T, TB)
                        r["steady_speed_mps"] = round(along(T, a, b, 0.0) / ((b - a) * DT), 3)
                        ib = idx(T, TB)
                        stop_i = None
                        nneed = round(0.5 / DT)
                        for i in range(ib + 1, len(T) - nneed):
                            if all(m[j] < 0.03 for j in range(i, i + nneed)):
                                stop_i = i
                                break
                        if stop_i is not None:
                            r["time_to_still_s"] = round(T[stop_i, 0] - T[ib, 0], 2)
                            r["travel_to_still_m"] = round(along(T, ib, stop_i, 0.0), 3)
                        r["travel_total_m"] = round(along(T, ib, len(T) - 1, 0.0), 3)
                        r["lat_m"] = round(lateral(T, ib, len(T) - 1, 0.0), 3)
                    outs.append(r)
                    res["B"] = outs
                    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
                    print("B", r, flush=True)
        return outs

    place(0.6, 3.0, yaw0=0.0)
    res["boot"] = deploy.boot()
    arm_and_stand()
    r0 = read()
    res["start_yaw_deg"] = round(math.degrees(r0[4]), 2)
    print("START", res["start_yaw_deg"], res["boot"], flush=True)
    for part in args.parts.split(","):
        if part == "a":
            exp_a()
        if part == "b":
            exp_b()
    res["rtf"] = round(sim.rtf(), 2)
    res["max_step_gap_s"] = round(deploy.max_gap_s, 2)
    res["complete"] = True
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("P5_DONE", flush=True)
except Exception:
    print("P5_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
