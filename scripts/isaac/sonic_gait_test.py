"""SONIC gait test: how the real GEAR-SONIC deploy walks, stops and turns in Isaac, driven by planner messages sent straight to the deploy
(no onboard controller in the loop except the start command). Flat floor (house3 floors, walls and objects switched off), free pelvis, one deploy.
Measured with the PhysX tensor view (articulation root transforms/velocities), 20 Hz samples; speeds are a 0.5 s moving average of the pelvis
position difference (plus along-heading distances). Simulation only: this is NOT the real robot.

python.sh scripts/isaac/sonic_gait_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --exps 1,3 --repeats 3 --out gait_a.json
Command experiments (2026-11-28, A/B/C of the SONIC command audit; planner messages straight to the deploy, no onboard ramp/stage/hysteresis):
  A0 steady 0.3 m/s 4 s (mode 1, no ramp) | B1 open-loop replay of --replay (c2g_mB planner stream) after a 3 s stand | B2 one IDLE pulse 0.3 s at 0.7 s after the walk
  start | B3 three IDLE pulses (0.1/0.15/0.15 s) inside 0.6 s | C1 turn 90 deg in IDLE then walk 0.3 m/s: variant nowait (walk at once when the heading is within 10 deg)
  and gate (wait for |gyro z| < 0.2 for 0.5 s, cap 6 s). Metrics per run: max tilt, max gyro/accel (50 Hz envelope) within 3 s of the walk start, displacement
  along the commanded direction, lurch (gyro > 2 rad/s or accel norm > 15 m/s2 within 3 s of the walk start), fell. --video DIR records follow + topdown mp4 per run.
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
ap.add_argument("--video", default="", help="directory for per-run follow + topdown mp4 (c2g_video.py), command experiments only")
ap.add_argument("--replay", required=True, help="planner stream replay JSON (c2g_mB_planner_stream_replay.json)")
ap.add_argument("--runlog", default="/tmp/gait_run", help="Bench run dir; the deploy log is <runlog>.deploy.log")
ap.add_argument("--out", required=True)
ap.add_argument("--stall", default="", help="STALL TEST: 'ms,every_s' = block the physics thread ms milliseconds every every_s of sim time (what a camera/lidar frame does in the full role)")
ap.add_argument("--sensors", action="store_true", help="LOAD TEST: run the bench in the full role (lidar + d435 rendered at sensor_hz, the full stack ticking) as the click-to-go run does, instead of the bare physics role")
ap.add_argument("--reboot-each", action="store_true", help="experiment R: reboot the SONIC deploy, re-arm and stand 3 s before every replay (as the c2g trials do)")
ap.add_argument("--keep-scene", action="store_true", help="keep the scene walls / ceilings / objects (default: bare floor)")
ap.add_argument("--replay-start", default="1.0,1.5", help="x,y of the replay start (experiment R)")
ap.add_argument("--cmd-replay", default="", help="json list of {name, cmds:[[t, vx, vy, wz]...]} recorded from the stack (tick log, floored command) for experiment R")
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sonic_gait_test", lidar=bool(args.sensors))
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

    def hook(b):                                         # a bare floor: walls, ceilings and objects off (house3 floors cover 8 x 6 m)
        if args.keep_scene:
            return
        import omni.usd
        st = omni.usd.get_context().get_stage()
        for p in ("/World/Scene/Structure/Walls", "/World/Scene/Structure/Ceilings", "/World/Scene/Objects"):
            pr = st.GetPrimAtPath(p)
            if pr:
                pr.SetActive(False)

    bench = Bench(args.scene, args.runlog, realtime=True, controller="sonic", role=("full" if args.sensors else "physics"), deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=hook, cameras=(("d435",) if args.sensors else None))
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    view = art._physics_view
    vid = None
    if args.video:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from c2g_video import VideoRecorder

            def _render():
                try:
                    sim.world.render()
                except Exception:  # noqa: BLE001
                    import omni.kit.app
                    omni.kit.app.get_app().update()
            vid = VideoRecorder(args.video, bench, views=("follow", "topdown"), name=Path(args.out).stem, render_fn=_render)
            vid.build()
            print("VIDEO recorder built", args.video, "ffmpeg", bool(vid._ffmpeg), flush=True)
        except Exception:  # noqa: BLE001
            print("VIDEO build failed", traceback.format_exc(), flush=True)
            vid = None
    res = {"walk_mode": args.walk_mode, "runs": [], "notes": []}

    class Tx:
        def send(self, msg):
            deploy.on_message(msg, sim.t)
        def close(self):
            pass

    Ctl = sonic_planner_controller_class()
    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)

    env = {"g": 0.0, "a": 0.0}

    def _env(_s):                                         # 50 Hz envelope of the IMU the deploy sees (gyro norm rad/s, specific-force norm m/s2) since the last read()
        st = sim.state
        if st is not None:
            env["g"] = max(env["g"], float(np.linalg.norm(st.gyro)))
            env["a"] = max(env["a"], float(np.linalg.norm(st.accel)))
    sim.every(0.02, _env)
    if args.stall:
        import time as _t
        _ms, _ev = (float(v) for v in args.stall.split(","))
        sim.every(_ev, lambda _s: _t.sleep(_ms / 1000.0))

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
        st = sim.state
        gy, ac = (np.asarray(st.gyro, float), np.asarray(st.accel, float)) if st is not None else (np.zeros(3), np.array([0, 0, 9.81]))
        row = [sim.t, tf[0], tf[1], tf[2], yaw, tilt, float(np.hypot(vel[0], vel[1])), leg,
               float(np.linalg.norm(gy)), float(np.linalg.norm(ac)), float(gy[2]), env["g"], env["a"]]    # 8 gyro 9 accel (instant), 10 gyro z, 11/12 envelopes
        env["g"] = env["a"] = 0.0
        return row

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
    def cmdv(par):                                        # (vx, vy, wz) shown in the video overlay: the planner speed, 0 in IDLE
        return (0.0 if par["mode"] == 0 else float(par.get("speed", 0.0)), 0.0, 0.0)

    def msg(par):
        if "movement" in par:                             # a recorded planner message (B1 replay)
            return build_planner_message(par["mode"], tuple(par["movement"]), tuple(par["facing"]), float(par["speed"]), -1.0)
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
        r = read()
        if vid is not None and vid.on:
            vid.tick(sim.t, cmd=cmdv(par), tilt_deg=r[5])
        return r

    def hold(sec, par):
        return [tick(par) for _ in range(round(sec / DT))]

    def fallen(r):
        return r[3] < 0.45 or r[5] > 45.0

    CMDS: list = []

    def run(script, max_s):
        """script(t, rows) -> command dict, or None to end. Returns (trace array, fell)."""
        rows = [read()]
        t0 = rows[0][0]
        CMDS.clear()
        for _ in range(round(max_s / DT)):
            par = script(rows[-1][0] - t0, rows)
            if par is None:
                break
            CMDS.append(par)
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

    # ---------------------------------------------------------------- analysis helpers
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

    def base_stats(T, t_idle_end):
        i1, i0 = idx(T, t_idle_end), idx(T, 0.5)
        return {"idle_leg_rms": float(np.mean(T[i0:i1 + 1, 7])), "idle_sway_cm": round(float(max(np.ptp(T[i0:i1 + 1, 1]), np.ptp(T[i0:i1 + 1, 2]))) * 100, 2)}

    def common(T, fell):
        return {"fell": bool(fell), "tilt_max_deg": round(float(T[:, 5].max()), 1), "sim_s": round(float(T[-1, 0] - T[0, 0]), 1)}

    def seq(segs):
        """segs = [(duration, cmd or callable(t_local))]; returns script."""
        def f(t, rows):
            acc = 0.0
            for dur, c in segs:
                if t < acc + dur - 1e-9:
                    return c(t - acc) if callable(c) else c
                acc += dur
            return None
        return f

    def emit(tag, r):
        print(tag, json.dumps({k: v_ for k, v_ in r.items() if k != "trace"}), flush=True)

    # ---------------------------------------------------------------- experiments
    def exp1(rep):
        out = []
        for v in (0.5, 0.4, 0.3, 0.2, 0.15, 0.1):
            T, fell = run(seq([(2.0, IDLE()), (4.0, WALK(0.0, 0.5)), (4.0, WALK(0.0, v)), (0.1, IDLE())]), 11.0)
            r = {"exp": 1, "cmd": v, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 9.9):
                m = ma_speed(T)
                a, b = idx(T, 7.5), idx(T, 10.0)
                r.update({"phase1_net_speed": round(along(T, idx(T, 4.0), idx(T, 6.0), 0.0) / 2.0, 3),
                          "net_speed": round(along(T, a, b, 0.0) / ((b - a) * DT), 3),
                          "lat_cm": round(lateral(T, a, b, 0.0) * 100, 1),
                          "ma_med": round(float(np.nanmedian(m[a:b + 1])), 3), "ma_min": round(float(np.nanmin(m[a:b + 1])), 3),
                          "ma_max": round(float(np.nanmax(m[a:b + 1])), 3),
                          "phys_speed_mean": round(float(np.mean(T[a:b + 1, 6])), 3),
                          "leg_rms_ratio": round(float(np.mean(T[a:b + 1, 7]) / max(r["idle_leg_rms"], 1e-6)), 2),
                          "yaw_change_deg": round(math.degrees(wrap(T[b, 4] - T[a, 4])), 1)})
                r["ratio_net_to_cmd"] = round(r["net_speed"] / v, 2)
            r["trace"] = np.round(T[::2, :3], 3).tolist()
            out.append(r)
            emit("EXP1", r)
            recover((0.6, 3.0))
        return out

    def exp2(rep):
        out = []
        for v in [float(x) for x in args.exp2_speeds.split(',')]:
            T, fell = run(seq([(2.0, IDLE()), (6.0, WALK(0.0, v)), (0.1, IDLE())]), 8.5)
            r = {"exp": 2, "cmd": v, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 7.9):
                m = ma_speed(T)
                i2, a, b = idx(T, 2.0), idx(T, 5.0), idx(T, 8.0)
                vss = along(T, a, b, 0.0) / ((b - a) * DT)
                t10 = next((T[i, 0] - T[i2, 0] for i in range(i2, len(T)) if along(T, i2, i, 0.0) >= 0.10), None)
                t90 = next((T[i, 0] - T[i2, 0] for i in range(i2, len(T)) if m[i] >= 0.9 * vss), None) if vss > 0.05 else None
                tc = next((T[i, 0] - T[i2, 0] for i in range(i2, len(T)) if m[i] >= 0.9 * v), None)
                inst = T[a:b + 1, 6]
                r.update({"steady_net_speed": round(vss, 3), "ratio_to_cmd": round(vss / v, 2), "t_10cm_s": None if t10 is None else round(t10, 2),
                          "t_ma_90pct_of_steady_s": None if t90 is None else round(t90, 2), "t_ma_90pct_of_cmd_s": None if tc is None else round(tc, 2),
                          "ma_min_max_steady": [round(float(np.nanmin(m[a:b + 1])), 3), round(float(np.nanmax(m[a:b + 1])), 3)],
                          "inst_phys_speed_min_max_steady": [round(float(inst.min()), 3), round(float(inst.max()), 3)],
                          "yaw_change_deg": round(math.degrees(wrap(T[b, 4] - T[i2, 4])), 1), "lat_cm": round(lateral(T, i2, b, 0.0) * 100, 1)})
            r["trace"] = np.round(T[::2, :3], 3).tolist()
            out.append(r)
            emit("EXP2", r)
            recover((0.6, 3.0))
        return out

    def exp3(rep):
        out = []
        TB = 9.5                                                     # brake at t = 9.5 (walk starts at 1.5, 8 s to reach steady state)
        for v in (0.3, 0.4, 0.5):
            for how in ("a_speed0", "b_idle", "c_ramp0", "d_ramp_idle"):
                if how == "a_speed0":
                    brake = [(5.5, WALK(0.0, 0.0))]
                elif how == "b_idle":
                    brake = [(5.5, IDLE())]
                elif how == "c_ramp0":
                    brake = [(0.5, lambda t, v=v: WALK(0.0, v * (1 - t / 0.5))), (5.0, WALK(0.0, 0.0))]
                else:
                    brake = [(0.5, lambda t, v=v: WALK(0.0, v * (1 - t / 0.5))), (5.0, IDLE())]
                T, fell = run(seq([(1.5, IDLE()), (8.0, WALK(0.0, v))] + brake + [(0.1, IDLE())]), 16.0)
                r = {"exp": 3, "cmd": v, "how": how, "rep": rep, **common(T, fell), **base_stats(T, 1.5)}
                if len(T) > idx(T, 15.0):
                    m = ma_speed(T)
                    ib, a = idx(T, TB), idx(T, 7.5)
                    pre = along(T, a, ib, 0.0) / ((ib - a) * DT)
                    pf = T[idx(T, 14.5):idx(T, 15.0) + 1, 1:3].mean(axis=0)
                    ts = None
                    for i in range(ib, len(T) - 20):
                        if np.all(m[i:i + 20] < 0.05):          # below 0.05 m/s and stays there for 1.0 s
                            ts = i
                            break
                    far = [i for i in range(ib, len(T)) if math.hypot(T[i, 1] - pf[0], T[i, 2] - pf[1]) > 0.03]
                    tset = 0.0 if not far else (T[far[-1] + 1, 0] - T[ib, 0] if far[-1] + 1 < len(T) else None)
                    r.update({"pre_brake_net_speed": round(pre, 3), "pre_ma_range": [round(float(np.nanmin(m[a:ib + 1])), 3), round(float(np.nanmax(m[a:ib + 1])), 3)],
                              "t_stop_ma_s": None if ts is None else round((T[ts, 0] - T[ib, 0]), 2),
                              "stop_dist_cm": None if ts is None else round(along(T, ib, ts, 0.0) * 100, 1),
                              "extra_dist_total_cm": round(float(pf[0] - T[ib, 1]) * 100, 1),
                              "t_settle_3cm_s": None if tset is None else round(float(tset), 2),
                              "ma_at_0.5s": round(float(m[ib + 10]), 3), "ma_at_1.0s": round(float(m[ib + 20]), 3), "ma_at_2.0s": round(float(m[ib + 40]), 3),
                              "lat_cm": round(lateral(T, a, idx(T, 14.5), 0.0) * 100, 1),
                              "legrms_ratio_2_to_3s": round(float(np.mean(T[ib + 40:ib + 60, 7]) / max(r["idle_leg_rms"], 1e-6)), 2)})
                r["trace"] = np.round(T[::2, :3], 3).tolist()
                out.append(r)
                emit("EXP3", r)
                recover((0.6, 3.0))
        return out

    def exp4(rep):
        out = []
        for deg, sign in ((30, 1), (90, 1), (180, 1), (30, -1), (90, -1), (180, -1)):
            if rep > 0 and sign < 0:
                continue                                        # negative sign once only
            tgt = sign * deg * D2R
            T, fell = run(seq([(2.0, IDLE(0.0)), (9.0, IDLE(tgt)), (0.1, IDLE(tgt))]), 11.5)
            r = {"exp": 4, "deg": sign * deg, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 11.0):
                i2 = idx(T, 2.0)
                y = np.unwrap(T[:, 4])
                y0 = y[i2]
                err = [wrap(y[i] - y0 - tgt) for i in range(len(T))]
                first = next((T[i, 0] - 2.0 for i in range(i2, len(T)) if abs(err[i]) < 5 * D2R), None)
                bad = [i for i in range(i2, len(T)) if abs(err[i]) >= 5 * D2R]
                settled = 0.0 if not bad else (None if bad[-1] + 1 >= len(T) else T[bad[-1] + 1, 0] - 2.0)
                yr = [abs(y[i] - y[i - 5]) / (5 * DT) for i in range(i2 + 5, len(T))]
                disp = np.hypot(T[i2:, 1] - T[i2, 1], T[i2:, 2] - T[i2, 2])
                r.update({"t_first_within_5deg_s": None if first is None else round(first, 2), "t_settled_5deg_s": None if settled is None else round(float(settled), 2),
                          "residual_err_deg": round(math.degrees(float(np.mean(err[idx(T, 10.0):idx(T, 11.0) + 1]))), 1),
                          "rotation_total_deg": round(math.degrees(y[idx(T, 11.0)] - y0), 1), "peak_yaw_rate_dps": round(math.degrees(max(yr)), 1),
                          "drift_max_cm": round(float(disp.max()) * 100, 1), "drift_final_cm": round(float(disp[idx(T, 11.0) - i2]) * 100, 1)})
            r["trace"] = np.round(np.c_[T[::2, :3], T[::2, 4]], 3).tolist()
            out.append(r)
            emit("EXP4", r)
            recover((4.0, 3.0))
        return out

    def exp5(rep):
        out = []
        for phi in (0, 30, 60, 90):
            T, fell = run(seq([(2.0, IDLE(0.0)), (7.0, WALK(phi * D2R, 0.4, 0.0)), (0.1, IDLE())]), 9.5)
            r = {"exp": "5a", "offset_deg": phi, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 8.9):
                i2, a, b = idx(T, 2.0), idx(T, 5.0), idx(T, 9.0)
                dx, dy = T[b, 1] - T[a, 1], T[b, 2] - T[a, 2]
                y = np.unwrap(T[:, 4])
                r.update({"net_speed": round(math.hypot(dx, dy) / ((b - a) * DT), 3), "travel_bearing_deg": round(math.degrees(math.atan2(dy, dx)), 1),
                          "yaw_mean_deg_steady": round(math.degrees(float(np.mean(y[a:b + 1] - y[i2]))), 1),
                          "yaw_change_total_deg": round(math.degrees(y[b] - y[i2]), 1),
                          "yaw_std_deg_steady": round(math.degrees(float(np.std(y[a:b + 1]))), 1)})
            r["trace"] = np.round(np.c_[T[::2, :3], T[::2, 4]], 3).tolist()
            out.append(r)
            emit("EXP5a", r)
            recover((2.0, 2.0))
        for wdps in (10, 20, 30):
            w = wdps * D2R
            Tm = 6.0
            T, fell = run(seq([(2.0, IDLE(0.0)), (Tm, lambda t, w=w: WALK(w * t, 0.4, w * t)), (0.1, IDLE())]), 8.5)
            r = {"exp": "5b", "face_rate_dps": wdps, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 7.9):
                i2, b = idx(T, 2.0), idx(T, 8.0)
                y = np.unwrap(T[:, 4])
                tt = T[:, 0] - T[0, 0]
                bear, bt = [], []
                for i in range(i2 + 20, b + 1):
                    bear.append(math.atan2(T[i, 2] - T[i - 20, 2], T[i, 1] - T[i - 20, 1]))
                    bt.append(tt[i] - 0.5)
                bear = np.unwrap(bear)
                sel = [k for k, t in enumerate(bt) if 3.5 <= t <= 7.5]
                slope_b = np.polyfit([bt[k] for k in sel], [bear[k] for k in sel], 1)[0]
                s2 = [i for i in range(i2, b + 1) if 4.0 <= tt[i] <= 8.0]
                slope_y = np.polyfit(tt[s2], y[s2], 1)[0]
                path = sum(math.hypot(T[i, 1] - T[i - 1, 1], T[i, 2] - T[i - 1, 2]) for i in range(i2 + 1, b + 1))
                r.update({"yaw_rate_dps": round(math.degrees(slope_y), 1), "bearing_rate_dps": round(math.degrees(slope_b), 1),
                          "radius_expected_m": round(0.4 / w, 2), "radius_from_bearing_m": round(abs(0.4 / slope_b), 2) if abs(slope_b) > 1e-3 else None,
                          "yaw_lag_deg_at_end": round(math.degrees(w * Tm - (y[b] - y[i2])), 1),
                          "path_len_m": round(path, 2), "mean_speed": round(path / ((b - i2) * DT), 3)})
            r["trace"] = np.round(np.c_[T[::2, :3], T[::2, 4]], 3).tolist()
            out.append(r)
            emit("EXP5b", r)
            recover((2.0, 2.0))
        return out

    def exp6(rep):
        st = {"t_end": None}

        def script(t, rows):
            if t < 2.0:
                return IDLE()
            if st["t_end"] is None and rows[-1][1] - rows[0][1] < 6.0 and t < 42.0:
                return WALK(0.0, 0.4)
            if st["t_end"] is None:
                st["t_end"] = t
            return IDLE() if t < st["t_end"] + 3.0 else None
        T, fell = run(script, 50.0)
        r = {"exp": 6, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
        i2 = idx(T, 2.0)
        if not fell:
            def at(d):
                return next((i for i in range(i2, len(T)) if T[i, 1] - T[i2, 1] >= d), None)
            y = np.unwrap(T[:, 4])
            j3, j6 = at(3.0), at(6.0)
            y_start = float(np.mean(y[i2 - 10:i2]))
            if j3 is not None and j6 is not None:
                r.update({"lat_at_3m_cm": round((T[j3, 2] - T[i2, 2]) * 100, 1), "lat_at_6m_cm": round((T[j6, 2] - T[i2, 2]) * 100, 1),
                          "yaw_at_3m_deg": round(math.degrees(float(np.mean(y[j3 - 10:j3 + 10])) - y_start), 1),
                          "yaw_at_6m_deg": round(math.degrees(float(np.mean(y[j6 - 10:j6 + 10])) - y_start), 1),
                          "time_to_6m_s": round(T[j6, 0] - T[i2, 0], 1), "mean_speed_3_to_6m": round(3.0 / (T[j6, 0] - T[j3, 0]), 3),
                          "mean_speed_overall": round(6.0 / (T[j6, 0] - T[i2, 0]), 3),
                          "yaw_range_walk_deg": round(math.degrees(float(np.ptp(y[i2:j6]))), 1), "start_yaw_deg": round(math.degrees(y_start), 1)})
        r["trace"] = np.round(np.c_[T[::4, :3], T[::4, 4]], 3).tolist()
        emit("EXP6", r)
        recover((0.6, 3.0))
        return [r]

    def exp7(rep):
        out = []
        for deg in (20, 45, -45):
            tgt = deg * D2R
            TC = 6.0
            T, fell = run(seq([(2.0, IDLE()), (TC, WALK(0.0, 0.4, 0.0)), (8.0, WALK(tgt, 0.4, tgt)), (0.1, IDLE())]), 16.5)
            r = {"exp": 7, "deg": deg, "rep": rep, **common(T, fell), **base_stats(T, 2.0)}
            if len(T) > idx(T, 15.9):
                ic = idx(T, 2.0 + TC)
                y = np.unwrap(T[:, 4])
                y0 = float(np.mean(y[ic - 20:ic]))
                frac = (y - y0) / tgt
                first = lambda th: next((T[i, 0] - T[ic, 0] for i in range(ic, len(T)) if frac[i] >= th), None)
                t50, t90 = first(0.5), first(0.9)
                ov = float(np.max(frac[ic:]) - 1.0)
                tb = None
                for i in range(ic + 20, len(T)):
                    bg = math.atan2(T[i, 2] - T[i - 20, 2], T[i, 1] - T[i - 20, 1])
                    if abs(wrap(bg - tgt)) < 0.1 * abs(tgt) + 3 * D2R:
                        tb = T[i, 0] - 0.5 - T[ic, 0]
                        break
                j = idx(T, 12.0)
                r.update({"t_yaw_50pct_s": None if t50 is None else round(t50, 2), "t_yaw_90pct_s": None if t90 is None else round(t90, 2),
                          "yaw_overshoot_pct": round(ov * 100, 1), "t_bearing_within_10pct_s": None if tb is None else round(tb, 2),
                          "yaw_final_err_deg": round(math.degrees(float(np.mean(y[-20:]) - y0 - tgt)), 1),
                          "speed_after_change": round(float(math.hypot(T[-1, 1] - T[j, 1], T[-1, 2] - T[j, 2]) / ((len(T) - 1 - j) * DT)), 3)})
            r["trace"] = np.round(np.c_[T[::2, :3], T[::2, 4]], 3).tolist()
            out.append(r)
            emit("EXP7", r)
            recover((0.6, 3.0))
        return out

    # ---------------------------------------------------------------- command experiments A0 / B1 / B2 / B3 / C1
    def runx(label, rep, script, max_s):
        if vid is not None:
            vid.start(f"{label}_{rep}")
        try:
            return run(script, max_s)
        finally:
            if vid is not None:
                files = vid.stop()
                print("VIDEO", label, rep, files, vid.errors, flush=True)
                res.setdefault("video", {})[f"{label}_{rep}"] = files
                res["video_errors"] = list(vid.errors)

    def cmd_metrics(label, rep, T, fell, t_walk, ang, walk_end, extra=None):
        i0 = idx(T, t_walk)
        i3, ie = min(len(T) - 1, idx(T, t_walk + 3.0)), min(len(T) - 1, idx(T, walk_end))
        r = {"exp": label, "rep": rep, "fell": bool(fell), "t_walk_s": round(t_walk, 2), "ang_deg": round(math.degrees(ang), 1), "sim_s": round(float(T[-1, 0] - T[0, 0]), 1)}
        if i0 < len(T):
            w = T[i0:i3 + 1]
            stand = T[idx(T, 1.0):max(idx(T, 1.0) + 1, i0)]
            r.update({"tilt_max_deg": round(float(T[:, 5].max()), 1), "tilt_max_3s_deg": round(float(w[:, 5].max()), 1),
                      "gyro_max_3s": round(float(w[:, 11].max()), 2), "accel_max_3s": round(float(w[:, 12].max()), 1),
                      "gyro_max_all": round(float(T[:, 11].max()), 2), "accel_max_all": round(float(T[:, 12].max()), 1),
                      "stand_gyro_max": round(float(stand[:, 11].max()), 2), "stand_accel_max": round(float(stand[:, 12].max()), 1),
                      "disp_along_3s_m": round(along(T, i0, i3, ang), 3), "disp_along_walk_m": round(along(T, i0, ie, ang), 3),
                      "disp_lateral_walk_m": round(lateral(T, i0, ie, ang), 3), "disp_total_walk_m": round(math.hypot(T[ie, 1] - T[i0, 1], T[ie, 2] - T[i0, 2]), 3)})
            r["lurch"] = bool(r["gyro_max_3s"] > 2.0 or r["accel_max_3s"] > 15.0)
        if extra:
            r.update(extra)
        cols = ["t", "x", "y", "z", "yaw", "tilt_deg", "speed", "leg_rms", "gyro", "accel", "gyro_z", "gyro_env", "accel_env", "cmd_mode", "cmd_speed", "cmd_ang"]
        rows = []
        for k in range(len(T)):
            c = CMDS[min(k, len(CMDS) - 1)] if CMDS else {}
            if "movement" in c:
                ca = math.atan2(c["movement"][1], c["movement"][0])
            else:
                ca = c.get("ang", 0.0)
            rows.append([round(float(v), 3) for v in T[k]] + [c.get("mode", 0), round(float(c.get("speed", 0.0)), 3) if c.get("mode", 0) else 0.0, round(ca, 3)])
        r["trace_cols"], r["trace"] = cols, rows
        emit("CMDX", r)
        return r

    def expT(rep):
        """2026-11-29 TILT PROFILES (straight walk, direct planner commands): when does the pelvis tilt, how much, and does a fast start that
        slows down (or a slow ramp-down stop) tilt less. Per profile: tilt p50/p95/p99/max in the walk window and in the 2 s after the last
        walking command, net speed, lateral drift, yaw change."""
        profiles = {
            "T1_0.30_steady": [(5.0, WALK(0.0, 0.30))],
            "T2_0.25_steady": [(5.0, WALK(0.0, 0.25))],
            "T3_0.20_steady": [(5.0, WALK(0.0, 0.20))],
            "T4_0.30_then_0.20": [(1.5, WALK(0.0, 0.30)), (3.5, WALK(0.0, 0.20))],
            "T5_0.30_then_0.25": [(1.5, WALK(0.0, 0.30)), (3.5, WALK(0.0, 0.25))],
            "T6_0.50_then_0.30": [(1.0, WALK(0.0, 0.50)), (4.0, WALK(0.0, 0.30))],
            "T7_0.50_then_0.25": [(1.0, WALK(0.0, 0.50)), (4.0, WALK(0.0, 0.25))],
            "T8_0.30_stop_ramp": [(4.0, WALK(0.0, 0.30)), (0.4, WALK(0.0, 0.20)), (0.4, WALK(0.0, 0.10))],
        }
        out = []
        for name, steps in profiles.items():
            tw = sum(d for d, _ in steps)
            T, fell = run(seq([(2.0, IDLE())] + steps + [(2.5, IDLE())]), 2.0 + tw + 2.7)
            r = {"exp": "T", "profile": name, "rep": rep, **common(T, fell)}
            if len(T) > 10:
                t0 = T[0, 0] + 2.0
                w = T[(T[:, 0] >= t0) & (T[:, 0] <= t0 + tw)]
                post = T[(T[:, 0] > t0 + tw) & (T[:, 0] <= t0 + tw + 2.0)]
                def q(x):
                    return [round(float(np.percentile(x, k)), 1) for k in (50, 95, 99, 100)] if len(x) else None
                r.update({"tilt_walk_p50_p95_p99_max": q(w[:, 5]), "tilt_after_stop_p50_p95_p99_max": q(post[:, 5]), "walk_s": tw,
                          "net_speed": round(float(np.hypot(w[-1, 1] - w[0, 1], w[-1, 2] - w[0, 2]) / max(tw, 1e-6)), 3),
                          "yaw_change_deg": round(math.degrees(wrap(w[-1, 4] - w[0, 4])), 1)})
            r["trace"] = np.round(T[::2, :3], 3).tolist()
            out.append(r)
            emit("EXPT", {k: v for k, v in r.items() if k != "trace"})
            recover((0.6, 3.0))
        return out

    def expK(rep):
        """2026-11-30 FOLLOWER SPEC TEST (joystick-style commands, direct planner messages like the gamepad: movement direction + facing rotated
        continuously, constant speed). K1 straight speed sweep; K2 circles (movement direction and facing both rotate at w rad/s); K3 S-curve.
        Per run: speed (last 6 s), fitted circle radius vs v/w, mean/max heading error (yaw - commanded facing), tilt p95/max, falls, and for
        K3 the deviation from the ideal open-loop path (the command integrated at the commanded speed). Everything is logged in the json."""
        out = []

        def walk_script(v, w, dur, ang0=0.0, lead=0.0, w2=None):
            def c(t):
                ww = w if (w2 is None or t < dur / 3) else (w2 if t < 2 * dur / 3 else w)
                if w2 is None:
                    ang = ang0 + w * t
                else:                                            # piecewise: +w, -w, +w (S-curve)
                    seg = dur / 3
                    ang = ang0 + w * min(t, seg) + w2 * max(0.0, min(t - seg, seg)) + w * max(0.0, t - 2 * seg)
                return WALK(ang, v, ang + lead)
            return c

        def one(name, v, w, dur, w2=None):
            ws = walk_script(v, w, dur, w2=w2)
            end_face = ws(dur)["face"]                        # IDLE keeps the LAST facing (an IDLE with facing 0 after a circle is a 100+ deg turn in place: gK1 test artifact)
            T, fell = run(seq([(2.0, IDLE()), (dur, ws), (2.0, IDLE(end_face))]), 2.0 + dur + 2.2)
            r = {"exp": "K", "name": name, "v_cmd": v, "w_cmd": w, "rep": rep, **common(T, fell)}
            if len(T) > 20:
                t0 = T[0, 0] + 2.0
                m = (T[:, 0] >= t0) & (T[:, 0] <= t0 + dur)
                W = T[m]
                late = W[W[:, 0] >= t0 + min(4.0, dur / 2)]
                r["speed_late"] = round(float(np.hypot(late[-1, 1] - late[0, 1], late[-1, 2] - late[0, 2]) / max(late[-1, 0] - late[0, 0], 1e-6)), 3) if len(late) > 5 and w == 0.0 else None
                path_len = float(np.sum(np.hypot(np.diff(W[:, 1]), np.diff(W[:, 2]))))
                r["mean_speed_along_path"] = round(path_len / max(W[-1, 0] - W[0, 0], 1e-6), 3)
                # heading error: yaw minus the commanded facing angle (ang0 = 0, integrated w)
                tt = W[:, 0] - t0
                if w2 is None:
                    face = w * tt
                else:
                    seg = dur / 3
                    face = w * np.minimum(tt, seg) + w2 * np.clip(tt - seg, 0, seg) + w * np.clip(tt - 2 * seg, 0, None)
                he = np.array([wrap(a - b) for a, b in zip(W[:, 4], face)])
                r["heading_err_deg_mean_max_abs"] = [round(math.degrees(float(np.mean(he))), 1), round(math.degrees(float(np.max(np.abs(he)))), 1)]
                r["tilt_p50_p95_p99_max"] = [round(float(np.percentile(W[:, 5], k)), 1) for k in (50, 95, 99, 100)]
                if w != 0.0 and w2 is None and len(late) > 10:         # circle fit (Kasa) after the start-up
                    A = np.c_[2 * late[:, 1], 2 * late[:, 2], np.ones(len(late))]
                    b = late[:, 1] ** 2 + late[:, 2] ** 2
                    sol = np.linalg.lstsq(A, b, rcond=None)[0]
                    rad = math.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0))
                    r["circle_radius_fit_m"] = round(rad, 2)
                    r["circle_radius_ideal_m"] = round(v / abs(w), 2)
                if w2 is not None:                                      # S-curve: deviation from the ideal open-loop path started at the first walking pose
                    x, y, dev, i0 = W[0, 1], W[0, 2], [], 0
                    for k in range(1, len(W)):
                        dt_ = W[k, 0] - W[k - 1, 0]
                        a = float(face[k - 1]) + W[0, 4]
                        x += v * math.cos(a) * dt_
                        y += v * math.sin(a) * dt_
                        dev.append(math.hypot(W[k, 1] - x, W[k, 2] - y))
                    r["scurve_dev_vs_ideal_m_rms_max"] = [round(float(np.sqrt(np.mean(np.square(dev)))), 2), round(float(np.max(dev)), 2)]
                r["yaw_rate_rms_cmd_vs_meas"] = [round(abs(w), 2), round(float(np.sqrt(np.mean(np.square(np.diff(np.unwrap(W[:, 4])) / DT)))), 2)]
            r["trace"] = np.round(T[:, [0, 1, 2, 3, 4, 5]], 3).tolist()      # t x y z yaw tilt
            r["fell_at_s_into_run"] = round(float(T[-1, 0] - T[0, 0]), 1) if fell else None
            out.append(r)
            emit("EXPK", {k: v_ for k, v_ in r.items() if k != "trace"})
            recover((0.6, 3.0))

        for v in (0.20, 0.25, 0.30, 0.35, 0.40):
            one(f"K1_straight_{v}", v, 0.0, 12.0)
        for v, w in ((0.30, 0.15), (0.30, 0.30), (0.30, 0.50), (0.25, 0.30), (0.25, 0.50), (0.30, -0.30)):
            one(f"K2_circle_v{v}_w{w}", v, w, 14.0)
        one("K3_scurve_v0.30_w0.30", 0.30, 0.30, 18.0, w2=-0.30)
        return out

    def expS(rep):
        """2026-11-30 SINK-PATH TEST: the same kind of commands as the follower sends, (vx, vy, wz) body frame, through the REAL GrootPlannerController
        (ctrl.step: facing integrated from wz, direction rotated into the heading frame, min-walk / hold logic), no follower and no obstacle logic.
        S1 straight, S2 right arc, S3 the follower's start pattern (crab 35 deg + yaw -0.3 for 3 s, then straight), S4 in-place turn then standing,
        S5 start with an in-place turn then straight. Fall / tilt / yaw-rate ring-down after the turn are logged per run."""
        out = []

        def run_cmds(segs, tail=5.0):
            rows = [read()]
            t0 = rows[0][0]
            total = sum(d for d, _ in segs) + tail
            fell = False
            for _ in range(round(total / DT)):
                t = rows[-1][0] - t0
                acc, cmd = 0.0, (0.0, 0.0, 0.0)
                for dur, c in segs:
                    if t < acc + dur - 1e-9:
                        cmd = c
                        break
                    acc += dur
                ctrl.step(sim.t, DT, sim.state, cmd)
                sim.advance(DT)
                rows.append(read())
                if fallen(rows[-1]):
                    fell = True
                    break
            return np.array(rows), fell

        def one(name, segs, tail=5.0):
            T, fell = run_cmds([(2.0, (0.0, 0.0, 0.0))] + segs, tail)
            walk_s = sum(d for d, _ in segs)
            r = {"exp": "S", "name": name, "rep": rep, **common(T, fell), "fell_at_s_into_run": round(float(T[-1, 0] - T[0, 0]), 1) if fell else None}
            t0 = T[0, 0] + 2.0
            W = T[T[:, 0] >= t0]
            if len(W) > 10:
                r["tilt_p50_p95_p99_max"] = [round(float(np.percentile(W[:, 5], k)), 1) for k in (50, 95, 99, 100)]
                yr = np.diff(np.unwrap(W[:, 4])) / DT
                r["yaw_rate_abs_max_rps"] = round(float(np.max(np.abs(yr))), 2)
                after = W[W[:, 0] >= t0 + walk_s]
                if len(after) > 10:
                    yra = np.diff(np.unwrap(after[:, 4])) / DT
                    r["after_cmd_end_yaw_rate_abs_max_rps"] = round(float(np.max(np.abs(yra))), 2)
                    r["after_cmd_end_tilt_max"] = round(float(after[:, 5].max()), 1)
                    r["after_cmd_end_yaw_settled_deg_total_move"] = round(math.degrees(abs(wrap(after[-1, 4] - after[0, 4]))), 1)
                r["net_xy_m"] = round(float(math.hypot(W[-1, 1] - W[0, 1], W[-1, 2] - W[0, 2])), 2)
                r["yaw_change_deg"] = round(math.degrees(wrap(W[-1, 4] - W[0, 4])), 1)
            r["trace"] = np.round(T[:, [0, 1, 2, 3, 4, 5]], 3).tolist()
            out.append(r)
            emit("EXPS", {k: v_ for k, v_ in r.items() if k != "trace"})
            recover((0.6, 3.0))

        one("S1_straight_0.3", [(10.0, (0.3, 0.0, 0.0))])
        one("S2_arc_right_0.3_-0.3", [(14.0, (0.3, 0.0, -0.3))])
        one("S3_followerstart_crab35_yaw-0.3_3s_then_straight", [(3.0, (0.246, -0.172, -0.3)), (8.0, (0.3, 0.0, 0.0))])
        one("S4_inplace_turn_-0.3_3s_then_stand", [(3.0, (0.0, 0.0, -0.3))], tail=6.0)
        one("S5_inplace_turn_0.9rad_then_straight", [(3.0, (0.0, 0.0, -0.3)), (1.0, (0.0, 0.0, 0.0)), (8.0, (0.3, 0.0, 0.0))])
        one("S6_arc_start_no_crab_yaw-0.3_3s_then_straight", [(3.0, (0.3, 0.0, -0.3)), (8.0, (0.3, 0.0, 0.0))])
        return out

    def expR(rep):
        """2026-11-30 REPLAY of the commands the full stack sent to the sink in c2g trials (some of which ended in tilt trips) through the same sink on
        the bare floor: do the recorded commands themselves make SONIC fall (jitter, sign flips), or is it the scene / runner?"""
        out = []
        recs = json.loads(Path(args.cmd_replay).read_text())
        for rec in recs:
            if args.reboot_each:
                res["notes"].append(f"R: deploy reboot before {rec['name']}")
                q0 = np.zeros(len(robot.dof_names))
                q0[robot.i_motor] = SONIC_DEFAULT
                art.set_joint_positions(q0[None])
                art.set_joint_velocities(np.zeros((1, len(q0))))
                art.set_world_poses(np.array([[START["xy"][0], START["xy"][1], 0.80]]), np.array([[1.0, 0, 0, 0]]))
                art.set_velocities(np.zeros((1, 6)))
                deploy.reboot()
                ctrl.on_arm(sim.t, None)
                hold(3.0, IDLE())
            cm = rec["cmds"]
            dur = float(cm[-1][0]) + 3.0
            rows = [read()]
            t0 = rows[0][0]
            fell, k = False, 0
            for _ in range(round((2.0 + dur) / DT)):
                t = rows[-1][0] - t0 - 2.0
                while k + 1 < len(cm) and cm[k + 1][0] <= t:
                    k += 1
                cmd = (cm[k][1], cm[k][2], cm[k][3]) if (t >= 0.0 and t <= cm[-1][0]) else (0.0, 0.0, 0.0)
                ctrl.step(sim.t, DT, sim.state, cmd)
                sim.advance(DT)
                rows.append(read())
                if fallen(rows[-1]):
                    fell = True
                    break
            T = np.array(rows)
            r = {"exp": "R", "name": rec["name"], "rep": rep, "c2g_end": rec.get("end"), "c2g_tilt": rec.get("tilt_c2g"), **common(T, fell),
                 "fell_at_s_into_run": round(float(T[-1, 0] - T[0, 0]), 1) if fell else None, "net_xy_m": round(float(math.hypot(T[-1, 1] - T[0, 1], T[-1, 2] - T[0, 2])), 2),
                 "x_range": [round(float(T[:, 1].min()), 2), round(float(T[:, 1].max()), 2)], "y_range": [round(float(T[:, 2].min()), 2), round(float(T[:, 2].max()), 2)]}
            r["trace"] = np.round(T[:, [0, 1, 2, 3, 4, 5]], 3).tolist()
            out.append(r)
            emit("EXPR", {k_: v_ for k_, v_ in r.items() if k_ != "trace"})
            recover(tuple(float(v) for v in args.replay_start.split(",")))
        return out

    def expA0(rep):
        T, fell = runx("A0", rep, seq([(3.0, IDLE(0.0)), (4.0, WALK(0.0, 0.3, 0.0)), (1.5, IDLE(0.0))]), 9.0)
        r = cmd_metrics("A0", rep, T, fell, 3.0, 0.0, 7.0)
        return [r]

    def exp_pulses(label, pulses):
        def f(rep):
            def script(t, rows):
                if t < 3.0:
                    return IDLE(0.0)
                if t < 7.0:
                    return IDLE(0.0) if any(a <= t - 3.0 < b for a, b in pulses) else WALK(0.0, 0.3, 0.0)
                return IDLE(0.0) if t < 8.0 else None
            T, fell = runx(label, rep, script, 9.0)
            r = cmd_metrics(label, rep, T, fell, 3.0, 0.0, 7.0, {"pulses_s_after_walk_start": pulses})
            return [r]
        return f

    def expB1(rep):
        stream = json.loads(Path(args.replay).read_text())
        tw = next(m["t_rel"] for m in stream if m["mode"] != 0)
        ang = next(math.atan2(m["movement"][1], m["movement"][0]) for m in stream if m["mode"] != 0)
        end = stream[-1]["t_rel"]

        def script(t, rows):
            if t < 3.0:
                return IDLE(0.0)
            tr = t - 3.0
            if tr > end + 1.0:
                return None
            m = [x for x in stream if x["t_rel"] <= tr][-1]
            return {"mode": m["mode"], "movement": m["movement"], "facing": m["facing"], "speed": m["speed"]}
        T, fell = runx("B1", rep, script, 3.0 + end + 1.5)
        r = cmd_metrics("B1", rep, T, fell, 3.0 + tw, ang, 3.0 + end, {"replay": Path(args.replay).name, "replay_walk_start_t_rel": tw})
        return [r]

    def expC1(rep):
        out = []
        tgt = math.pi / 2
        HTOL = 0.35                                      # rad: the 90 deg IDLE turn settles ~17 deg short of the target in Isaac (c1dbg: 73 deg), so 0.175 is never met
        for variant in ("nowait", "gate"):
            st = {"t_ok": None, "t_walk": None, "timeout": False}

            def script(t, rows, st=st, variant=variant):
                if t < 3.0:
                    return IDLE(0.0)
                if st["t_walk"] is None:
                    if st["t_ok"] is None and abs(wrap(rows[-1][4] - tgt)) < HTOL:
                        st["t_ok"] = t
                    if st["t_ok"] is not None:
                        if variant == "nowait":
                            st["t_walk"] = t
                        else:
                            quiet = len(rows) > 10 and all(abs(r_[10]) < 0.2 for r_ in rows[-10:]) and abs(wrap(rows[-1][4] - tgt)) < HTOL
                            if quiet or t - st["t_ok"] > 6.0:
                                st["t_walk"], st["timeout"] = t, not quiet
                    if st["t_walk"] is None:
                        return IDLE(tgt)
                tw = st["t_walk"]
                if t < tw + 4.0:
                    return WALK(tgt, 0.3, tgt)
                return IDLE(tgt) if t < tw + 5.0 else None
            T, fell = runx("C1" + variant, rep, script, 3.0 + 14.0 + 6.0 + 5.5)
            if st["t_walk"] is None:
                out.append({"exp": "C1" + variant, "rep": rep, "fell": bool(fell), "note": "never reached the heading", "sim_s": round(float(T[-1, 0] - T[0, 0]), 1),
                            "yaw_final_deg": round(math.degrees(float(T[-1, 4])), 1), "yaw_max_deg": round(math.degrees(float(T[:, 4].max())), 1), "tilt_max_deg": round(float(T[:, 5].max()), 1)})
            else:
                yaw_at = round(math.degrees(wrap(T[idx(T, st["t_walk"]), 4])), 1)
                gz_at = round(float(T[idx(T, st["t_walk"]), 10]), 2)
                out.append(cmd_metrics("C1" + variant, rep, T, fell, st["t_walk"], tgt, st["t_walk"] + 4.0,
                                       {"t_heading_ok_s": round(st["t_ok"], 2), "wait_s": round(st["t_walk"] - st["t_ok"], 2), "gate_timeout": st["timeout"],
                                        "yaw_at_walk_start_deg": yaw_at, "heading_tol_rad": HTOL, "gyro_z_at_walk_start": gz_at}))
            recover((0.6, 3.0))
        return out

    def exp0(rep):
        p, q = art.get_world_poses()
        tf = np.asarray(view.get_root_transforms(), float).reshape(-1)
        res["pose_api_check"] = {"world_poses": np.asarray(p, float).reshape(-1)[:3].round(4).tolist(), "tensor_view": tf[:3].round(4).tolist()}
        T, fell = run(seq([(2.0, IDLE()), (5.0, WALK(0.0, 0.4)), (4.0, IDLE())]), 11.5)
        p, q = art.get_world_poses()
        tf = np.asarray(view.get_root_transforms(), float).reshape(-1)
        res["pose_api_check_after"] = {"world_poses": np.asarray(p, float).reshape(-1)[:3].round(4).tolist(), "tensor_view": tf[:3].round(4).tolist()}
        res["smoke_trace"] = np.round(T[::4, :5], 3).tolist()
        print("SMOKE", json.dumps({k: res[k] for k in ("pose_api_check", "pose_api_check_after")}), "fell", fell, flush=True)
        return []

    # ---------------------------------------------------------------- go
    BOOT_XY = tuple(float(v) for v in args.replay_start.split(",")) if args.keep_scene else (0.6, 3.0)
    START["xy"] = BOOT_XY
    place(BOOT_XY[0], BOOT_XY[1], yaw0=0.0)                              # yaw 0 BEFORE the deploy captures its heading reference
    res["boot"] = deploy.boot()
    arm_and_stand()
    r0 = read()
    res["start_yaw_deg"] = round(math.degrees(r0[4]), 2)
    res["start_pos"] = [round(v, 3) for v in r0[1:4]]
    print("START", res["start_yaw_deg"], res["start_pos"], res["boot"], flush=True)
    t_wall = time.time()
    table = {"0": exp0, "1": exp1, "2": exp2, "3": exp3, "4": exp4, "5": exp5, "6": exp6, "7": exp7, "A0": expA0, "T": expT, "K": expK, "S": expS, "R": expR, "B1": expB1,
             "B2": exp_pulses("B2", [(0.7, 1.0)]), "B3": exp_pulses("B3", [(0.7, 0.8), (0.9, 1.05), (1.15, 1.3)]), "C1": expC1}
    exps = [e for e in args.exps.split(",") if e]
    start_xy = {"4": (4.0, 3.0), "5": (2.0, 2.0)}
    if args.keep_scene:
        start_xy = {k_: BOOT_XY for k_ in ("0", "1", "2", "3", "4", "5", "6", "7", "A0", "T", "K", "S", "R", "B1", "B2", "B3", "C1")}
    for rep in range(1 if exps == ["0"] else args.repeats):
        for e in exps:
            if time.time() - t_wall > args.budget_s:
                res["notes"].append(f"wall budget reached before exp {e} rep {rep}")
                continue
            recover(start_xy.get(e, BOOT_XY))
            res["runs"] += table[e](rep)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    res["rtf"] = round(sim.rtf(), 2)
    res["max_step_gap_s"] = round(deploy.max_gap_s, 2)
    res["lag_max_s"] = round(sim.prof_snapshot().get("lag_max", 0.0), 3)
    res["lag_counts"] = {k: v for k, v in sim.prof_snapshot().items() if k.startswith("lag_gt")}
    res["controller_status"] = deploy.status()
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("GAIT_DONE", flush=True)
except Exception:
    print("GAIT_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
