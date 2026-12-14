"""Click-to-go scenarios C1 / C2 / C4 over HTTP (the page's own calls: /api/arm, /api/heartbeat latch, /nav/goal, /nav/confirm, /nav/status) against the live
server in this process. Truth is used only for the metrics. Strict success (C1/C2): final standstill within --tol (0.30 m) of the goal by truth, no fall,
no contact (truth clearance >= body_radius_m the whole time), session SUCCEEDED, doors not moved > 10 deg.

    python.sh scripts/isaac/c2g_sim.py --scene <dir> --map <map dir | scene> --controller standin|sonic [--deploy-dir ... --deploy-ld ...] --only c1,c2,c4 --n 3 --out x.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import secrets
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--map", required=True, help="a map dir from build_map_sim.py (uses <dir>/map) or the word 'scene' (TRUTH-GEOMETRY fallback grid)")
ap.add_argument("--controller", default="standin", choices=("standin", "sonic"))
ap.add_argument("--deploy-dir", default=None)
ap.add_argument("--deploy-ld", default="")
ap.add_argument("--only", default="c1,c2,c4")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--tol", type=float, default=0.30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--costmap-corridor", default="footprint", choices=("", "inflated", "footprint"))
ap.add_argument("--nav-permit", action="store_true")
ap.add_argument("--cameras", default="d435")
ap.add_argument("--sensor-hz", type=float, default=None, help="SIM EXPERIMENT: camera + lidar frame rate of the one-process bench (default 2.0). Each frame stalls the physics ~80 ms; fewer frames = fewer stalls for the real-time SONIC deploy")
ap.add_argument("--trial-wall-s", type=float, default=420.0)
ap.add_argument("--lidar-mount", default=os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted"), choices=("inverted", "upright"))
ap.add_argument("--stage-cfg", default=None, help="yaml with an `obstacle_stage:` block applied to the SIM session's ObstacleStage only (shipped configs untouched)")
ap.add_argument("--clear-starts", default=None, help="json {scenario: [x, y, yaw]} start overrides (cells with enough map clearance); goals unchanged")
ap.add_argument("--ground-log", action="store_true", help="per-tick ground-fit diagnostics (jsonl), samples around toggles, PNG frames")
ap.add_argument("--add-obstacles", default="", help="static boxes NOT in the planner's map (live-sensor avoidance test): 'x,y,w,d,h;x,y,w,d,h' (centre x,y, footprint w x d, height h, metres)")
ap.add_argument("--settle-gyro", type=float, default=0.1, help="start settle: gyro norm below this (rad/s) ...")
ap.add_argument("--settle-speed", type=float, default=0.03, help="... and pelvis speed below this (m/s) ...")
ap.add_argument("--settle-hold-s", type=float, default=2.0, help="... continuously for this long (sim s) after the ARM before /nav/goal")
ap.add_argument("--settle-cap-s", type=float, default=25.0, help="cap on the settle wait (sim s after ARM); not settled -> start_transient")
ap.add_argument("--start-disp-max", type=float, default=0.3, help="start_transient if the robot is further than this (m) from the intended start cell after the settle")
ap.add_argument("--start-tilt-max", type=float, default=20.0, help="start_transient if the tilt (deg) after the settle exceeds this")
ap.add_argument("--two-process", action="store_true", help="physics and the SONIC deploy in a second process (scripts/isaac/sim_physics.py)")
ap.add_argument("--start-retries", type=int, default=2, help="re-place via the reset path this many times after a start_transient")
ap.add_argument("--video", default="", help="directory: record follow + topdown mp4 per trial there (c2g_video.py); a video problem never stops a trial")
ap.add_argument("--obstacle-source", default="all", choices=("all", "lidar"), help="SIM EXPERIMENT: 'lidar' = only the lidar feeds the runner's clearance / the stage (camera obstacle, camera drop and costmap nearest-cell are removed by sim-side wrappers; the camera floor fit stays: the lidar stage needs the floor plane). Default all = unchanged")
ap.add_argument("--depth-noise", default="default", choices=("default", "0"), help="'0' = the sim D435 depth gets NO random noise (gaussian sigma and random dropout/edge dropout off); deterministic parts (min/max range, quantisation step) stay. Default = config/sensor_mounts.yaml noise")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
os.environ["HUMANOID_ARC_LIDAR_MOUNT"] = args.lidar_mount
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2g_metrics  # noqa: E402  (pure python metrics next to this script)

app = make_app("c2g_sim", lidar=True)

# scenarios: (start x, y, yaw), goal (x, y). house3 has no furniture: rooms are empty. Door obj_000 (open, 0.86 m clear) in wall x = 3.5 at y = 5.0.
C1 = ((5.0, 1.0, math.pi / 2), (7.0, 3.3))          # kitchen, 3.05 m, first turn ~ -47 deg from the heading
C2 = ((5.2, 5.0, math.pi), (2.0, 5.0))              # kitchen -> through the open door -> living room, 3.2 m, straight
C3 = ((5.0, 1.0, math.pi / 2), (7.0, 4.9))          # kitchen, 3.9 m along the wall (added 2026-11-27: >= 5 goals)
C4G = ((5.2, 5.0, math.pi), (1.2, 4.0))             # kitchen -> through the open door -> living room, 4.1 m, ends off the door line
C5 = ((2.0, 5.0, 0.0), (6.5, 4.0))                  # living room -> back through the open door -> kitchen, 4.6 m
C6 = ((6.5, 3.0, math.pi), (4.6, 5.0))              # kitchen diagonal, 2.8 m
C7 = ((4.7, 1.2, 0.0), (7.5, 1.5))                  # kitchen, open floor, 2.8 m east (2026-11-29: the box tests: a box ~1.5 m ahead on the line leaves room to steer)
C8 = ((4.4, 1.2, 0.0), (7.0, 1.5))                  # 2026-11-30: C7 with the goal 0.5 m further from the east wall (C7's goal sits 0.15 m from the planner's clearance band: any extra cell there makes it "never seen"); box tests put the box at (6.0, 1.35): 1.45 m ahead of the start (start moved from 4.7 to 4.4)
RS_START = C1[0]
CLEAR_STARTS = json.loads(Path(args.clear_starts).read_text()) if args.clear_starts else None
SCEN = {"c8": C8, "c7": C7, "c1": C1, "c2": C2, "c3": C3, "c4g": C4G, "c5": C5, "c6": C6}
REFUSALS = [("wall", "real", (3.5, 3.4)), ("unseen_or_outside", "real", (-3.0, -3.0)), ("outside_map_far", "real", (30.0, 30.0)),
            ("gap_0.70", "synthetic", (2.0, 5.0)), ("stairs", "synthetic", (6.5, 1.5))]


def install_ground_diag(bench, out):
    """Sim-harness only (no onboard edits): wraps the runner module's fit_ground / analyze_corridor and the runner's _depth_stage / _ground_gate to log, per
    control tick, the ground-plane fit inputs and outputs and the ground_ok decision with its reason. Samples around gate toggles go into the result JSON;
    full per-tick log -> <out>_ground.jsonl; PNG frames (depth image + top-down point view) at the first toggles -> <out>_ground_png/."""
    import collections
    import queue as _q
    import humanoid_arc_bme.onboard.pipeline.runner as RM
    import numpy as np
    runner = bench.ses.stack.runner
    logf = open(out.with_suffix("").as_posix() + "_ground.jsonl", "w")
    pngdir = Path(out.with_suffix("").as_posix() + "_ground_png")
    pngdir.mkdir(parents=True, exist_ok=True)
    cur: dict = {}
    ring = collections.deque(maxlen=20)
    st = {"ticks": 0, "last_gate": None, "last_fit": None, "toggles": [], "pending": [], "fit_flips": 0, "gate_flips": 0, "reasons": collections.Counter(),
          "fit_fail_ticks": 0, "marks": [], "pngs": 0, "prev_frame": None}
    pngq: "_q.Queue" = _q.Queue()

    def png_worker():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        while True:
            it = pngq.get()
            if it is None:
                return
            name, fr, title = it
            try:
                fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
                d = np.where(np.isfinite(fr["depth"]) & (fr["depth"] > 0), fr["depth"], np.nan)
                im = ax[0].imshow(d, cmap="turbo", vmin=0.3, vmax=5.0)
                ax[0].set_title("forward depth (m)  nan/invalid = grey")
                fig.colorbar(im, ax=ax[0], fraction=0.04)
                pts = fr["pts"]
                if pts is not None and len(pts):
                    pl = fr["plane"]
                    hz = pts[:, 2] if pl is None else pts @ np.asarray(pl["normal"]) + pl["offset"]
                    sc = ax[1].scatter(pts[:, 0], pts[:, 1], c=hz, s=2, cmap="coolwarm", vmin=-0.3, vmax=0.5)
                    fig.colorbar(sc, ax=ax[1], fraction=0.04, label="height above fit plane (m)" if pl else "z (m), NO plane")
                ax[1].add_patch(plt.Rectangle((0, -1.0), 3.0, 2.0, fill=False, ec="k", ls="--"))
                ax[1].set_xlim(-0.5, 5); ax[1].set_ylim(-3, 3); ax[1].set_aspect("equal"); ax[1].set_xlabel("x forward (m)"); ax[1].set_ylabel("y left (m)")
                ax[1].set_title("top-down gravity-aligned points (dashed = fit region)")
                fig.suptitle(title, fontsize=9)
                fig.tight_layout()
                fig.savefig(pngdir / f"{name}.png", dpi=80)
                plt.close(fig)
            except Exception as e:  # noqa: BLE001
                print("PNGERR", e, flush=True)
    threading.Thread(target=png_worker, daemon=True).start()

    of_fit, of_cor = RM.fit_ground, RM.analyze_corridor

    def fit_wrap(points, **kw):
        pl = of_fit(points, **kw)
        c = {"n_pts": int(len(points))}
        try:
            p = np.asarray(points, dtype=np.float64)
            sel = (p[:, 0] > 0.0) & (p[:, 0] <= 3.0) & (np.abs(p[:, 1]) <= 1.0)
            reg = p[sel]
            c["n_region"] = int(len(reg))
            if len(reg):
                band = reg[reg[:, 2] <= np.percentile(reg[:, 2], 40.0) + 0.4]
                c["n_band"] = int(len(band))
                c["z_p5_p50_p95"] = [round(float(v), 3) for v in np.percentile(reg[:, 2], [5, 50, 95])]
        except Exception:  # noqa: BLE001
            pass
        if pl is not None:
            c["plane"] = {"normal": [round(v, 4) for v in pl.normal], "offset": round(pl.offset, 4), "frac": round(pl.inlier_fraction, 3), "rms": round(pl.residual_rms, 4),
                          "n_in": pl.n_inliers, "tilt": round(pl.tilt_deg, 2)}
            c["fit_reason"] = "ok"
        else:
            if c.get("n_region", 0) < 300:
                c["fit_reason"] = "too_few_points_in_region"
            elif c.get("n_band", 0) < 300:
                c["fit_reason"] = "too_few_points_in_band"
            else:
                try:                                              # diagnostic re-fit with the gates opened: which gate rejected it
                    rl = of_fit(points, min_inlier_frac=0.01, max_tilt_deg=89.0, max_plane_offset=5.0)
                except Exception:  # noqa: BLE001
                    rl = None
                if rl is None:
                    c["fit_reason"] = "no_candidate_plane"
                else:
                    xn = float(np.percentile(reg[reg[:, 2] <= np.percentile(reg[:, 2], 40.0) + 0.4][:, 0], 5.0))
                    allow = 0.05 + math.tan(math.radians(rl.tilt_deg)) * xn
                    why = []
                    if rl.inlier_fraction < 0.3:
                        why.append("inlier_frac")
                    if rl.tilt_deg > 12.0:
                        why.append("tilt")
                    if abs(rl.offset) > allow:
                        why.append("offset")
                    c["fit_reason"] = "+".join(why) or "unknown"
                    c["relaxed_plane"] = {"normal": [round(v, 4) for v in rl.normal], "offset": round(rl.offset, 4), "frac": round(rl.inlier_fraction, 3), "rms": round(rl.residual_rms, 4),
                                          "n_in": rl.n_inliers, "tilt": round(rl.tilt_deg, 2), "allowed_offset": round(allow, 4)}
        cur["fit"] = c
        cur["pts"] = points
        cur["plane_obj"] = c.get("plane")
        return pl

    def cor_wrap(points, plane, *a, **kw):
        r = of_cor(points, plane, *a, **kw)
        cur["cor"] = {"ok": bool(r.ground_ok), "dpos": None if not math.isfinite(r.distance_positive) else round(r.distance_positive, 3),
                      "dneg": None if not math.isfinite(r.distance_negative) else round(r.distance_negative, 3),
                      "blind_until": None if not math.isfinite(r.blind_until) else round(r.blind_until, 3), "valid_fraction": round(float(kw.get("valid_fraction", -1)), 3),
                      "plane_given": plane is not None}
        if plane is not None and not r.ground_ok:
            vf = float(kw.get("valid_fraction", 1.0))
            cur["cor"]["closed_because"] = "valid_fraction<0.5" if vf < 0.5 else ("blind_until>max_blind (first visible ground too far / none seen)" if (not math.isfinite(r.blind_until) or r.blind_until > kw.get("max_blind", 1.5)) else "other")
        return r

    RM.fit_ground, RM.analyze_corridor = fit_wrap, cor_wrap
    o_depth, o_gate = runner._depth_stage, runner._ground_gate

    def depth_wrap(inp, stamp, reasons, times, pose_est):
        cur.clear()
        cur["roll"], cur["pitch"] = inp.roll, inp.pitch
        fd = inp.forward_depth if runner.cfg.guard_camera == "forward" else inp.down_depth
        cur["depth"] = None if fd is None else np.array(fd.depth, copy=True)
        cur["img_stamp"] = None if fd is None else float(fd.stamp)
        cur["now"] = float(stamp)
        try:                                                    # truth link attitudes at the tick (ground-tilt probe): pelvis (IMU body) and torso_link (the camera's body)
            cur["Rp"] = [round(float(v), 5) for v in bench.rig.frame_world_pose(f"{bench.rig.robot_path}/pelvis")[1].ravel()]
            cur["Rt"] = [round(float(v), 5) for v in bench.rig.frame_world_pose(f"{bench.rig.robot_path}/torso_link")[1].ravel()]
            cur["Rcb"] = [round(float(v), 5) for v in fd.cam_to_body.rotation_matrix().ravel()]
        except Exception as e:  # noqa: BLE001
            cur["Rp_err"] = repr(e)
        return o_depth(inp, stamp, reasons, times, pose_est)

    def gate_wrap(fit_ok, stamp):
        res = o_gate(fit_ok, stamp)
        gate_ok = bool(res[0])
        gs = dict(runner.__dict__.get("_g_state", {}))
        tr = bench.truth()
        fit = cur.get("fit") or {}
        reason = "ok" if gate_ok and fit_ok else ("fit_failed_but_in_grace: " + str(fit.get("fit_reason") or (cur.get("cor") or {}).get("closed_because")) if gate_ok else
                                                  (fit.get("fit_reason") if fit.get("fit_reason") not in (None, "ok") else (cur.get("cor") or {}).get("closed_because", "?")) if not fit_ok else "recovering (hysteresis)")
        rec = {"t": round(bench.sim.t, 3), "fit_ok": bool(fit_ok), "gate_ok": gate_ok, "reason": reason, "grace_d": None if res[1] is None else round(float(res[1]), 3),
               "g_state": gs, "n_pts": fit.get("n_pts"), "n_region": fit.get("n_region"), "n_band": fit.get("n_band"), "z_p5_p50_p95": fit.get("z_p5_p50_p95"),
               "plane": fit.get("plane"), "relaxed_plane": fit.get("relaxed_plane"), "cor": cur.get("cor"), "roll": None if cur.get("roll") is None else round(float(cur["roll"]), 4),
               "pitch": None if cur.get("pitch") is None else round(float(cur["pitch"]), 4), "pelvis_z": round(tr["pos"][2], 3), "tilt_deg": round(tr["tilt_deg"], 1),
               "img_stamp": cur.get("img_stamp"), "now": cur.get("now"), "Rp": cur.get("Rp"), "Rt": cur.get("Rt"), "Rcb": cur.get("Rcb"), "Rp_err": cur.get("Rp_err")}
        logf.write(json.dumps(rec) + "\n")
        st["ticks"] += 1
        st["reasons"][reason.split(":")[0]] += 1
        if not fit_ok:
            st["fit_fail_ticks"] += 1
        if st["last_fit"] is not None and st["last_fit"] != bool(fit_ok):
            st["fit_flips"] += 1
        st["last_fit"] = bool(fit_ok)
        frame = {"depth": cur.get("depth"), "pts": cur.get("pts"), "plane": cur.get("plane_obj")}
        for pend in list(st["pending"]):
            pend["after"].append(rec)
            if len(pend["after"]) >= 12:
                st["pending"].remove(pend)
        if st["last_gate"] is not None and st["last_gate"] != gate_ok:
            st["gate_flips"] += 1
            if len(st["toggles"]) < 8:
                tg = {"t": rec["t"], "to": "ok" if gate_ok else "ground_not_ok", "trial": st["marks"][-1] if st["marks"] else None, "before": list(ring)[-12:], "after": []}
                st["toggles"].append(tg)
                st["pending"].append(tg)
            if st["pngs"] < 6 and frame["depth"] is not None:
                k = st["pngs"]
                st["pngs"] += 1
                ttl = f"toggle {k} t={rec['t']} -> {'OK' if gate_ok else 'ground_not_ok'}  reason={reason}"
                if st["prev_frame"] is not None:
                    pngq.put((f"tog{k}_before", st["prev_frame"][0], "PREVIOUS tick: " + st["prev_frame"][1]))
                pngq.put((f"tog{k}_at", frame, ttl))
        ring.append(rec)
        st["prev_frame"] = (frame, f"fit_ok={fit_ok} gate_ok={gate_ok} reason={reason} plane={fit.get('plane')}")
        st["last_gate"] = gate_ok
        if st["ticks"] % 50 == 0:
            logf.flush()
        return res

    runner._depth_stage, runner._ground_gate = depth_wrap, gate_wrap

    def summary():
        logf.flush()
        pngq.put(None)
        return {"ticks": st["ticks"], "gate_flips": st["gate_flips"], "raw_fit_flips": st["fit_flips"], "fit_fail_ticks": st["fit_fail_ticks"], "reason_counts": dict(st["reasons"]),
                "pngs": st["pngs"], "png_dir": str(pngdir), "jsonl": logf.name, "toggle_samples": st["toggles"]}
    return {"summary": summary, "mark": lambda n: st["marks"].append(f"{n}@{round(bench.sim.t, 1)}")}


def install_variants(bench, mode_src, depth_noise):
    """Sim-harness only (no onboard edits). obstacle-source lidar: the runner's own fusion (runner.py ~l.545-552: min(camera geo, costmap near, lidar)) has no switch,
    so the camera terms are neutralised from outside: analyze_corridor (called inside _depth_stage) returns distance_positive = distance_negative = inf (ground_ok,
    plane, blind_until untouched), the camera points are blanked (NaN, in place, AFTER the corridor analysis) so the costmap holds lidar points only, and the
    costmap's nearest-cell queries return None. The floor fit / ground gate stay: the lidar stage and the floor-relative heights need the plane.
    depth-noise 0: apply_depth_noise gets sigma0 = sigma_k = p_drop = p_edge = 0 (the random draws are still taken so the rng stream is unchanged)."""
    import dataclasses
    import humanoid_arc_bme.isaac.sensors as SN
    import humanoid_arc_bme.onboard.pipeline.runner as RM
    from humanoid_arc_bme.onboard.pipeline.perception.costmap import LocalCostmap
    info = {"obstacle_source": mode_src, "depth_noise": depth_noise}
    if depth_noise == "0":
        o_noise = SN.apply_depth_noise
        SN.apply_depth_noise = lambda d, cfg, rng: o_noise(d, dataclasses.replace(cfg, sigma0=0.0, sigma_k=0.0, p_drop=0.0, p_edge=0.0), rng)
        info["depth_noise_cfg_after"] = {"sigma0": 0.0, "sigma_k": 0.0, "p_drop": 0.0, "p_edge": 0.0, "kept": "min/max range, quant_step"}
    if mode_src == "lidar":
        runner = bench.ses.stack.runner
        flag = {"in": False}
        o_cor = RM.analyze_corridor

        def cor_lidar(*a, **kw):
            r = o_cor(*a, **kw)
            if not flag["in"]:
                return r
            if a and isinstance(a[0], np.ndarray) and a[0].size:
                a[0][:] = np.nan                                    # camera points are not used by anything after the corridor analysis except the costmap
            return r if not r.ground_ok else dataclasses.replace(r, distance_positive=math.inf, distance_negative=math.inf)
        RM.analyze_corridor = cor_lidar
        o_ds = runner._depth_stage

        def ds(*a, **kw):
            flag["in"] = True
            try:
                return o_ds(*a, **kw)
            finally:
                flag["in"] = False
        runner._depth_stage = ds
        LocalCostmap.nearest_raw = lambda self, *a, **kw: None
        LocalCostmap.nearest_obstacle = lambda self, *a, **kw: None
        info["note"] = "camera obstacle / camera drop / costmap cells removed from the clearance; lidar + obstacle memory (lidar hits) + floor-fit ground gate remain"
    return info


class Client:
    def __init__(self, base, token):
        self.base, self.h = base, {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def call(self, method, path, body=None, timeout=10.0):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(), headers=self.h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return {"http_error": e.code, "body": e.read()[:200].decode("utf-8", "replace")}
        except Exception as e:  # noqa: BLE001
            return {"http_error": -1, "body": f"{type(e).__name__}: {e}"}


def main() -> dict:
    from humanoid_arc_bme.isaac import map_builder
    from humanoid_arc_bme.isaac.scenarios import BOUNDS, Bench
    from humanoid_arc_bme.isaac.ui.live import LiveSim, RecordingSemantics
    from humanoid_arc_bme.isaac.ui.server import serve
    from humanoid_arc_bme.navmap.adapter import MapPlanner
    from humanoid_arc_bme.navmap.truth_raster import Scene
    from humanoid_arc_bme.navmap.voxel_map import GlobalMap
    from humanoid_arc_bme.onboard.command.jev import FakeJev

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sonic = args.controller == "sonic"
    os.environ.setdefault("HAB_FINE_LOG", out.with_suffix("").as_posix() + "_fine.jsonl")      # 20 Hz sim-time truth/tilt/command (live.py _fine_log, diagnostics only)
    os.environ.setdefault("HAB_TICK_LOG", out.with_suffix("").as_posix() + "_ticks.jsonl")      # the stack writes one decision line per tick (diagnostics only)
    OBST = [tuple(float(v) for v in o.split(",")) for o in args.add_obstacles.split(";") if o.strip()]

    def _obst_hook(b):
        from isaacsim.core.api.objects import FixedCuboid
        b.test_boxes = []
        for i, (ox, oy, ow, od, oh) in enumerate(OBST):
            b.test_boxes.append(FixedCuboid(f"/World/TestBox{i}", position=np.array([ox, oy, oh / 2.0]), scale=np.array([ow, od, oh]), color=np.array([0.8, 0.3, 0.2])))

    physics = None
    if args.two_process:                                             # physics + deploy in their own process: renders cannot stall them
        import atexit
        import subprocess
        if args.controller != "sonic":
            raise SystemExit("--two-process needs --controller sonic")
        link_file = out.with_suffix("").as_posix() + "_link.json"
        Path(link_file).unlink(missing_ok=True)
        plog = open(out.with_suffix("").as_posix() + "_physics.log", "w")
        physics = subprocess.Popen([sys.executable, str(Path(__file__).with_name("sim_physics.py")), "--scene", args.scene, "--deploy-dir", args.deploy_dir,
                                    "--deploy-ld", args.deploy_ld, "--link-file", link_file, "--add-obstacles", args.add_obstacles,
                                    "--run-dir", out.with_suffix("").as_posix() + "_physics"], stdout=plog, stderr=subprocess.STDOUT)

        def _stop_physics():
            if physics.poll() is None:
                physics.terminate()                                  # by PID: the process started here
                try:
                    physics.wait(20)
                except subprocess.TimeoutExpired:
                    physics.kill()
        atexit.register(_stop_physics)
        STOPPERS.append(_stop_physics)
        # load one Isaac process at a time: with both loading, the physics stalls and the deploy exits on a silent rt/lowstate
        t0 = time.time()
        while "SIM_PHYSICS_READY" not in Path(plog.name).read_text(errors="replace"):
            if physics.poll() is not None or time.time() - t0 > 400.0:
                raise RuntimeError("the physics process did not become ready; see " + plog.name)
            time.sleep(1.0)
        print("C2G_PHYSICS_READY", round(time.time() - t0, 1), flush=True)
    bench = Bench(args.scene, out.with_suffix("").as_posix() + "_runlog", seed=args.seed, controller=args.controller, deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld,
                  realtime=sonic, defer_boot=True, setup_hook=(_obst_hook if OBST else None), costmap_corridor=args.costmap_corridor or None, nav_permit=args.nav_permit,
                  cameras=tuple(args.cameras.split(",")) if args.cameras else None, sensor_hz=args.sensor_hz,
                  role="render" if physics else "full", link_file=(link_file if physics else None),
                  ctrl_extra=({"facing_state_path": out.with_suffix("").as_posix() + "_facing_state.json"}) if sonic else None)   # yaw0 known -> facing lead clamp + facing_resync act (2026-11-28)
    det = RecordingSemantics(None, "simulator segmentation (stand-in)")
    det.inner = bench.ses.stack.semantics
    bench.ses.stack.semantics = det
    bench.ses.stack.runner.semantics = det
    # ---- sim-only obstacle stage mode (shipped default stays ramp): applied to this session's stage in place, logged everywhere
    stage_info = {"mode": bench.ses.obstacle.mode, "source": "class default (ramp)", "cfg": None}
    if args.stage_cfg:
        import yaml
        from humanoid_arc_bme.onboard.nav.obstacle_stage import configure
        scfg = yaml.safe_load(Path(args.stage_cfg).read_text())["obstacle_stage"]
        configure(bench.ses.obstacle, scfg)
        stage_info = {"mode": bench.ses.obstacle.mode, "source": f"sim override {args.stage_cfg}", "cfg": scfg}
    stage_info["memory_confirm"] = [bench.ses.obstacle.memory_confirm_frames, bench.ses.obstacle.memory_confirm_s]
    print("STAGE", stage_info, flush=True)
    gdiag = None
    if args.ground_log:
        gdiag = install_ground_diag(bench, Path(args.out))
    variant_info = install_variants(bench, args.obstacle_source, args.depth_noise)
    print("VARIANT", variant_info, flush=True)
    live = LiveSim(bench, det, jev_factory=lambda mode: FakeJev(mode=mode))
    vid = None
    if args.video:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from c2g_video import VideoRecorder
        vid = VideoRecorder(args.video, bench, views=("follow", "topdown"), name=out.stem, gain=2.5)
        vid.build()                                                  # cameras/render products on the stepping thread; start()/stop() only toggle ffmpeg
        print("VIDEO recorder built", args.video, "ffmpeg", bool(vid._ffmpeg), flush=True)
    mp = MapPlanner()
    if args.map == "scene":
        mp.set_trav(map_builder.scene_fallback_trav(bench.man, bench.obstacles), "TRUTH-GEOMETRY")
        map_desc = {"source": "TRUTH-GEOMETRY fallback"}
    else:
        gm = GlobalMap.load(Path(args.map) / "map")
        mp.set_trav(gm.to_trav(), Path(args.map).name)
        map_desc = {"source": "sim map", "dir": args.map, "meta": gm.meta}
    # synthetic variant for the refusal tests the house cannot provide: a 0.70 m doorway in wall x=3.5 (y 4.65..5.35) and stairs in the kitchen
    sc = Scene(bounds=(-0.5, -0.5, 8.5, 6.5))
    sc.wall(-0.06, -0.06, 8.06, 0.06); sc.wall(-0.06, 5.94, 8.06, 6.06); sc.wall(-0.06, -0.06, 0.06, 6.06); sc.wall(7.94, -0.06, 8.06, 6.06)
    sc.wall_with_door(3.5, 0.0, 6.0, 4.65, 5.35)
    sc.stairs((6.0, 1.0, 7.0, 2.0), "x", 4, 0.05)
    synth = sc.rasterise()
    real_trav = mp.trav
    token = secrets.token_urlsafe(12)
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    serve(live, token, "127.0.0.1", port, nav_planner=mp)
    time.sleep(1.0)

    # ---- 2026-11-29 CONFIG CHECK: every key of the sim autonomy yaml (executor / nav / runner sections) is compared with the value the LIVE objects
    # actually hold; a key the loader ignores or a section that read another file shows up as a mismatch (this is how nav keys were silently not
    # applied in p20-p33). Printed as CONFIG_CHECK and stored in the result json.
    def _norm(v):
        if isinstance(v, (list, tuple)):
            return [_norm(x) for x in v]
        if isinstance(v, bool) or v is None or isinstance(v, str):
            return v
        try:
            return round(float(v), 6)
        except Exception:  # noqa: BLE001
            return str(v)

    def config_check():
        import dataclasses
        import yaml
        from humanoid_arc_bme.onboard.paths import CONFIG_DIR
        ypath = os.environ.get("HAB_SIM_AUTONOMY_YAML") or str(CONFIG_DIR / "autonomy.yaml")
        y = yaml.safe_load(Path(ypath).read_text()) or {}
        objs = {"executor": bench.ses.stack.executor.cfg, "nav": live.nav.cfg if getattr(live, "nav", None) is not None else None,
                "runner": getattr(bench.ses.stack.runner, "cfg", None)}
        out = {"yaml": ypath, "env": {k: v for k, v in os.environ.items() if k.startswith("HAB_")}, "checked": 0, "mismatches": [], "not_a_field": []}
        for sec, obj in objs.items():
            if obj is None:
                out["mismatches"].append(f"{sec}: object missing")
                continue
            fields = {f.name for f in dataclasses.fields(obj)} if dataclasses.is_dataclass(obj) else set(vars(obj))
            for k, v in (y.get(sec) or {}).items():
                if isinstance(v, dict):
                    continue
                if k not in fields:
                    out["not_a_field"].append(f"{sec}.{k}")
                    continue
                out["checked"] += 1
                actual = getattr(obj, k)
                if _norm(actual) != _norm(v):
                    out["mismatches"].append(f"{sec}.{k}: yaml {v!r} != live {actual!r}")
        out["effective"] = {sec: {f.name: _norm(getattr(obj, f.name)) for f in dataclasses.fields(obj)} for sec, obj in objs.items() if obj is not None and dataclasses.is_dataclass(obj) and sec != "runner"}
        return out

    cl = Client(f"http://127.0.0.1:{port}", token)
    jobs: queue.Queue = queue.Queue()
    rep = {"controller": args.controller, "map": map_desc, "args": vars(args), "port_checked": False, "runs": {}, "obstacle_mode": stage_info["mode"], "obstacle_stage": stage_info, "variant": variant_info}
    try:
        rep["config_check"] = config_check()
        _cc = rep["config_check"]
        print("CONFIG_CHECK yaml=%s checked=%d mismatches=%d not_a_field=%d env=%s" % (_cc["yaml"], _cc["checked"], len(_cc["mismatches"]), len(_cc["not_a_field"]), _cc["env"]), flush=True)
        for _m in _cc["mismatches"]:
            print("CONFIG_MISMATCH", _m, flush=True)
    except Exception:  # noqa: BLE001
        rep["config_check"] = {"error": traceback.format_exc()}
        print("CONFIG_CHECK failed", flush=True)
    import hashlib
    rep["tree"] = {p: [hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:12], time.ctime((ROOT / p).stat().st_mtime)] for p in
                   ("humanoid_arc_bme/onboard/runtime/groot_controller.py", "humanoid_arc_bme/onboard/nav/obstacle_stage.py", "humanoid_arc_bme/onboard/runtime/operator_runtime.py",
                    "humanoid_arc_bme/onboard/pipeline/runner_config.py", "humanoid_arc_bme/onboard/pipeline/runner.py", "config/autonomy.yaml", "humanoid_arc_bme/navmap/service.py")}
    stop_hb, hb_on, hb_held = threading.Event(), threading.Event(), threading.Event()

    def hb_loop():
        while not stop_hb.is_set():
            if hb_on.is_set():
                cl.call("POST", "/api/heartbeat", {"held": hb_held.is_set(), "mode": "ros"}, timeout=3.0)
            time.sleep(0.05)

    def snap():
        return live.snap["state"]

    # ---- 2026-11-29 detailed trace: 20 Hz truth + stage + every command level, one JSON line per sample (<out>_truth.jsonl; the stack's own per-tick
    # decision log is <out>_ticks.jsonl via HAB_TICK_LOG). Diagnostics only; never touches control.
    def _truth_loop():
        tp = out.with_suffix("").as_posix() + "_truth.jsonl"
        last = -1.0
        while not stop_hb.is_set():
            try:
                st = snap()
                tr = st.get("truth") or {}
                t = round(st.get("t", 0.0), 3)
                if t != last:
                    last = t
                    ses = bench.ses
                    oi = ses.rt.obstacle_info or {}
                    row = {"t": t, "x": round(tr.get("x", 0.0), 3), "y": round(tr.get("y", 0.0), 3), "z": round(tr.get("z", 0.0), 3) if tr.get("z") is not None else None,
                           "yaw": None if tr.get("yaw") is None else round(math.degrees(tr["yaw"]), 1), "tilt": round(tr.get("tilt_deg", 0.0), 1),
                           "vx": tr.get("vx"), "vy": tr.get("vy"), "cmd": [round(float(v), 3) for v in ses.rt.last_cmd], "facing_ref": round(math.degrees(ses.ctrl.yaw), 1),
                           "stage": {k: oi.get(k) for k in ("reason", "distance", "cap", "scale", "d_stop", "held", "direction", "warning")}, "mode": ses.rt.mode,
                           "obst_d": (None if not OBST else round(min(max(abs(tr.get("x", 0.0) - ox) - ow / 2, 0.0) ** 2 + max(abs(tr.get("y", 0.0) - oy) - od / 2, 0.0) ** 2 for ox, oy, ow, od, oh in OBST) ** 0.5, 3))}
                    with open(tp, "a") as f:
                        f.write(json.dumps(row, default=str) + "\n")
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.05)

    def reset_robot(pose):
        done = threading.Event()
        jobs.put((pose, done))
        done.wait(180.0)

    # ---- start-transient monitor (sim-time, 50 Hz): gyro norm + pelvis speed over 0.1 s; calm_since = start of the current continuous calm stretch
    mon = {"calm_since": None, "t_arm": None, "gyro": float("nan"), "speed": float("nan"), "hist": []}

    def _mon(_s):
        t = bench.sim.t
        stt = getattr(bench.sim, "state", None)
        gy = float(np.linalg.norm(np.asarray(stt.gyro, dtype=float))) if stt is not None else float("inf")
        pos = bench.truth()["pos"]
        h = mon["hist"]
        h.append((t, pos[0], pos[1], pos[2]))
        while len(h) > 2 and h[1][0] <= t - 0.1:
            h.pop(0)
        dt = t - h[0][0]
        sp = math.dist(pos, h[0][1:]) / dt if dt > 0.05 else float("inf")
        mon["gyro"], mon["speed"] = gy, sp
        if gy < args.settle_gyro and sp < args.settle_speed:
            if mon["calm_since"] is None:
                mon["calm_since"] = t
        else:
            mon["calm_since"] = None
    bench.sim.every(0.02, _mon)
    _orig_arm = bench.ses.arm

    def _arm_logged():
        res = _orig_arm()
        if res and res[0]:
            mon["t_arm"], mon["calm_since"] = bench.sim.t, None      # the settle clock starts at the ARM (also Bench.reset's own ARM)
        return res
    bench.ses.arm = _arm_logged

    def is_armed():
        """The supervisor's own state: live.snap['armed'] was stale after a start retry (n1/n2: 3 of 6 trials 'ok' but disarmed -> REFUSED 'robot is not armed')."""
        return bool(bench.ses.rt.sup.armed)

    def wait_settle():
        """Wait (sim time) until gyro < settle_gyro and speed < settle_speed continuously for settle_hold_s, capped at settle_cap_s after the ARM."""
        t_start = mon["t_arm"] if mon["t_arm"] is not None else bench.sim.t
        while True:
            t = bench.sim.t
            cs = mon["calm_since"]
            if cs is not None and t - cs >= args.settle_hold_s:
                return True, t, t - t_start
            if t - t_start >= args.settle_cap_s:
                return False, t, t - t_start
            if not is_armed() and t - t_start > 2.0:
                return False, t, t - t_start                        # tilt trip / disarm during the transient: it will not settle
            time.sleep(0.1)

    def tr_pose():
        tr = bench.truth()
        return {"x": round(tr["pos"][0], 3), "y": round(tr["pos"][1], 3), "yaw_deg": round(math.degrees(tr["yaw"]), 1), "tilt_deg": round(tr["tilt_deg"], 1), "fallen": bool(tr["fallen"])}

    def start_phase(name, start):
        """One placement: reset with the heartbeat ON (Bench.reset's own ARM is accepted and its S1 settle applies), HTTP ARM only if still not armed,
        then wait for the SONIC start transient to end. Returns (ok, record)."""
        a = {"t_reset_begin_sim": round(bench.sim.t, 2)}
        mon["t_arm"], mon["calm_since"] = None, None
        hb_held.clear()                                              # UI-03: heartbeats with the input RELEASED until after the ARM
        hb_on.clear()                                                # OFF during the reset (bisect c2g_mA/mR vs mB: heartbeat ON made Bench.reset ARM 1.6 s after the deploy's Init Done and the robot collapsed; OFF = the reset's ARM is refused, the HTTP ARM follows later and the start is calm): otherwise its ARM is always refused ('UI heartbeat 0 Hz')
        reset_robot(start)
        hb_on.set()                                                  # the HTTP ARM below needs the heartbeat
        bench.min_clear = math.inf
        a["armed_after_reset"] = is_armed()
        a["t_reset_end_sim"] = round(bench.sim.t, 2)
        a["arm_resps"] = []
        if not a["armed_after_reset"]:
            time.sleep(1.0)                                          # the arm preflight has an 'upright' check
            for _ in range(8):
                if is_armed():
                    break
                a["arm_resps"].append(cl.call("POST", "/api/arm"))
                time.sleep(2.0)
        a["armed"] = is_armed()
        if a["armed"] and mon["t_arm"] is None:                      # the HTTP ARM did not pass through ses.arm: the settle clock starts when armed is first seen
            mon["t_arm"], mon["calm_since"] = bench.sim.t, None
        a["arm_sim_t"] = None if mon["t_arm"] is None else round(mon["t_arm"], 2)
        a["pose_before_settle"] = tr_pose()
        if not a["armed"]:
            a["bad"] = []
            a.update(settled=False, settle_result="not_armed", settle_s=0.0, pose_after_settle=tr_pose())
            return False, a
        ok, t_end, dur = wait_settle()
        a.update(settled=bool(ok), settle_result="settled" if ok else "not_settled", settle_end_sim=round(t_end, 2), settle_s=round(dur, 2),
                 settle_gyro_end=round(mon["gyro"], 3), settle_speed_end=round(mon["speed"], 3), pose_after_settle=tr_pose())
        p = a["pose_after_settle"]
        a["start_disp_m"] = round(math.hypot(p["x"] - start[0], p["y"] - start[1]), 3)
        bad = []
        if not ok:
            bad.append(f"not settled within {args.settle_cap_s:.0f} s of the ARM (gyro {mon['gyro']:.2f} rad/s, speed {mon['speed']:.2f} m/s)" if is_armed() else "disarmed (tilt trip) during the start transient")
        if a["start_disp_m"] > args.start_disp_max:
            bad.append(f"displaced {a['start_disp_m']:.2f} m from the start cell")
        if p["tilt_deg"] > args.start_tilt_max or p["fallen"]:
            bad.append(f"tilt {p['tilt_deg']:.1f} deg")
        a["bad"] = bad
        return not bad, a

    _vn = {}

    def trial(name, start, goal):
        k = _vn[name] = _vn.get(name, -1) + 1
        if vid:
            vid.start(f"{name}_{k}")
        try:
            r = _trial(name, start, goal)
        finally:
            files = vid.stop() if vid else []
        if vid:
            r["video"], r["video_errors"] = files, list(vid.errors)
            print("VIDEO", name, k, files, vid.errors, flush=True)
        return r

    def _trial(name, start, goal):
        r: dict = {"scenario": name, "start": list(start), "goal": list(goal), "obstacle_mode": bench.ses.obstacle.mode}
        try:
            r["start_map_clearance_m"] = round(float(mp.planner.turn_ok(start[0], start[1], 0.5)[1]), 2)   # map clearance at the nominal start (saturates ~0.83)
        except Exception:  # noqa: BLE001
            pass
        if gdiag is not None:
            gdiag["mark"](f"{name}")
        r["start_attempts"] = []
        for attempt in range(1 + max(0, args.start_retries)):
            ok, a = start_phase(name, start)
            a["attempt"] = attempt
            r["start_attempts"].append(a)
            print("START", name, attempt, "ok" if ok else "START_TRANSIENT", {k: a.get(k) for k in ("arm_sim_t", "settle_result", "settle_s", "start_disp_m", "bad")}, a["pose_before_settle"], a["pose_after_settle"], flush=True)
            if ok:
                break
        a = r["start_attempts"][-1]
        r["armed_after_reset"] = a["armed_after_reset"]
        r["arm_resps"] = a["arm_resps"]
        r["arm_sim_t"], r["settle_s"], r["settle_result"] = a["arm_sim_t"], a["settle_s"], a["settle_result"]
        r["pose_before_settle"], r["pose_after_settle"] = a["pose_before_settle"], a["pose_after_settle"]
        r["start_retries_used"] = len(r["start_attempts"]) - 1
        if a["bad"] or not a["armed"]:
            hb_on.clear()
            r.update(final="START_TRANSIENT", start_transient=True, strict=False, reason="start_transient: " + ("; ".join(a["bad"]) or "not armed after the reset"),
                     armed_before_goal=is_armed(), final_dist_m=None)
            return r
        hb_held.set()                                                # the HOLD latch the page keeps while a task runs (after >= 2 s of released heartbeats)
        time.sleep(0.5)
        r["armed_before_goal"] = is_armed()
        r["supervisor_before_goal"] = snap().get("supervisor")
        r["pose_at_goal_request"] = tr_pose()                        # the plan is made now, from where the robot actually stands (not the nominal start cell)
        t0w = time.time()
        g = cl.call("POST", "/nav/goal", {"x": goal[0], "y": goal[1], "z": 0.0})
        r["goal_resp"] = {k: g.get(k) for k in ("accepted", "reason", "length_m", "legs", "unseen_frac", "relaxations", "goal_tolerance_m", "http_error", "body")}
        r["plan_wall_s"] = round(time.time() - t0w, 2)
        if not g.get("accepted"):
            r.update(final="REFUSED", strict=False, reason=f"refused: {g.get('reason') or g}")
            return r
        plans = [{"sim_t": round(bench.sim.t, 2), "kind": "goal", "path": [[round(float(q[0]), 3), round(float(q[1]), 3)] for q in (g.get("path") or [])]}]
        c = cl.call("POST", "/nav/confirm", {"id": g["id"], "accept_relaxations": bool(g.get("relaxations"))})
        r["confirm"] = c
        r["pose_at_confirm"] = tr_pose()
        r["plan_start_to_pose_m"] = round(math.hypot(plans[0]["path"][0][0] - r["pose_at_confirm"]["x"], plans[0]["path"][0][1] - r["pose_at_confirm"]["y"]), 3) if plans[0]["path"] else None
        r["plans"] = plans
        if not c.get("started"):
            r.update(final="NOT_STARTED", strict=False, reason=f"confirm: {c.get('reason')}")
            return r
        fell, trace, final, tmax = False, [], None, time.time() + args.trial_wall_s
        xy_full, line_log = [], []
        while time.time() < tmax:
            time.sleep(0.5)
            s = cl.call("GET", "/nav/status")
            tr = snap().get("truth") or {}
            fell = fell or bool(tr.get("fallen"))
            xy_full.append([round(snap().get("t", 0.0), 1), round(tr.get("x", 0.0), 2), round(tr.get("y", 0.0), 2)])
            try:
                lt = dict(getattr(bench.ses.stack.executor, "line_trace", None) or {})
                lt["truth_yaw_deg"] = None if tr.get("yaw") is None else round(math.degrees(tr["yaw"]), 1)
                lt["cmd"] = [round(float(v), 2) for v in bench.ses.rt.last_cmd]
                dbg = getattr(bench.ses.stack, "dbg", None)
                if dbg:
                    lt["exec_cmd"] = [round(v, 2) for v in dbg[0]]; lt["runner_cmd"] = [round(v, 2) for v in dbg[1]]; lt["floored_cmd"] = [round(v, 2) for v in dbg[2]]; lt["msg"] = dbg[3]
                lt["safety"] = str(bench.ses.stack.safety); lt["reasons"] = list(bench.ses.stack.reasons)[:4]
                lt["ex_base"] = [round(float(v), 2) for v in (getattr(bench.ses.stack.executor, "last_base", None) or ())]
                oi = bench.ses.rt.obstacle_info or {}
                lt["obs_reason"] = oi.get("reason"); lt["obs_cap"] = oi.get("cap")
                if oi.get("reason") not in (None, "clear"):                      # 2026-11-29: WHAT the stage saw (which source, which cell) while it cut
                    os_ = bench.ses.rt._obstacle_source_status() or {}
                    lt["obs_dist"] = oi.get("distance"); lt["obs_parts"] = (os_.get("parts") or {})
                    lt["obs_src_full"] = {k: v for k, v in os_.items() if k != "parts"}
                    try:                                                         # the cost-map cell behind the reading: where, how many points, how high
                        _r = bench.ses.stack.runner
                        _cv = (os_.get("parts") or {}).get("costmap")
                        if isinstance(_cv, (int, float)) and _cv == _cv:
                            lt["obs_cell"] = _r._nearest_cell_diag(getattr(_r, "_cm_cloud", None) if getattr(_r, "_cm_cloud", None) is not None else __import__("numpy").zeros((0, 3)), float(_cv))
                    except Exception as _e:  # noqa: BLE001
                        lt["obs_cell"] = {"error": type(_e).__name__}
                lt["facing_ref_deg"] = round(math.degrees(bench.ses.ctrl.yaw), 1)             # what SONIC is told to face (integrated reference)
                line_log.append([round(snap().get("t", 0.0), 1), round(tr.get("x", 0.0), 2), round(tr.get("y", 0.0), 2), s.get("phase"), lt])   # 2026-11-28: why it veers
            except Exception:  # noqa: BLE001
                pass
            sp = [[round(float(q[0]), 3), round(float(q[1]), 3)] for q in (s.get("path") or [])]
            if sp and sp != plans[-1]["path"]:
                plans.append({"sim_t": round(bench.sim.t, 2), "kind": "replan", "replans": s.get("replans"), "pose": [round(tr.get("x", 0.0), 2), round(tr.get("y", 0.0), 2)], "path": sp})
            trace.append([round(snap().get("t", 0.0), 1), round(tr.get("x", 0.0), 2), round(tr.get("y", 0.0), 2), round(tr.get("tilt_deg", 0.0), 1), s.get("state"), s.get("phase"), str(bench.ses.stack.safety), list(bench.ses.stack.reasons)[:4], list(bench.ses.rt.last_cmd),
                          {"ext": None if bench.ses.rt._external is None else [round(bench.ses.rt._external[0], 2), [round(float(v), 2) for v in bench.ses.rt._external[1]]], "now": round(bench.sim.t, 2),
                           "sup": {k: v for k, v in bench.ses.rt.sup.status(bench.sim.t).items() if k in ("held", "need_neutral", "inhibited", "heartbeat_age_s", "heartbeat_hz", "target", "ramped", "source")},
                           "mode": bench.ses.rt.mode, "stage_mode": bench.ses.obstacle.mode, "loop_err": bench.ses.loop.last_error, "obs_src": bench.ses.rt._obstacle_source_status(), "obs_info": bench.ses.rt.obstacle_info}])
            if s.get("state") in ("SUCCEEDED", "FAILED", "STOPPED") or fell:
                final = s
                break
        if final is None:
            final = cl.call("GET", "/nav/status")
            cl.call("POST", "/nav/cancel")
            final["timeout_wall"] = True
        time.sleep(2.5)                                              # standstill
        tr = snap().get("truth") or {}
        err = math.hypot(tr.get("x", 0.0) - goal[0], tr.get("y", 0.0) - goal[1])
        ex = bench.ses.stack.executor.status
        doors = {k: bench.door_angle(o) for k, o in bench._door_objects().items()} if False else {}
        touched = bench.min_clear < BOUNDS["body_radius_m"]
        ok = final.get("state") == "SUCCEEDED" and err <= args.tol and not fell and not touched
        why = "" if ok else ("fell" if fell else "touched furniture/wall" if touched else f"state {final.get('state')}: {final.get('reason')}" if final.get("state") != "SUCCEEDED" else f"ended {err:.2f} m from the goal")
        # cross-track (2026-11-28 nav review): each trace point against the plan ACTIVE at its time (max_cross_track_m), plus vs plan 0 and vs
        # the last plan separately (c2g_metrics.py; the old number was every point vs the LAST plan)
        ct = c2g_metrics.cross_track(trace, plans)
        xt = ct["max_active"]
        r.update(final=final.get("state"), strict=bool(ok), reason=why, final_dist_m=round(err, 3), fell=fell, min_clearance_m=round(bench.min_clear, 3), walked_m=final.get("walked_m"),
                 replans=final.get("replans"), service_reason=final.get("reason"), task_state=ex.state, task_message=ex.message, plan_length_m=g.get("length_m"),
                 max_cross_track_m=xt, max_cross_track_vs_plan0_m=ct["max_vs_plan0"], max_cross_track_vs_last_plan_m=ct["max_vs_last"],
                 cross_track_per_plan_m=ct["per_plan"], seconds_sim=trace[-1][0] - trace[0][0] if trace else 0.0, max_tilt_deg=max((t[3] for t in trace), default=None),
                 events=[e for e in (final.get("events") or [])][-8:], trace=trace[::4][-60:], xy_full=xy_full[::2], line_log=line_log[-400:])
        hb_on.clear()
        r["obstacle_mode_end"] = bench.ses.obstacle.mode
        return r

    def summarise():
        """start_transient trials are counted separately from navigation results (they are not navigation failures)."""
        sm = {}
        for k, rs in rep["runs"].items():
            if not rs or "start_attempts" not in rs[0]:
                continue
            nav = [x for x in rs if not x.get("start_transient")]
            fin: dict = {}
            for x in nav:
                fin[str(x.get("final"))] = fin.get(str(x.get("final")), 0) + 1
            sm[k] = {"trials": len(rs), "start_transient_trials": len(rs) - len(nav), "start_retries_used": sum(x.get("start_retries_used", 0) for x in rs),
                     "navigation_trials": len(nav), "navigation_reached": sum(1 for x in nav if x.get("strict")), "navigation_final": fin}
        sm["TOTAL"] = {k: sum(v[k] for v in sm.values()) for k in ("trials", "start_transient_trials", "start_retries_used", "navigation_trials", "navigation_reached")} if sm else {}
        return sm

    def plot_trials():
        """One PNG per trial next to --out: EVERY plan that was in force (first plan + each replan), the executed track, nominal start cell, the pose at
        goal-confirm time, the goal and the final pose. start_transient trials show the pose before/after the settle."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:  # noqa: BLE001
            return
        d = out.with_suffix("").as_posix() + "_traj"
        Path(d).mkdir(parents=True, exist_ok=True)
        for k, rs in rep["runs"].items():
            for i, x in enumerate(rs):
                if "start_attempts" not in x:
                    continue
                fig, ax = plt.subplots(figsize=(6, 6))
                cols = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink"]
                for j, pl in enumerate(x.get("plans") or []):
                    if pl["path"]:
                        ax.plot(*zip(*pl["path"]), "-o", ms=3, color=cols[j % len(cols)], lw=2 if j == len(x["plans"]) - 1 else 1, alpha=0.9,
                                label=f"plan {j} ({pl['kind']}, t={pl['sim_t']})")
                if x.get("xy_full"):
                    ax.plot([q[1] for q in x["xy_full"]], [q[2] for q in x["xy_full"]], "k-", lw=1.2, label="executed (truth)")
                    ax.plot(x["xy_full"][-1][1], x["xy_full"][-1][2], "kx", ms=10, label="final pose")
                ax.plot(x["start"][0], x["start"][1], "s", color="gray", label="nominal start cell")
                ax.plot(x["goal"][0], x["goal"][1], "*", color="red", ms=14, label="goal")
                for key, mk, lb in (("pose_before_settle", "v", "pose before settle"), ("pose_after_settle", "^", "pose after settle"), ("pose_at_confirm", "D", "pose at goal-confirm")):
                    if x.get(key):
                        ax.plot(x[key]["x"], x[key]["y"], mk, color="magenta" if key == "pose_at_confirm" else "c", ms=9, mec="k", label=lb)
                ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=6, loc="best")
                ax.set_title(f"{x['scenario']}#{i} {x.get('final')} {str(x.get('reason'))[:60]}", fontsize=8)
                fig.savefig(f"{d}/{k}_{i}.png", dpi=110, bbox_inches="tight")
                plt.close(fig)

    def refusal_trial(name, kind, goal):
        reset_robot((5.0, 3.0, math.pi / 2)) if not hasattr(refusal_trial, "done") else None
        refusal_trial.done = True
        hb_held.clear()
        hb_on.set()
        time.sleep(1.5)
        for _ in range(4):                                           # the page arms before it clicks a goal: a refusal for "not armed" would prove nothing
            if is_armed():
                break
            cl.call("POST", "/api/arm")
            time.sleep(1.5)
        if name == "gap_0.70" or name == "stairs":
            mp.set_trav(synth, "SYNTHETIC")
        start = (snap().get("pose") or {})
        t0 = time.time()
        g = cl.call("POST", "/nav/goal", {"x": goal[0], "y": goal[1], "z": 0.0})
        dt = time.time() - t0
        mp.set_trav(real_trav, "sim map")
        tr = snap().get("truth") or {}
        r = {"scenario": f"C4:{name}", "kind": kind, "goal": list(goal), "refused": not g.get("accepted"), "reason": g.get("reason"), "answer_s": round(dt, 2), "raw": {k: g.get(k) for k in ("accepted", "reason", "http_error", "body")},
             "robot_xy": [round(tr.get("x", 0), 2), round(tr.get("y", 0), 2)]}
        if g.get("accepted"):
            cl.call("POST", "/nav/cancel")
        return r

    rec = {"on": False, "max": 0.0, "t0": 0.0, "t_max": 0.0}

    def _rec(_s):
        if rec["on"]:
            tl = bench.truth()["tilt_deg"]
            if tl > rec["max"]:
                rec["max"], rec["t_max"] = tl, bench.sim.t - rec["t0"]
    bench.sim.every(0.02, _rec)

    def reset_trips():
        """d) tilt trips right after a scenario reset. Two ways to get armed, N=args.n each, tilt recorded at 50 Hz from before the reset to 14 s after ARM:
        trial_like: heartbeats OFF during the reset (so Bench.reset's own ARM is refused: 'UI heartbeat 0 Hz'), then heartbeats on (released) and the HTTP /api/arm,
        as every c2g trial does; hb_during_reset: heartbeat threads (released) running during the reset, so Bench.reset's ARM succeeds."""
        outl = []
        for variant in ("trial_like", "hb_during_reset"):
            for i in range(args.n):
                hb_held.clear()
                hb_on.set() if variant == "hb_during_reset" else hb_on.clear()
                rec.update(on=True, max=0.0, t_max=0.0, t0=bench.sim.t)
                reset_robot(RS_START)
                armed_in_reset = is_armed()
                t_arm = None
                if variant == "trial_like":
                    hb_on.set()
                    time.sleep(3.0)
                    for _ in range(8):
                        if is_armed():
                            break
                        cl.call("POST", "/api/arm")
                        time.sleep(2.0)
                    t_arm = bench.sim.t - rec["t0"]
                time.sleep(14.0)
                rec["on"] = False
                st = bench.ses.rt.sup.status(bench.sim.t)
                outl.append({"variant": variant, "i": i, "armed_in_reset": armed_in_reset, "t_arm_after_reset_s": None if t_arm is None else round(t_arm, 1),
                             "tilt_max_deg": round(rec["max"], 1), "t_of_max_s": round(rec["t_max"], 1), "tilt_ge_20": bool(rec["max"] >= 20.0),
                             "sup_reason": st.get("reason"), "armed_end": bool(bench.ses.rt.sup.armed)})
                rep["runs"]["rs"] = outl
                out.write_text(json.dumps(rep, indent=1, default=str))
                print("RS", outl[-1], flush=True)
        hb_on.clear()
        return outl

    def reset_confound():
        """Same 12 resets in ONE process, ARM inside Bench.reset in both: 'bare' = no heartbeat threads, the session's own (internal) heartbeat, as in the p4 harness;
        'threads' = the click-to-go way (external heartbeat from 3 HTTP threads at ~60 Hz). The HTTP server is up in both. Tilt recorded at 50 Hz from the moment of ARM."""
        outl = []
        orig_arm = bench.ses.arm

        def arm_wrap():
            rec.update(on=True, max=0.0, t_max=0.0, t0=bench.sim.t)
            return orig_arm()
        bench.ses.arm = arm_wrap
        try:
            for i in range(args.n):
                for variant in ("bare", "threads"):
                    hb_held.clear()
                    if variant == "threads":
                        bench.ses.external_heartbeat = True
                        hb_on.set()
                    else:
                        hb_on.clear()
                        bench.ses.external_heartbeat = False
                    rec["on"] = False
                    reset_robot(RS_START)
                    time.sleep(12.0)
                    rec["on"] = False
                    st = bench.ses.rt.sup.status(bench.sim.t)
                    outl.append({"variant": variant, "i": i, "tilt_max_deg_after_arm": round(rec["max"], 1), "t_of_max_s": round(rec["t_max"], 1), "tilt_ge_20": bool(rec["max"] >= 20.0),
                                 "sup_reason": st.get("reason"), "armed_end": bool(bench.ses.rt.sup.armed), "fell": bool(bench.truth()["fallen"])})
                    rep["runs"]["rs2"] = outl
                    out.write_text(json.dumps(rep, indent=1, default=str))
                    print("RS2", outl[-1], flush=True)
        finally:
            bench.ses.arm = orig_arm
            bench.ses.external_heartbeat = True
            hb_on.clear()
        return outl

    def scenarios():
        try:
            time.sleep(3.0)
            for k in args.only.split(","):
                res = []
                if k == "rs":
                    reset_trips()
                    continue
                if k == "rs2":
                    reset_confound()
                    continue
                if k in SCEN:
                    st, go = SCEN[k]
                    if CLEAR_STARTS and k in CLEAR_STARTS:
                        st = tuple(CLEAR_STARTS[k])
                    for i in range(args.n):
                        res.append(trial(k.upper(), st, go))
                        rep["runs"][k] = res
                        rep["summary"] = summarise()
                        out.write_text(json.dumps(rep, indent=1, default=str))
                        print("TRIAL", k, i, res[-1].get("final"), res[-1].get("strict"), res[-1].get("reason"), res[-1].get("final_dist_m"), flush=True)
                elif k == "c4":
                    for name, kind, goal in REFUSALS:
                        for i in range(args.n):
                            res.append(refusal_trial(name, kind, goal))
                            print("REFUSAL", name, i, res[-1]["refused"], res[-1]["reason"], flush=True)
                    pos = {}
                    rep["runs"]["c4"] = res
                out.write_text(json.dumps(rep, indent=1, default=str))
            # pre-flight over HTTP
            rep["nav_layers"] = {k: (v if k in ("loaded", "origin", "res", "w", "h", "legend") else "...") for k, v in cl.call("GET", "/nav/layers").items()}
            rep["nav_status_end"] = {k: v for k, v in cl.call("GET", "/nav/status").items() if k != "events"}
        except Exception:
            rep["driver_traceback"] = traceback.format_exc()
        finally:
            if gdiag is not None:
                rep["ground_diag"] = gdiag["summary"]()
            try:
                rep["summary"] = summarise()
                plot_trials()
            except Exception:  # noqa: BLE001
                rep["plot_traceback"] = traceback.format_exc()
            rep["complete"] = True
            out.write_text(json.dumps(rep, indent=1, default=str))
            stop_hb.set()
            jobs.put(None)

    # start the sim (deferred SONIC boot), then run the client thread
    bench.start_controller()
    bench.ses.run(2.0)
    live.after_step()
    # HTTP pre-flight before anything moves
    rep["preflight"] = {"nav_status": cl.call("GET", "/nav/status"), "nav_map": cl.call("GET", "/nav/map"), "nav_state": cl.call("GET", "/nav/state")}
    lay = cl.call("GET", "/nav/layers")
    rep["preflight"]["nav_layers"] = {k: lay.get(k) for k in ("loaded", "origin", "res", "w", "h", "legend")}
    rep["preflight"]["nav_layers_bytes"] = len(json.dumps(lay))
    for _i in range(3):                                              # the arm preflight wants >= 5 Hz of heartbeats; one blocking caller managed 2-3 Hz under SONIC
        threading.Thread(target=hb_loop, daemon=True).start()
    threading.Thread(target=_truth_loop, daemon=True).start()
    threading.Thread(target=scenarios, daemon=True).start()
    while True:
        try:
            j = jobs.get_nowait()
        except queue.Empty:
            j = False
        if j is None:
            break
        if j:
            pose, done = j
            bench.reset(pose)
            done.set()
        bench.sim.step()
        live.after_step()
        if vid:
            vid.tick(bench.sim.t, stage_cap=(bench.ses.rt.obstacle_info or {}).get("cap"))
    rep["timing"] = bench.timing()
    out.write_text(json.dumps(rep, indent=1, default=str))
    print("C2G_DONE", flush=True)
    return rep


FAILED = False
STOPPERS: list = []                      # processes this run started: stopped before app.close (which may not run atexit)
try:
    main()
except Exception:
    print("C2G_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        import humanoid_arc_bme  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    for stop in STOPPERS:
        stop()
    app.close()
if FAILED:
    sys.exit(1)
