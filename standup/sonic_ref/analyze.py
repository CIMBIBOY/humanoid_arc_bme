"""Analyse getup_ref_sim.py results: per trial pelvis z / tilt vs the reference, joint tracking error, outcome; plot; frame sheet.

    python analyze.py results/NAME.json motions/getup_v8_ref [--frames TRIAL]
Writes results/NAME_summary.json, plots/NAME.png, plots/NAME_t{TRIAL}_frames.png (MuJoCo kinematic replay of the Isaac log).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M2I = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
LEGS = list(range(12))


def load_ref(d):
    jp = np.loadtxt(Path(d) / "joint_pos.csv", delimiter=",", skiprows=1)
    bp = np.loadtxt(Path(d) / "body_pos.csv", delimiter=",", skiprows=1)
    bq = np.loadtxt(Path(d) / "body_quat.csv", delimiter=",", skiprows=1)
    qm = np.zeros_like(jp)
    qm[:, M2I] = jp
    x, y = bq[:, 1], bq[:, 2]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return qm, bp[:, 2], tilt


def analyse_trial(tr, ref):
    qm, rz, rtilt = ref
    n = len(qm)
    L = tr["log"]
    ex = [e[1] for e in tr.get("events", []) if e[0] == "deploy_exited"]
    if not L or tr.get("t_play") is None or ex:
        return {"trial": tr["trial"], "valid": False, "hold_mode": tr.get("hold_mode"),
                "why": (tr.get("error") or "")[-300:] or (f"deploy stopped itself at {ex[0]} s (Lost LowState: simulation stalled)" if ex else "no play")}
    t = np.array([e["t"] for e in L])
    z = np.array([e["pos"][2] for e in L])
    tilt = np.array([e["tilt"] for e in L])
    q = np.array([e["q"] for e in L])
    tp, clip = tr["t_play"], tr["clip_s"]
    f = np.clip(np.round((t - tp) * 50).astype(int), 0, n - 1)
    f[t < tp] = 0
    err = np.abs(q - qm[f])
    rms = np.sqrt((err ** 2).mean(1))
    rms_legs = np.sqrt((err[:, LEGS] ** 2).mean(1))
    playing = (t >= tp) & (t <= tp + clip)
    t_end = tp + clip
    at_end = np.argmin(np.abs(t - t_end))
    t_idle = tr.get("t_idle")
    idle_mask = (t >= (t_idle or 1e9))
    stood_end = bool(z[at_end] >= 0.70 and tilt[at_end] < 15)
    out = {
        "trial": tr["trial"], "valid": True, "hold_mode": tr.get("hold_mode"), "yaw0": tr.get("yaw0"), "events": tr["events"],
        "z_max_during_clip": round(float(z[playing].max()), 3), "z_at_clip_end": round(float(z[at_end]), 3),
        "tilt_at_clip_end": round(float(tilt[at_end]), 1), "stood_at_clip_end": stood_end,
        "z_final": round(float(z[-1]), 3), "tilt_final": round(float(tilt[-1]), 1),
        "stood_final": bool(z[-1] >= 0.70 and tilt[-1] < 15),
        "z_min_after_idle_key": round(float(z[idle_mask].min()), 3) if idle_mask.any() else None,
        "joint_rms_err_rad_median_during_clip": round(float(np.median(rms[playing])), 3),
        "joint_rms_err_rad_p90_during_clip": round(float(np.percentile(rms[playing], 90)), 3),
        "leg_rms_err_rad_median_during_clip": round(float(np.median(rms_legs[playing])), 3),
        "joint_rms_err_first_2s_of_clip": round(float(np.median(rms[(t >= tp) & (t < tp + 2)])), 3),
        "ref_tracking_z_err_median": round(float(np.median(np.abs(z[playing] - rz[f[playing]]))), 3),
        "final": tr.get("final"),
    }
    # time where the reference reaches given milestones vs whether the robot did
    for name, rt in (("sit_ref_t8", 8.0), ("crouch_ref_t15", 15.0), ("rise_ref_t20", 20.0)):
        i = np.argmin(np.abs(t - (tp + rt)))
        k = min(int(rt * 50), n - 1)
        out[name] = {"robot_z": round(float(z[i]), 3), "ref_z": round(float(rz[k]), 3), "robot_tilt": round(float(tilt[i]), 1),
                     "ref_tilt": round(float(rtilt[k]), 1), "joint_rms": round(float(rms[i]), 3)}
    series = {"t": t - tp, "z": z, "tilt": tilt, "rms": rms, "rms_legs": rms_legs, "rz": rz[f], "rtilt": rtilt[f], "q": q, "qref": qm[f],
              "t_idle": (t_idle - tp) if t_idle else None, "clip": clip}
    return out, series


def frames(tr, path, every=2.0):
    sys.path.insert(0, str(HERE.parent / "scripted"))
    import mujoco
    import gsim
    m = gsim.build_model()
    d = mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in gsim.JOINTS])
    r = mujoco.Renderer(m, 480, 640)
    shots = []
    tp = tr["t_play"]
    last = -1e9
    for e in tr["log"]:
        if e["t"] - last < every - 1e-6:
            continue
        last = e["t"]
        d.qpos[:3] = [0, 0, e["pos"][2]]
        d.qpos[3:7] = e["quat"]
        d.qpos[qadr] = e["q"]
        mujoco.mj_kinematics(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, max(0.15, 0.6 * e["pos"][2])]
        cam.distance, cam.azimuth, cam.elevation = 2.4, 90.0 + math.degrees(tr.get("yaw0") or 0.0), -12
        r.update_scene(d, camera=cam)
        shots.append((r.render().copy(), f"t_clip={e['t'] - tp:.1f} z={e['pos'][2]:.2f} tilt={e['tilt']:.0f}"))
    from PIL import Image, ImageDraw
    cols, size = 7, (320, 240)
    rows = (len(shots) + cols - 1) // cols
    sheet = Image.new("RGB", (size[0] * cols, size[1] * rows), (255, 255, 255))
    for k, (img, label) in enumerate(shots):
        im = Image.fromarray(img).resize(size)
        ImageDraw.Draw(im).text((5, 5), label, fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * size[0], (k // cols) * size[1]))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("ref")
    ap.add_argument("--frames", type=int, action="append", default=[])
    a = ap.parse_args()
    R = json.load(open(a.result))
    ref = load_ref(a.ref)
    name = Path(a.result).stem
    rows, ser = [], []
    for tr in R["trials"]:
        r = analyse_trial(tr, ref)
        if isinstance(r, tuple):
            rows.append(r[0])
            r[1]["trial"] = tr["trial"]
            r[1]["mode"] = tr.get("hold_mode")
            ser.append(r[1])
        else:
            rows.append(r)
    valid = [r for r in rows if r.get("valid")]
    by_mode = {m: {"n_valid": sum(1 for r in valid if r["hold_mode"] == m), "stood_at_clip_end": sum(r["stood_at_clip_end"] for r in valid if r["hold_mode"] == m)}
               for m in sorted({r.get("hold_mode") for r in valid})}
    summ = {"run": name, "n_valid": len(valid), "n_invalid": len(rows) - len(valid), "by_mode": by_mode, "stood_at_clip_end": sum(r["stood_at_clip_end"] for r in valid),
            "stood_final": sum(r["stood_final"] for r in valid),
            "z_max_during_clip": [r["z_max_during_clip"] for r in valid],
            "joint_rms_median": [r["joint_rms_err_rad_median_during_clip"] for r in valid], "trials": rows}
    Path(HERE / "results" / f"{name}_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "trials"}, default=str))
    for r in valid:
        print(json.dumps({k: v for k, v in r.items() if k not in ("events", "final")}, default=str))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for k, s in enumerate(ser):
        c = f"C{k}"
        ax[0].plot(s["t"], s["z"], c, lw=1, label=f"trial {s['trial']} ({s['mode']})")
        ax[1].plot(s["t"], s["tilt"], c, lw=1)
        ax[2].plot(s["t"], s["rms"], c, lw=1)
        ax[3].plot(s["t"], s["q"][:, 3], c, lw=1)
        if s["t_idle"] is not None:
            for x in ax:
                x.axvline(s["t_idle"], color=c, ls=":", lw=0.8)
    if ser:
        s = ser[0]
        ax[0].plot(s["t"], s["rz"], "k--", lw=2, label="reference")
        ax[1].plot(s["t"], s["rtilt"], "k--", lw=2)
        ax[3].plot(s["t"], s["qref"][:, 3], "k--", lw=2)
        for x in ax:
            x.axvline(0, color="k", lw=0.8)
            x.axvline(s["clip"], color="k", lw=0.8)
    ax[0].set_ylabel("pelvis z (m)")
    ax[0].legend(fontsize=7)
    ax[1].set_ylabel("pelvis tilt (deg)")
    ax[2].set_ylabel("joint RMS err vs ref (rad)")
    ax[3].set_ylabel("left knee (rad)")
    ax[3].set_xlabel("s after T (play); vertical lines: play, clip end; dotted: Enter (planner idle)")
    ax[0].set_title(name)
    plt.tight_layout()
    plt.savefig(HERE / "plots" / f"{name}.png", dpi=75)
    for k in a.frames:
        frames(R["trials"][k], str(HERE / "plots" / f"{name}_t{k}_frames.png"))


if __name__ == "__main__":
    main()
