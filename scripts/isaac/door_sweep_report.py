"""Summarise door_plan.py sweep runs: success rates, failure categories, tilt, and stance features vs outcome. Plain Python.

    python3 scripts/isaac/door_sweep_report.py GATES_DIR PREFIX [PREFIX ...] [--guard-logs LOGDIR] [--json out.json]

A run counts only if its JSON exists and its guard log (LOGDIR/<name>.guard.txt) has no "event pause" (paused runs are invalid; door_sweep.sh
renames them *.pausedN.json). Success = the door held in the hand at >= 30 / >= 80 deg (door_plan "result").
"""
import argparse
import glob
import json
import os
import statistics as stt

ap = argparse.ArgumentParser()
ap.add_argument("gates")
ap.add_argument("prefix", nargs="+")
ap.add_argument("--guard-logs", required=True, help="folder of the guard logs")
ap.add_argument("--json", default="")
a = ap.parse_args()

def held_through(d):
    """Door angle (deg) reached with the STRICT grasp (|pocket offset| across < 2 cm, along < 4.5 cm; the bar is vertical so 'along' = wrist z
    = the log's pocket_off_cm[2]) held without a break since the door passed 2 deg. From the 0.5 s log (runs before this flag existed)."""
    best = 0.0
    for e in d.get("log", []):
        if e.get("phase") != "pull":
            continue
        x, y, z = e["pocket_off_cm"]
        ok = (x * x + y * y) ** 0.5 < 2.0 and abs(z) < 4.5
        if ok:
            best = max(best, e["door_deg"])
        elif e["door_deg"] > 2.0:
            break
    return round(best, 1)


def strict_result(d):
    ht = d.get("pull_stats", {}).get("held_through_deg")                   # per-tick value (door_plan from 2026-11-26 00:40); else from the 0.5 s log
    ht = held_through(d) if ht is None else ht
    if d.get("fell_any"):
        return "fail", ht
    return ("success_80" if ht >= 80 else "success_30" if ht >= 30 else "fail"), ht


def reclass(d):
    """Failure category recomputed from the 0.5 s log (fixes door_plan's grip_lost, which fired on the last tick only; reviewer finding):
    grip_lost = the bar left the pocket for >= 1 s (2 log entries) and was never held again, with held_max < 80."""
    if d.get("result") == "success_80":
        return None
    if d.get("grasp_at_close", {}).get("ok") and not d.get("fell_any"):
        L = [e for e in d.get("log", []) if e.get("phase") == "pull"]
        brk = next((e for e in L if e["door_deg"] > 2.0 and not ((e["pocket_off_cm"][0] ** 2 + e["pocket_off_cm"][1] ** 2) ** 0.5 < 2.0 and abs(e["pocket_off_cm"][2]) < 4.5)), None)
        if brk is not None and brk["door_deg"] < 80.0 and max((e["door_deg"] for e in L), default=0) - brk["door_deg"] > 5.0:
            return "grip_slip"                  # the strict grasp broke and the door still moved > 5 deg after: shoved/slid, not held
    if not d.get("grasp_at_close", {}).get("ok"):
        return "no_grasp"
    if d.get("fell_any"):
        return "fall"
    L = [e for e in d.get("log", []) if e.get("phase") == "pull"]
    if L:
        last_held = max((i for i, e in enumerate(L) if e.get("held")), default=-1)
        if len(L) - 1 - last_held >= 2:
            return "grip_lost"
    st = d.get("pull_stats", {})
    if st.get("frac_base_lag", 0) > 0.3:
        return "base_lag"
    if st.get("frac_arm_stretch", 0) > 0.3:
        return "arm_stretch"
    return "stall"


rows = []
for pre in a.prefix:
    for f in sorted(glob.glob(os.path.join(a.gates, pre + "*.json"))):
        if ".paused" in f:
            continue
        name = os.path.basename(f)[:-5]
        g = os.path.join(a.guard_logs, name + ".guard.txt")
        paused = os.path.exists(g) and "event pause" in open(g).read()
        d = json.load(open(f))
        if "result" not in d:
            continue
        d["result_loose"] = d["result"]
        d["result"], ht = strict_result(d)
        c = d.get("candidate", {})
        ft = c.get("features", {})
        v = d.get("variation", {})
        rows.append({"name": name, "mode": d.get("mode"), "paused": paused, "result": d["result"], "failure": reclass(d), "failure_runtime": d.get("failure"),
                     "base_ahead_max_deg": round(-min([e.get("base_lag_deg", 0) for e in d.get("log", []) if e.get("phase") == "pull"] or [0]), 1),
                     "held_max": ht, "held_loose": d.get("pull_stats", {}).get("held_max_deg"), "result_loose": d["result_loose"], "door_max": d.get("pull_door_max_deg"), "max_tilt": d.get("max_tilt_deg"),
                     "fell": d.get("fell_any"), "grasp_close_ok": d.get("grasp_at_close", {}).get("ok"), "stance_err_cm": d.get("stance_error_cm"),
                     "mass": round(v.get("mass_scale", 1), 2), "fric": round(v.get("friction_scale", 1), 2), "damp": round(v.get("damping_scale", 1), 2),
                     "dz_cm": round(100 * v.get("handle_dz", 0), 1), "fault": v.get("fault"), "pose_err": v.get("pose_err"),
                     "margin_rank": c.get("margin_rank"), "stance": [round(x, 2) for x in c.get("stance_xy", [])], "heading": round(c.get("heading_deg", 0)),
                     "jamb_min": d.get("pull_stats", {}).get("jamb_min_dist_m"), "beyond_plane": d.get("beyond_door_plane_m"),
                     **{k: ft.get(k) for k in ("margin", "lag_tol_deg", "lead_tol_deg", "arm_dev_pre", "sh_roll", "hinge_dist_m", "jamb_clear_m", "approach_deg")},
                     "score": c.get("score"), "push_strict": d.get("push_strict"), "pass": {k: (d.get("pass") or {}).get(k) for k in ("jamb_min_m", "leaf_min_m", "beyond_plane_m")}})
valid = [r for r in rows if not r["paused"]]
out = {"n_total": len(rows), "n_paused_excluded": len(rows) - len(valid), "by_mode": {}}
for mode in ("pull", "push"):
    R = [r for r in valid if r["mode"] == mode]
    if not R:
        continue
    n = len(R)
    cats = {}
    for r in R:
        if r["result"] != "success_80":
            cats[r["failure"]] = cats.get(r["failure"], 0) + 1
    tilts = [r["max_tilt"] for r in R if r["max_tilt"] is not None]
    out["by_mode"][mode] = {"n": n, "ge30_loose": sum(r["result_loose"] in ("success_30", "success_80") for r in R), "ge80_loose": sum(r["result_loose"] == "success_80" for r in R),
                            "ge30": sum(r["result"] in ("success_30", "success_80") for r in R), "ge80": sum(r["result"] == "success_80" for r in R),
                            "falls": sum(bool(r["fell"]) for r in R), "failures_below_80": cats,
                            "max_tilt_deg": {"median": round(stt.median(tilts), 1), "max": max(tilts), "per_run": tilts} if tilts else None,
                            "held_max_deg_per_run": [r["held_max"] for r in R]}
for mode in ("push",):
    P = [r for r in valid if r["mode"] == mode and r.get("push_strict")]
    if P:
        out["push_release"] = {k: sum(bool(r["push_strict"][k]) for r in P) for k in ("opened_ok", "jamb_ok", "passed", "success", "success_with_pass")}
        out["push_release"]["n"] = len(P)
        out["push_release"]["jamb_min_m_per_run"] = [r["push_strict"]["jamb_min_m"] for r in P]
out["runs"] = rows
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
print("\nname                 mode res        failure      held  tilt  rank stance        hd   mg     lag lead dev  jamb  fault        m    f    d    dz")
for r in rows:
    print(f"{r['name'][:20]:20s} {r['mode']:4s} {r['result']:10s} {str(r['failure']):12s} {r['held_max']!s:5s} {r['max_tilt']!s:5s} {r['margin_rank']!s:4s} {str(r['stance']):13s} "
          f"{r['hinge_dist_m']!s:5s} {r['margin']!s:6s} {r['lag_tol_deg']!s:4s} {r['lead_tol_deg']!s:4s} {r['arm_dev_pre']!s:5s} {r['jamb_min']!s:5s} {str(r['fault']):12s} "
          f"{r['mass']} {r['fric']} {r['damp']} {r['dz_cm']}{'  PAUSED' if r['paused'] else ''}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
