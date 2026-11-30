"""Door preflight and offline dry run: computes and logs every command of a door stage and SENDS NONE (this module imports no transport).

    python -m humanoid_arc_bme.onboard.skills.door_dryrun --task config/door_task.yaml --skill config/door_skill.yaml \\
        --limits config/g1_limits.yaml --stage touch --handle handle.json --pose 0.95,1.55,1.5708 [--joints joints.json] --out door_dry.jsonl

Inputs come from the robot: the handle estimate (`--handle` JSON {"center", "axis", "normal"[, "standoff_m", "length_m"]} in the map
frame, or `--depth` an .npz with depth, fx, fy, cx, cy, cam_R, cam_pos in the map frame, run through handle_detect), the localizer pose
and optionally a snapshot of the measured joints. The stage is then executed against the kinematic stand-in (door_sim.py) built from the
same door estimate, so the log holds the complete command sequence the skill would send for this door from this pose.

The preflight (`door_preflight`) is printed first; exit code 1 when a required check fails. Checks: configuration present and valid, the
S1 limits against SONIC's minimum walk, reverse walking for a pull, the handle estimate (kind, orientation, length, height against the
task, range, normal toward the robot), the hinge estimate, a feasible plan (stance, clearance), joint feedback completeness, the clocks
(runtime/preflight.check_clock). The battery is NOT read by this code base (rt/lowstate has no battery field here): it is reported
"unknown" and must be checked on the vendor remote/app.

What this does NOT verify: forces, balance, slip, SONIC's tracking, the real hand, the real door, perception on the real camera.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..api.safety import Limits, load_limits
from ..g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
from .door import DoorSkill, DoorSkillConfig, free_air_handle, load_door_skill_config
from .door_runner import _jsonable, step_record
from .door_sim import KinematicDoorWorld, StandInParams, run
from .door_task import DoorGeometry, DoorTask, load_door_task


@dataclass
class Check:
    name: str
    status: str            # ok | fail | unknown
    detail: str
    required: bool = True

    def to_dict(self):
        return {"name": self.name, "status": self.status, "detail": self.detail, "required": self.required}


def handle_from_json(d: dict):
    return SimpleNamespace(center=np.array(d["center"], float), axis=np.array(d.get("axis", (0, 0, 1)), float),
                           plane_normal=np.array(d["normal"], float), standoff_m=float(d.get("standoff_m", 0.04)),
                           kind=d.get("kind", "bar"), orientation=d.get("orientation", "vertical"), length_m=float(d.get("length_m", 0.12)))


def handle_from_npz(path):
    from ..perception.handle_detect import depth_to_world, detect_handle

    d = np.load(path)
    pts = depth_to_world(d["depth"], float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]), d["cam_R"], d["cam_pos"])
    cam = np.asarray(d["cam_pos"], float)
    fwd = np.asarray(d["cam_R"], float)[:, 2]
    fwd = fwd[:2] / max(np.linalg.norm(fwd[:2]), 1e-9)
    roi = np.array([cam[0] + fwd[0], cam[1] + fwd[1], 1.0])
    return detect_handle(pts, roi, camera_pos=cam)


def door_preflight(task: DoorTask | None, cfg: DoorSkillConfig | None, limits: Limits | None, handle, pose, joints=None,
                   plan: bool = True) -> list[Check]:
    out: list[Check] = []
    out.append(Check("door_task", "ok" if task else "fail", f"{task.name}: {task.mode}, hinge {task.hinge_side}, width {task.door_width_m} m"
                     if task else "no valid door task"))
    out.append(Check("door_skill_config", "ok" if cfg else "fail", f"stage {cfg.stage}" if cfg else "no valid skill config"))
    out.append(Check("s1_limits", "ok" if limits else "fail", "loaded" if limits else "no valid S1 limits"))
    if not (task and cfg and limits):
        return out
    out.append(Check("limits_validated_on_robot", "ok" if limits.validated_on_robot else "unknown",
                     "validated" if limits.validated_on_robot else "placeholders (validated_on_robot: false)", required=False))
    vmax = max(limits.base_vel_max[0], limits.base_vel_max[1])
    needs_base = cfg.stage == "full"
    out.append(Check("base_vs_min_walk", "ok" if vmax >= cfg.min_walk_mps else ("fail" if needs_base else "unknown"),
                     f"S1 base max {vmax:.2f} m/s vs SONIC min walk {cfg.min_walk_mps:.2f} m/s"
                     + ("" if vmax >= cfg.min_walk_mps else ": the base cannot walk; only stages without walking can run"),
                     required=needs_base))
    if task.mode == "pull" and cfg.stage == "full":
        out.append(Check("pull_reverse", "ok" if cfg.allow_reverse else "fail",
                         "reverse walking allowed (rear clear, spotter)" if cfg.allow_reverse else
                         "a pull needs reverse walking; allow_reverse is false (and the runtime blocks rear motion without a rear sensor)"))
    if joints is not None:
        missing = [n for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS if n not in joints]
        out.append(Check("joint_feedback", "fail" if missing else "ok", f"missing {missing[:3]}..." if missing else "all upper-body and hand joints"))
    if pose is None:
        out.append(Check("pose", "fail", "no localizer pose"))
        return out
    out.append(Check("pose", "ok", f"({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)"))
    if cfg.stage == "reach_free_air":
        out.append(Check("handle", "ok", "virtual bar (free air)", required=False))
    elif handle is None:
        out.append(Check("handle", "fail", "no handle estimate"))
        return out
    else:
        c = np.asarray(handle.center, float)
        probs = []
        if getattr(handle, "kind", "bar") != "bar" or getattr(handle, "orientation", "vertical") != "vertical":
            probs.append(f"{getattr(handle, 'kind', '?')}/{getattr(handle, 'orientation', '?')} (need a vertical bar)")
        if not 0.06 <= float(getattr(handle, "length_m", 0.12)) <= 0.40:
            probs.append(f"length {getattr(handle, 'length_m', 0):.2f} m")
        if abs(c[2] - task.handle_height_m) > task.handle_height_tol_m:
            probs.append(f"height {c[2]:.2f} m vs task {task.handle_height_m:.2f} m")
        rng = math.hypot(c[0] - pose[0], c[1] - pose[1])
        if rng > cfg.handle_max_range_m:
            probs.append(f"range {rng:.2f} m > {cfg.handle_max_range_m} m")
        n = np.asarray(handle.plane_normal, float)
        if float(n[:2] @ (np.array(pose[:2]) - c[:2])) <= 0:
            probs.append("door normal points away from the robot")
        conf = getattr(handle, "confidence", None)
        out.append(Check("handle", "fail" if probs else "ok", "; ".join(probs) if probs else
                         f"bar at ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}), {100 * float(getattr(handle, 'length_m', 0)):.0f} cm, range {rng:.2f} m"
                         + ("" if conf is None else f", confidence {conf:.2f}")))
        if probs:
            return out
        geo = DoorGeometry.from_handle(task, handle.center, handle.axis, handle.plane_normal, getattr(handle, "standoff_m", None))
        hd = math.hypot(geo.hinge[0] - pose[0], geo.hinge[1] - pose[1])
        out.append(Check("hinge", "ok" if hd < 2.5 else "fail", f"hinge at ({geo.hinge[0]:.2f}, {geo.hinge[1]:.2f}), {hd:.2f} m from the robot; "
                         f"opens {'toward' if task.mode == 'pull' else 'away from'} the robot"))
    try:
        from ..runtime.preflight import check_clock

        for it in check_clock():
            out.append(Check(it.name, it.status, it.detail, required=it.required))
    except Exception as e:  # noqa: BLE001
        out.append(Check("clock", "unknown", f"clock check unavailable: {e}", required=False))
    out.append(Check("battery", "unknown", "not read by this code base: check the vendor remote/app before every stage", required=False))
    if plan:
        skill = DoorSkill(task, replace(cfg, plan_candidates_per_tick=10_000, plan_in_thread=False, plan_budget_s=1e9), limits)
        h = handle if cfg.stage != "reach_free_air" else free_air_handle(pose, skill.kin, cfg)
        jt = joints if joints is not None else _default_joints()
        from .door import DoorObservation
        st = skill.start(0.0, DoorObservation(0.0, tuple(pose), jt), h)
        st = skill.step(0.05, DoorObservation(0.05, tuple(pose), jt)) if st.status == "running" else st
        if st.status == "running" and skill.phase == "walk":
            c = skill.cand
            out.append(Check("plan", "ok", f"stance ({c.stance_xy[0]:.2f}, {c.stance_xy[1]:.2f}) heading {math.degrees(c.heading):.0f} deg, "
                             f"walk {math.hypot(c.stance_xy[0] - pose[0], c.stance_xy[1] - pose[1]):.2f} m, planned clearance "
                             f"{100 * skill.plan_clearance:.0f} cm, joint margin {c.margin:.2f}, {len(skill._cands)} candidates"))
        else:
            out.append(Check("plan", "fail", st.reason or f"plan ended in {skill.phase}"))
    return out


def _default_joints() -> dict:
    from .door import CHAIN, SONIC_DEFAULT_CHAIN

    j = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
    j.update(zip(CHAIN, SONIC_DEFAULT_CHAIN))
    return j


def check_step(st, limits: Limits, min_walk: float) -> list[str]:
    """Invariant violations of one computed command (empty = fine)."""
    bad = []
    vx, vy, wz = st.base
    sp = math.hypot(vx, vy)
    if sp != 0.0 and sp < min_walk - 1e-9 and not (st.info or {}).get("ramp"):
        bad.append(f"walk command {sp:.3f} m/s below min walk (not a ramp from rest)")
    for v, m, k in zip(st.base, limits.base_vel_max, ("vx", "vy", "wz")):
        if abs(v) > m + 1e-9:
            bad.append(f"{k} {v:.3f} beyond S1 {m}")
    if st.arm is not None:
        for names, vals in ((UPPER_BODY_JOINTS, st.arm.body), (LEFT_HAND_JOINTS, st.arm.left), (RIGHT_HAND_JOINTS, st.arm.right)):
            for n, v in zip(names, vals):
                lo, hi = limits.joint_range(n)
                if not lo - 1e-9 <= v <= hi + 1e-9:
                    bad.append(f"{n} {v:.3f} outside S1 [{lo:.3f}, {hi:.3f}]")
    return bad


def dry_run(task, cfg, limits, handle, pose, joints=None, out_path=None, t_max=240.0) -> dict:
    """Run the stage against the stand-in; log every computed command (JSONL) and check each against S1. Sends nothing."""
    cfg = replace(cfg, plan_in_thread=False, plan_budget_s=1e9)        # offline: the stand-in's clock runs faster than the wall clock
    skill = DoorSkill(task, cfg, limits)
    if cfg.stage == "reach_free_air":
        handle = free_air_handle(pose, skill.kin, cfg)
        geo = DoorGeometry.from_handle(task, handle.center, handle.axis, handle.plane_normal, 0.04)
    else:
        geo = DoorGeometry.from_handle(task, handle.center, handle.axis, handle.plane_normal, getattr(handle, "standoff_m", None))
    world = KinematicDoorWorld(geo, pose, StandInParams(min_walk_mps=cfg.min_walk_mps, pelvis_z=cfg.pelvis_height_m, fk_bias_true=tuple(cfg.fk_bias)))
    if joints:
        world.joints.update({k: float(v) for k, v in joints.items() if k in world.joints})
    violations, n = [], [0]
    f = open(out_path, "w") if out_path else None

    def sink(st):
        n[0] += 1
        bad = check_step(st, limits, cfg.min_walk_mps)
        violations.extend(bad)
        if f:
            f.write(json.dumps({"t": round(world.t, 3), **step_record(st), "violations": bad}, default=_jsonable) + "\n")
    try:
        last = run(skill, world, handle, sink=sink, t_max=t_max)
    finally:
        if f:
            f.close()
    return {"status": last.status, "reason": last.reason, "phases": [e["phase"] for e in skill.log if "phase" in e and "abort" not in e and "failed" not in e],
            "commands": n[0], "violations": violations[:20], "n_violations": len(violations),
            "standin_door_deg": round(math.degrees(world.door), 1), "log": skill.log}


def main(argv=None) -> int:
    from ..paths import CONFIG_DIR, DEFAULT_LIMITS

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default=str(CONFIG_DIR / "door_task.yaml"))
    ap.add_argument("--skill", default=str(CONFIG_DIR / "door_skill.yaml"))
    ap.add_argument("--limits", default=str(DEFAULT_LIMITS))
    ap.add_argument("--stage", choices=("full", "touch", "reach_free_air"), default=None, help="override the skill file's stage")
    ap.add_argument("--handle", default="", help="handle JSON (map frame)")
    ap.add_argument("--depth", default="", help="depth .npz (map frame camera pose) to run the handle detector on")
    ap.add_argument("--pose", required=True, help="x,y,yaw of the robot in the map frame (rad)")
    ap.add_argument("--joints", default="", help="JSON {joint name: rad} of the measured joints")
    ap.add_argument("--out", default="door_dry_run.jsonl")
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args(argv)
    task = cfg = limits = None
    errs = []
    for label, fn in (("task", lambda: load_door_task(a.task)), ("skill", lambda: load_door_skill_config(a.skill)), ("limits", lambda: load_limits(a.limits))):
        try:
            v = fn()
        except Exception as e:  # noqa: BLE001
            errs.append(f"{label}: {e}")
            v = None
        if label == "task":
            task = v
        elif label == "skill":
            cfg = v
        else:
            limits = v
    if cfg is not None and a.stage:
        cfg = replace(cfg, stage=a.stage)
    pose = tuple(float(v) for v in a.pose.split(","))
    joints = json.loads(Path(a.joints).read_text()) if a.joints else None
    handle = handle_from_json(json.loads(Path(a.handle).read_text())) if a.handle else (handle_from_npz(a.depth) if a.depth else None)
    checks = door_preflight(task, cfg, limits, handle, pose, joints)
    for e in errs:
        print("CONFIG ERROR", e)
    for c in checks:
        print(f"[{c.status:7s}] {'*' if c.required else ' '} {c.name}: {c.detail}")
    failed = [c.name for c in checks if c.required and c.status != "ok"]
    if failed or a.preflight_only:
        print("PREFLIGHT", "FAIL " + ", ".join(failed) if failed else "OK")
        return 1 if failed else 0
    res = dry_run(task, cfg, limits, handle, pose, joints, a.out)
    print("DRY RUN (stand-in, nothing sent):", json.dumps({k: v for k, v in res.items() if k != "log"}, default=_jsonable))
    print("log:", a.out)
    return 0 if res["n_violations"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
