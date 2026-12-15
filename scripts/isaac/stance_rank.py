"""Stance features and ranking for the planned door grasp (standalone: numpy + onboard kinematics/grasp_search, no simulator).

    from scripts.isaac.stance_rank import stance_features, rank_candidates
    feats = stance_features(cand, bar_c, normal, hinge_xy, mode)      # one GraspCandidate from grasp_search.search
    ranked = rank_candidates(cands, bar_c, normal, hinge_xy, mode)    # [(score, feats, cand), ...] best first

Features (all from the candidate, the handle estimate and the hinge position; nothing from the simulator):
  margin         grasp_search's smallest joint-range fraction to a limit at the grasp (0..0.5)
  lag_tol_deg    with the base standing still at the stance, how far the door can open (deg) before the arm can no longer hold the
                 handle (waist+arm IK, 5 deg steps): how much base lag the stance forgives
  lead_tol_deg   the same with the base AHEAD of the door (the base law leads the door by 0.15..0.5 rad): how much lead it forgives
  hinge_dist_m   pelvis distance to the hinge axis (the base follows a circle of this radius about the hinge)
  leaf_gap_m     pull only: perpendicular distance of the pelvis from the closed leaf's plane on the swing side (the leaf sweeps toward it)
  jamb_clear_m   smallest distance from the pelvis to the latch-side jamb post while the base follows the door rigidly 0..90 deg
                 (for push the base path passes the doorway: the reviewer's clearance risk)
  approach_deg   palm approach angle from the door normal
  arm_dev_pre    distance (rad, 2-norm over the 7 right-arm joints) of the PRE-grasp arm pose from SONIC's default arm pose
  arm_dev_grasp  the same at the grasp
  sh_roll        right shoulder roll at the grasp (rad; > 0 = the arm crosses toward the body)
Evidence (notes_sim.md, 2026-11-25): the three candidates that failed before the pull (pull5_r1 x2, push_g1; push_g2 opened the door by a
shove with the hand 28-41 cm off the bar) all had arm_dev_pre 3.3-3.4 rad and sh_roll +0.73: SONIC did not track the arm there (measured
hand 20-41 cm from its setpoint while the IK was exact). Every candidate that tracked (<= 2.3 cm) had arm_dev_pre <= 2.3 and sh_roll < 0.
Score (higher is better), see `score()` (RULE_VERSION 2): hard rejects, then joint margin. Hand-set, NOT fitted; validated only on this one door
(see the sweep in notes_sim.md).
"""

from __future__ import annotations

import math

import numpy as np

LEAF_RADIUS_M = 0.994          # this door: hinge to latch edge (phys.usda leaf_box)
BODY_RADIUS_M = 0.25


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _hold_window(cand, bar_c, hinge_xy, kin, fk_bias, sign, step_deg=5.0, max_deg=60.0):
    """Largest relative door angle (deg) in direction `sign` (+1 door ahead of base = lag, -1 base ahead = lead) the arm still reaches."""
    from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
    from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
    from humanoid_arc_bme.onboard.manipulation.kinematics import _matrix_to_quat
    hinge = np.array([hinge_xy[0], hinge_xy[1], 0.0])
    pelvis = np.array([cand.stance_xy[0], cand.stance_xy[1], GS.PELVIS_Z])
    Rp = _rz(cand.heading)
    q = cand.q_grasp.copy()
    ok_deg = 0.0
    d = step_deg
    while d <= max_deg + 1e-9:
        Rz = _rz(math.radians(sign * d))
        bar_t = hinge + Rz @ (np.asarray(bar_c, float) - hinge)
        R_w = Rz @ cand.wrist_R_world
        wrist_w = bar_t - R_w @ GS.POCKET_IN_WRIST
        tool_w = wrist_w + R_w @ GS.TOOL_IN_WRIST
        r = kin.ik(Pose(tuple(Rp.T @ (tool_w - pelvis) - np.asarray(fk_bias)), tuple(_matrix_to_quat(Rp.T @ R_w))), q, ori_weight=1.0, max_iters=150)
        if r.pos_err_m > 0.01 or r.ori_err_rad > 0.10:
            break
        q, ok_deg = r.q, d
        d += step_deg
    return ok_deg


def _seg_point_dist(p, a, b):
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def stance_features(cand, bar_c, normal, hinge_xy, mode, *, kin=None, fk_bias=(0.004, 0.0, -0.044), latch_jamb_xy=None) -> dict:
    """`mode` 'pull' or 'push' (the door opening direction relative to the robot); `normal` points from the door toward the robot."""
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
    kin = kin or G1ArmKinematics("right", use_waist=True)
    hinge = np.asarray(hinge_xy, float)
    p = np.asarray(cand.stance_xy, float)
    n2 = np.asarray(normal, float)[:2]
    n2 = n2 / np.linalg.norm(n2)
    rel = p - hinge
    # the door opens by +theta about z (open_sign +1 for this door); the base follows rigidly about the hinge
    lag = _hold_window(cand, bar_c, hinge_xy, kin, fk_bias, +1)
    lead = _hold_window(cand, bar_c, hinge_xy, kin, fk_bias, -1)
    h_rel = np.asarray(bar_c, float)[:2] - hinge
    leaf_dir = h_rel / np.linalg.norm(h_rel)                                # hinge -> latch, closed
    if latch_jamb_xy is None:
        latch_jamb_xy = hinge + leaf_dir * (LEAF_RADIUS_M + 0.02)
    jamb = np.asarray(latch_jamb_xy, float)
    jc = min(float(np.linalg.norm(_rz(math.radians(a))[:2, :2] @ rel + hinge - jamb)) for a in range(0, 91, 5))
    leaf_gap = float(rel @ n2) if mode == "pull" else float("nan")           # the robot's side of the closed leaf
    D = np.array((0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0))                      # grasp_search.SONIC_ARM_DEFAULT
    dev_pre = float(np.linalg.norm(np.asarray(cand.q_pre)[3:] - D))
    dev_g = float(np.linalg.norm(np.asarray(cand.q_grasp)[3:] - D))
    return {"arm_dev_pre": round(dev_pre, 3), "arm_dev_grasp": round(dev_g, 3), "sh_roll": round(float(cand.q_grasp[4]), 3),
            "margin": round(float(cand.margin), 4), "lag_tol_deg": lag, "lead_tol_deg": lead, "hinge_dist_m": round(float(np.linalg.norm(rel)), 3),
            "leaf_gap_m": round(leaf_gap, 3), "jamb_clear_m": round(jc, 3), "approach_deg": float(cand.approach_deg), "axis_sign": int(cand.axis_sign),
            "heading_deg": round(math.degrees(cand.heading), 1), "stance_xy": [round(float(v), 3) for v in cand.stance_xy]}


MAX_ARM_DEV = 2.8           # rad: reject arm poses this far from SONIC's default (failures at 3.3-3.4, tracked poses <= 2.3)
MAX_SH_ROLL = 0.3           # rad: reject a right arm that crosses the body


RULE_VERSION = 2


def score(f: dict, mode: str) -> float:
    """Higher is better; -inf = rejected. RULE v2 (2026-11-26).
    Rejects: the arm pose SONIC is not seen to track (arm_dev_pre > MAX_ARM_DEV or sh_roll > MAX_SH_ROLL); pull only: the pelvis inside the
    leaf's sweep (hinge_dist < LEAF_RADIUS_M - 0.05: the opening leaf runs into the body). Then grasp_search's joint margin decides.
    v1 also added the base-lag tolerance (lag_tol_deg); dropped: under the current base-following law the stance with the LARGEST lag tolerance
    ((0.65, 1.99) heading 110, lag_tol 35 deg) stalled at 15 deg twice (sw_pull_s2, s4: the arm absorbs the door's motion, the base never has
    to step back, nothing pulls), while the margin-first stance ((0.80, 1.89) heading 130) reached 77.6 / 81.8 deg (s1, s3). lag_tol_deg,
    lead_tol_deg and jamb_clear_m stay logged as features."""
    if f["arm_dev_pre"] > MAX_ARM_DEV or f["sh_roll"] > MAX_SH_ROLL:
        return -math.inf
    if mode == "pull" and f["hinge_dist_m"] < LEAF_RADIUS_M - 0.05:
        return -math.inf
    return 100.0 * f["margin"]


def rank_candidates(cands, bar_c, normal, hinge_xy, mode, *, kin=None, fk_bias=(0.004, 0.0, -0.044), top=None):
    """[(score, features, candidate)], best first. `top`: only score the `top` candidates of grasp_search's margin order (speed)."""
    pool = list(cands)[: top or len(cands)]
    out = []
    for c in pool:
        f = stance_features(c, bar_c, normal, hinge_xy, mode, kin=kin, fk_bias=fk_bias)
        out.append((score(f, mode), f, c))
    out.sort(key=lambda t: -t[0])
    return out
