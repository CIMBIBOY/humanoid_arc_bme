"""Where to stand and how to put the hand on a bar handle: a scored search over reachable candidates (whole upper body: waist + arm).

A candidate is a stance of the pelvis (distance from the handle, sideways offset, heading), an approach direction of the palm (an angle from the
door's normal), and which way the wrist's z axis points along the bar. For the Dex3 right hand the palm faces the wrist's +y and the fingers
curl toward +y; the bar goes into the pocket between palm and fingers, along the wrist z axis (the fingers are 5.7 cm apart along z). The
wrist's x axis (the fingers' direction) is `approach x bar axis`.

`search` solves the waist (yaw, roll, pitch) and the seven arm joints for every candidate (G1ArmKinematics, use_waist=True), for the grasp
pose and for a pre-grasp pose backed off along the approach, and ranks the reachable ones by the smallest distance to a joint limit. It
needs only numpy (kinematics.py): no simulator.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..pipeline.interfaces import Pose
from .kinematics import G1ArmKinematics, _matrix_to_quat

# Dex3 right hand, wrist frame (URDF + the measured closed fist): the bar's centre when it sits in the pocket between palm and curled fingers
POCKET_IN_WRIST = np.array([0.100, 0.020, -0.003])
TOOL_IN_WRIST = np.array([0.10, 0.0, 0.0])           # kinematics.DEFAULT_TOOL_OFFSET
SONIC_ARM_DEFAULT = (0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0)   # right arm, SONIC's default stance
PELVIS_Z = 0.788


@dataclass
class GraspCandidate:
    stance_xy: tuple             # pelvis position, world (m)
    heading: float               # pelvis yaw, world (rad)
    approach_deg: float          # palm approach direction, degrees from the door normal (toward the robot's... see search)
    axis_sign: int               # wrist z = axis_sign * bar axis
    q_grasp: np.ndarray          # waist yaw, roll, pitch + 7 arm joints
    q_pre: np.ndarray            # same, backed off along the approach
    approach_dir: np.ndarray     # world, unit
    margin: float                # smallest fraction of a joint's range left to its nearest limit (0..0.5)
    pos_err_m: float
    ori_err_rad: float
    wrist_R_world: np.ndarray    # 3x3, wrist frame axes in the world


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


BAR_RADIUS = 0.006                                   # the 12 mm bar POCKET_IN_WRIST was measured with


def pocket_for_radius(radius_m: float, side: str = "right", dx_per_r: float = 0.0, ky: float = 1.0) -> np.ndarray:
    """Pocket for a cylinder of `radius_m` (wrist frame; palm normal = +y right hand, -y left). With the defaults (the old rule): the axis sits
    further from the palm by the extra radius (r - 6 mm), unchanged along the fingers. `dx_per_r` moves it toward the finger roots by
    dx_per_r * (r - 6 mm) and `ky` scales the palm-normal offset (ky < 1: the hand is driven deeper, the palm presses the object).
    r = 6 mm returns POCKET_IN_WRIST (the bar the door skill was measured with) for any dx_per_r / ky.
    Isaac R23 (stand-in, 6 runs, cup r 35 mm, hand aligned with the skill's pose to 0.5-1.0 cm, closed on nothing 12/12): the TRUE cup centre
    sat at about (0.089, 0.063) m in the wrist frame (derived from the logged palm/wrist link positions) where the old rule put it at
    (0.100, 0.049): 1.1 cm too close to the wrist and 1.4 cm too far from the palm. PickConfig fits dx_per_r / ky to that ONE measurement."""
    sgn = 1.0 if side == "right" else -1.0
    p = POCKET_IN_WRIST * np.array([1.0, sgn, 1.0])
    extra = max(0.0, float(radius_m) - BAR_RADIUS)
    return p + np.array([float(dx_per_r) * extra, sgn * float(ky) * extra, 0.0])


def wrist_rotation(approach: np.ndarray, bar_axis: np.ndarray, axis_sign: int) -> np.ndarray | None:
    """Wrist frame in the world: y = approach (palm normal), z = +-bar axis, x = y x z. None when the approach is along the bar (no frame)."""
    if axis_sign == 0:
        return None
    bz = np.asarray(bar_axis, float) * float(np.sign(axis_sign))
    bz = bz - (bz @ approach) * approach
    n = float(np.linalg.norm(bz))
    if n < 1e-3:
        return None
    bz /= n
    return np.stack([np.cross(approach, bz), approach, bz], 1)


def _solve(kin: G1ArmKinematics, pelvis: np.ndarray, heading: float, R_w: np.ndarray, bar_centre: np.ndarray, back_off: float, approach: np.ndarray, q_seed: np.ndarray, fk_bias=np.zeros(3),
           pocket=POCKET_IN_WRIST, max_iters: int = 200):
    """IK for the wrist pose that puts the bar in the pocket (backed off by `back_off` along the approach). Returns (IKResult, wrist position in the world).
    `pocket`: where the grasped axis sits in the wrist frame (default: a 12 mm bar; `pocket_for_radius` for a thicker object)."""
    wrist_w = bar_centre - approach * back_off - R_w @ np.asarray(pocket, float)
    tool_w = wrist_w + R_w @ TOOL_IN_WRIST
    Rp = _rz(heading)
    r = kin.ik(Pose(tuple(Rp.T @ (tool_w - pelvis) - np.asarray(fk_bias)), tuple(_matrix_to_quat(Rp.T @ R_w))), q_seed, ori_weight=1.0, max_iters=max_iters)   # the target in the kinematic model's frame
    return r, wrist_w


def iter_candidates(bar_centre, bar_axis, door_normal, *, distances=(0.30, 0.40, 0.50), laterals=(-0.30, -0.15, 0.0, 0.15, 0.30),
                    heading_offsets_deg=(-40, -20, 0, 20, 40), approach_deg=(0, 15, -15, 30, -30), axis_signs=(1, -1), pre_distance: float = 0.08,
                    pos_tol: float = 0.005, ori_tol: float = 0.05, kin: G1ArmKinematics | None = None, arm_seed=SONIC_ARM_DEFAULT,
                    fk_bias=(0.0, 0.0, 0.0), pelvis_z: float = PELVIS_Z):
    """Generator over the candidate grid in a fixed order. Yields one item per grid point: a GraspCandidate when it is reachable, else None,
    so a caller can spread the search over several control ticks (each item costs one or two IK solves)."""
    kin = kin or G1ArmKinematics("right", use_waist=True)
    bar_centre, bar_axis = np.asarray(bar_centre, float), np.asarray(bar_axis, float)
    face = -np.asarray(door_normal, float)
    face = face / np.linalg.norm(face)
    right = np.cross(face, np.array([0.0, 0.0, 1.0]))
    face_yaw = math.atan2(face[1], face[0])
    q_seed = np.array([0.0, 0.0, 0.0, *arm_seed])
    lo, hi = kin.lower, kin.upper
    for d, lat, hd, ad, sg in itertools.product(distances, laterals, heading_offsets_deg, approach_deg, axis_signs):
        pelvis = bar_centre - face * d + right * lat
        pelvis[2] = pelvis_z
        heading = face_yaw + math.radians(hd)
        approach = _rz(math.radians(ad)) @ face                              # 0 = straight at the door
        R_w = wrist_rotation(approach, bar_axis, sg)
        if R_w is None:
            yield None
            continue
        r, _ = _solve(kin, pelvis, heading, R_w, bar_centre, 0.0, approach, q_seed, fk_bias)
        if r.pos_err_m > pos_tol or r.ori_err_rad > ori_tol:
            yield None
            continue
        rp, _ = _solve(kin, pelvis, heading, R_w, bar_centre, pre_distance, approach, r.q, fk_bias)
        if rp.pos_err_m > 2 * pos_tol or rp.ori_err_rad > 2 * ori_tol:
            yield None
            continue
        span = hi - lo
        margin = float(np.min(np.minimum(r.q - lo, hi - r.q) / span))
        yield GraspCandidate((float(pelvis[0]), float(pelvis[1])), heading, float(ad), int(sg), r.q.copy(), rp.q.copy(), approach, margin,
                             float(r.pos_err_m), float(r.ori_err_rad), R_w)


def grid_size(distances=(0.30, 0.40, 0.50), laterals=(-0.30, -0.15, 0.0, 0.15, 0.30), heading_offsets_deg=(-40, -20, 0, 20, 40),
              approach_deg=(0, 15, -15, 30, -30), axis_signs=(1, -1), **_ignored) -> int:
    return len(distances) * len(laterals) * len(heading_offsets_deg) * len(approach_deg) * len(axis_signs)


def search(bar_centre, bar_axis, door_normal, **kw) -> list[GraspCandidate]:
    """All reachable candidates, best first. `door_normal` points from the door toward the robot (world, horizontal); the robot faces `-door_normal`.
    `lateral` is the pelvis offset along the robot's right-hand side (+) from the handle. Keywords as in `iter_candidates`."""
    out = [c for c in iter_candidates(bar_centre, bar_axis, door_normal, **kw) if c is not None]
    out.sort(key=lambda c: -c.margin)
    return out
