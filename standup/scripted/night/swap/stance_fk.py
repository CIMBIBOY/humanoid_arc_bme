"""Pure-numpy (no MuJoCo) stance calibration for the balancer: COM in the pelvis frame and the balancer error for a 29-joint pose on flat feet.
Same quantities as scripted/gsim.py stance_calib (MuJoCo kinematics), computed from the G1 MJCF (bodies, inertial pos/mass, joint axes) with the plain FK.
Finger joints at 0.  check: python3 stance_fk.py  (compares with com_b / e_ref stored in getup_back_i2.npz last row)."""
import math, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
SC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SC)); sys.path.insert(0, str(SC.parent / "policy"))
from balance import Balancer, quat_to_rot, _axis_rot
from standup import robot_params as P

XML = os.path.join(os.environ.get("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl"), "motionbricks/assets/skeletons/g1/g1_29dof_with_hand.xml")
_J = {n: i for i, n in enumerate(P.JOINTS)}
_T = {}


def _vec(s, n, d=0.0):
    return np.array([float(x) for x in s.split()]) if s else np.full(n, d)


def _load():
    if _T:
        return _T
    root = ET.parse(XML).getroot()
    bodies = []

    def walk(el, parent):
        for b in el.findall("body"):
            inr = b.find("inertial")
            jt = b.find("joint")
            q = _vec(b.get("quat"), 4) if b.get("quat") else np.array([1.0, 0, 0, 0])
            bodies.append(dict(name=b.get("name"), parent=parent, pos=_vec(b.get("pos"), 3), R=quat_to_rot(q),
                               cpos=_vec(inr.get("pos"), 3) if inr is not None else None, mass=float(inr.get("mass")) if inr is not None else 0.0,
                               joint=(jt.get("name"), _vec(jt.get("axis"), 3)) if jt is not None and jt.get("type") in (None, "hinge") else None))
            walk(b, len(bodies) - 1)
    walk(root.find("worldbody"), -1)
    _T["b"] = bodies
    return _T


def fk(q29):
    """list of (R, p) of every body in the pelvis frame (pelvis = identity)."""
    out = []
    for i, b in enumerate(_load()["b"]):
        if b["parent"] < 0:
            R, p = np.eye(3), np.zeros(3)                       # pelvis (its world pos is dropped)
        else:
            Rp, pp = out[b["parent"]]
            R, p = Rp @ b["R"], pp + Rp @ b["pos"]
            if b["joint"] is not None and b["joint"][0] in _J:
                R = R @ _axis_rot(b["joint"][1], float(q29[_J[b["joint"][0]]]))
        out.append((R, p))
    return out


def stance_calib(q29):
    """(com_b, e): COM in the pelvis frame; balancer error (m) with the pelvis oriented so that the left ankle-roll link is level (gsim.place_on_feet)."""
    T = _load()["b"]
    F = fk(q29)
    m = np.array([b["mass"] for b in T])
    com = sum(mi * (F[i][1] + F[i][0] @ b["cpos"]) for i, (b, mi) in enumerate(zip(T, m)) if b["cpos"] is not None) / m.sum()
    il = [b["name"] for b in T].index("left_ankle_roll_link")
    Rf = F[il][0]
    Rroot = Rf.T                                               # foot level in the world: pelvis rotation = Rf^T
    from scipy.spatial.transform import Rotation as Ro
    x, y, z, w = Ro.from_matrix(Rroot).as_quat()
    e = Balancer(com_pelvis=com, e_ref=np.zeros(2)).error(np.asarray(q29, float), (w, x, y, z))
    return com, e


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    tr = np.load(SC / "traj" / "getup_back_i2.npz", allow_pickle=True)
    c, e = stance_calib(tr["q_ref"][-1])
    print("fk   com_b", c, "e", e, "\nplan com_b", tr["com_b"][-1], "e_ref", tr["e_ref"][-1])
    for r in (-300, -200, -100):
        c, e = stance_calib(tr["q_ref"][r]); print(r, "fk", c, e, "plan", tr["com_b"][r], tr["e_ref"][r], "bal", tr["bal"][r])
