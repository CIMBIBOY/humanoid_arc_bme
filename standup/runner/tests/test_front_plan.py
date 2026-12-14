"""Face-down fallback plan builder (scripted/hf_front_plan.plan_roll): roll keys + the unchanged back plan candA9."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
sys.path.insert(0, str(SCRIPTED))
if not Path(os.environ["GR00T_WBC_DIR"]).exists():
    pytest.skip("GR00T model not available", allow_module_level=True)
import hf_front_plan as FP  # noqa: E402
from player_core import load_traj, validate  # noqa: E402

CAND = SCRIPTED / "traj" / "getup_candA9.npz"


def roll_keys():
    B = load_traj(str(CAND))
    q = B["q_ref"][0].copy()
    g = np.ones(29) * 2.0
    q2 = q.copy()
    q2[22] = 1.0
    return [(1.0, q2, g, "roll", False), (2.0, q, g, "roll", False)]


def test_plan_roll_appends_the_back_plan_unchanged_and_validates():
    B = load_traj(str(CAND))
    tr = FP.plan_roll(roll_keys())
    n1 = tr["N1"]
    assert tr["T"] == n1 + B["T"]
    assert validate(tr, need_envelope=True) == []
    for k in ("q_ref", "kp", "kd", "bal", "com_b", "e_ref", "tilt_lim"):
        assert np.array_equal(np.asarray(tr[k])[n1:], np.asarray(B[k])), k
    assert np.all(np.asarray(tr["bal"])[:n1] == 0) and np.all(np.asarray(tr["tilt_lim"])[:n1] == 180.0)
    names = [str(n) for n in tr["phase_names"]]
    assert "roll" in names
    assert [names[int(p)] for p in tr["phase"][n1:]] == [str(B["phase_names"][int(p)]) for p in B["phase"]]
    # the roll rows start at the nominal prone pose
    from gsim import PRONE_ANGLES
    assert np.allclose(tr["q_ref"][0], np.array(PRONE_ANGLES), atol=0.2)


def test_back_plan_candA9_is_not_modified_by_building():
    h0 = CAND.read_bytes()
    FP.plan_roll(roll_keys())
    assert CAND.read_bytes() == h0


def test_front_layout_pins_the_plan_and_selects_the_prone_precheck():
    import hashlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import getup_runner as g
    lay = g.load_layout(Path(__file__).resolve().parents[1] / "layout_scripted_g1_front_v1.yaml")
    sc = lay.scripted
    f = SCRIPTED / "traj" / "getup_front_v1.npz"
    assert sc["traj_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert sc["start_pose"] == "prone"
    tr = load_traj(str(f))
    assert validate(tr, need_envelope=True) == []
    assert sc["floor_tilt_max_deg"] >= 160.0 and sc["floor_tilt_max_retry_deg"] >= 160.0       # the roll turns the pelvis upside down
    # the supine layouts keep their own start pose / hash
    for name in ("layout_scripted_g1_t90.yaml", "layout_scripted_g1_candA9.yaml"):
        other = g.load_layout(Path(__file__).resolve().parents[1] / name).scripted
        assert other.get("start_pose", "supine") == "supine" and other["traj_sha256"] != sc["traj_sha256"]
