"""Opt-in finger posture (plan key hand_q) and plan-hash pins of the hands-clearance plans."""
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
import player_core as pc  # noqa: E402
from player_core import Player, load_traj, validate  # noqa: E402

A9 = SCRIPTED / "traj" / "getup_candA9.npz"
V2 = SCRIPTED / "traj" / "getup_back_v2.npz"


def _tr(path):
    tr = load_traj(str(path))
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}


def _step0(tr):
    pl = Player(tr)
    q0 = np.asarray(tr["q_ref"][0], float)
    pl.start(q0, 0.0)
    return pl.step(0.0, q0, np.zeros(29), np.array([1.0, 0, 0, 0]), np.zeros(3))


def test_plan_without_hand_q_has_none():
    assert _step0(_tr(A9))["hand_q"] is None


def test_hand_q_passes_through_row_synchronously():
    tr = _tr(A9)
    T = tr["T"]
    hq = np.zeros((T, 14))
    hq[0] = np.linspace(-1, 1, 14)
    tr["hand_q"] = hq
    assert validate(tr, need_envelope=False) == []
    out = _step0(tr)
    assert np.allclose(out["hand_q"], hq[0])
    out["hand_q"][:] = 9.0                      # a copy: the plan array is not aliased
    assert np.allclose(tr["hand_q"][0], hq[0])


def test_hand_q_validation():
    tr = _tr(A9)
    tr["hand_q"] = np.zeros((tr["T"], 13))
    assert any("hand_q shape" in p for p in validate(tr))
    tr["hand_q"] = np.full((tr["T"], 14), 3.0)
    assert any("hand_q" in p for p in validate(tr))
    tr["hand_q"] = np.full((tr["T"], 14), np.nan)
    assert any("hand_q" in p for p in validate(tr))


def test_gsim_hand_target_default_is_zero_and_changes_force():
    import gsim
    sim = gsim.Sim({})
    assert np.all(sim.hand_tgt == 0.0) and len(sim.hand_tgt) == 14
    sim.reset_lying(np.random.default_rng(0), joint_noise=0.0)
    sim.hand_tgt = np.full(14, 0.5)
    sim.step(np.asarray(gsim.DEFAULT, float))
    assert np.abs(sim.d.qpos[sim.hand_q]).max() > 0.0


# ---------------------------------------------------------------- the hands-clearance plans (night 2026-12-13, hands-getup agent)
import hashlib  # noqa: E402
import re  # noqa: E402

TRAJ = SCRIPTED / "traj"
RUNNER = Path(__file__).resolve().parents[1]
PINS = {   # earlier plans must stay byte-identical (new behaviour only in new files)
    "getup_back_v1.npz": "44667633709a04ea72e310a910ab54b22ff74413ed1f7a30d5536a836399caf9",
    "getup_back_v2.npz": "50d09a4acce9d503e4aaee4eebbdc8a58014d12030f086c75b362cc5166fc563",
    "getup_back_v2w.npz": "9e09409a3ae20abd3b63af7a55157f599419f2a090a2d26dd4512fa51e71c033",
    "getup_front_v1b.npz": "a7541c52c20278bfb8a7a37bb7a0111882098f6663f771f0828388a053344dd7",
    "getup_front_v2b.npz": "34a62dff25ea42398a87a11a554d17108b8bd2c62299e23fc4067f826b949d80",
    "getup_v9.npz": "8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c",
    "getup_candA9.npz": "3005df42fc9072248c5643c6a8f74015bd57a405599dc04d24a55753085fcad8",
}
NEW = {   # plan -> layout (sha pinned in the layout)
    "getup_back_v3.npz": "layout_scripted_g1_back_v3.yaml",
    "getup_back_v3f.npz": "layout_scripted_g1_back_v3f.yaml",
    "getup_front_v3b.npz": "layout_scripted_g1_front_v3b.yaml",
    "getup_front_v3r.npz": "layout_scripted_g1_front_v3r.yaml",
}


@pytest.mark.parametrize("name", sorted(PINS))
def test_earlier_plans_unchanged(name):
    assert hashlib.sha256((TRAJ / name).read_bytes()).hexdigest() == PINS[name]


@pytest.mark.parametrize("plan", sorted(NEW))
def test_new_plans_validate_and_layouts_pin_sha(plan):
    tr = load_traj(str(TRAJ / plan))
    assert validate(tr, need_envelope=True) == []
    lay = (RUNNER / NEW[plan]).read_text()
    assert re.search(r"traj_sha256: ([0-9a-f]{64})", lay).group(1) == hashlib.sha256((TRAJ / plan).read_bytes()).hexdigest()


def test_back_v3_keeps_the_plan_structure_of_v2():
    a, b = load_traj(str(TRAJ / "getup_back_v2.npz")), load_traj(str(TRAJ / "getup_back_v3.npz"))
    assert a["T"] == b["T"] and "hand_q" not in b
    for k in ("kp", "kd", "bal", "phase", "tilt_lim"):
        assert np.array_equal(a[k], b[k]), k
    for k in ("retry_row", "pace_row0", "pace_row1", "pace_tau_max", "hover_row0"):
        assert float(a[k]) == float(b[k]), k
    d = np.abs(np.asarray(b["q_ref"]) - np.asarray(a["q_ref"]))
    assert d[:, :12].max() < 0.2 + 0.2           # legs: only the ankle compensation of stage Z changes them
    assert d[int(11.0 / 0.02):, 14:].max() < 1.0  # the rise keeps its arms within 1 rad of v2


def test_finger_variants_have_hand_q_in_range():
    for plan, rows in (("getup_back_v3f.npz", 920), ("getup_front_v3r.npz", 1273)):
        tr = load_traj(str(TRAJ / plan))
        hq = np.asarray(tr["hand_q"])
        assert hq.shape == (rows, 14) and np.abs(hq).max() <= 1.8 + 1e-9 and np.abs(hq).max() > 1.0
        assert np.abs(hq[-1]).max() == 0.0       # fingers open again at the end


def test_front_v3b_is_roll_plus_back_v3():
    f, b = load_traj(str(TRAJ / "getup_front_v3b.npz")), load_traj(str(TRAJ / "getup_back_v3.npz"))
    N1 = int(f["retry_restart_row"])
    assert f["T"] == N1 + b["T"]
    assert np.array_equal(np.asarray(f["q_ref"])[N1:], np.asarray(b["q_ref"]))
    assert int(f["retry_row"]) == int(b["retry_row"]) + N1
