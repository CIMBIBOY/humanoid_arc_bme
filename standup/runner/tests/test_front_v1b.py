"""Face-down plan v1b = hands-free roll + getup_back_v1 (opt-in Player features of the back plan): row shift, restart row on a plan retry,
pinned layout sha, plans without the new keys unchanged."""
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
RUNNER = Path(__file__).resolve().parents[1]
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
sys.path.insert(0, str(SCRIPTED))
if not Path(os.environ["GR00T_WBC_DIR"]).exists():
    pytest.skip("GR00T model not available", allow_module_level=True)
import player_core as pc  # noqa: E402
from player_core import Player, load_traj, validate  # noqa: E402

V1B = SCRIPTED / "traj" / "getup_front_v1b.npz"
BACK = SCRIPTED / "traj" / "getup_back_v1.npz"
LAYOUT = RUNNER / "layout_scripted_g1_front_v1b.yaml"
ROWKEYS = ("hover_row0", "hover_row1", "pace_row0", "pace_row1", "pace_back_row", "retry_row")


def test_v1b_validates_and_layout_pins_sha():
    tr = load_traj(str(V1B))
    assert validate(tr, need_envelope=True) == []
    sha = hashlib.sha256(V1B.read_bytes()).hexdigest()
    txt = LAYOUT.read_text()
    assert re.search(r"traj_sha256:\s*" + sha, txt)
    assert re.search(r"start_pose:\s*prone", txt)


def test_v1b_back_part_is_the_back_plan_shifted_by_the_roll_length():
    tr, B = load_traj(str(V1B)), load_traj(str(BACK))
    n1 = int(tr["retry_restart_row"])
    assert tr["T"] == n1 + B["T"]
    for k in ("q_ref", "kp", "kd", "bal", "com_b", "e_ref", "tilt_lim"):
        assert np.array_equal(tr[k][n1:], B[k]), k
    for k in ROWKEYS:
        assert int(tr[k]) == int(B[k]) + n1, k
    for k in ("pace_k", "pace_dead", "pace_rho_min", "pace_max_delay", "pace_stall_s", "pace_hold_s", "pace_retry_max", "pace_tau_max",
              "hover_eps_land", "hover_blend", "hover_hip_min", "roll_fade_k0", "roll_fade_k1", "k_roll", "k_roll_d", "retry_max"):
        assert float(tr[k]) == float(B[k]), k          # durations / gains / thresholds are not shifted
    # the roll part: hands-free roll rows, no balancer, envelope off; first back row = supine lying pose (the join)
    assert not np.any(tr["bal"][:n1]) and np.all(tr["tilt_lim"][:n1] == 180.0)
    assert np.allclose(tr["q_ref"][n1 - 1], B["q_ref"][0], atol=1e-6)


def test_plan_retry_restarts_the_back_part_not_the_roll():
    tr = load_traj(str(V1B))
    n1 = int(tr["retry_restart_row"])
    pl = Player(tr)
    q = tr["q_ref"][n1].copy()
    pl.start(q, 0.0)
    up = np.array([np.cos(-0.5), 0.0, np.sin(-0.5), 0.0])      # pelvis x axis pointing up: the retry condition
    assert pc.quat_to_rot(up)[2, 0] > 0.3
    t = (int(tr["retry_row"]) + 1) * 0.02
    out = pl.step(t, q, np.zeros(29), up, np.zeros(3))
    assert out["retries"] == 1 and out["row"] == n1
    out2 = pl.step(t + 0.02, q, np.zeros(29), up, np.zeros(3))
    assert n1 <= out2["row"] <= n1 + 2


def test_plans_without_restart_row_restart_at_row_zero():
    B = load_traj(str(BACK))
    assert "retry_restart_row" not in B
    pl = Player(B)
    assert pl.restart_row == 0 and pl.t_base == 0.0
    q = B["q_ref"][0].copy()
    pl.start(q, 0.0)
    up = np.array([np.cos(-0.5), 0.0, np.sin(-0.5), 0.0])
    out = pl.step((int(B["retry_row"]) + 1) * 0.02, q, np.zeros(29), up, np.zeros(3))
    assert out["retries"] == 1 and out["row"] == 0
