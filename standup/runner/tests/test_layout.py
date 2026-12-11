import copy

import numpy as np
import pytest
import yaml

import getup_runner as g
from conftest import LAYOUT_FILE


def base():
    with open(LAYOUT_FILE) as f:
        return yaml.safe_load(f)


def test_standup_layout_parses(lay):
    assert lay.n_act == 29 and lay.control_hz == 50 and lay.history == 5
    assert lay.obs_dim() == (3 + 3 + 29 + 29 + 29) * 5
    np.testing.assert_allclose(lay.default, g.SONIC_DEFAULT)
    np.testing.assert_allclose(lay.kp, g.SONIC_KP, atol=0.01)
    np.testing.assert_allclose(lay.kd, g.SONIC_KD, atol=0.001)
    assert lay.action_ema == 0.4 and lay.action_clip == 5.0 and np.all(lay.action_scale == 0.5)
    assert lay.policy_path.name == "standup.onnx" and lay.policy_path.is_absolute()


def test_sonic_constants_match_agent1_params():
    """robot_params.py of the policy agent must agree with the runner's SONIC tables (same deploy source)."""
    import importlib.util
    p = g.Path(__file__).resolve().parents[2] / "policy" / "standup" / "robot_params.py"
    if not p.exists():
        pytest.skip("policy robot_params.py not present")
    spec = importlib.util.spec_from_file_location("rp", p)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    assert tuple(rp.JOINTS) == g.MOTOR_JOINTS
    np.testing.assert_allclose(rp.DEFAULT_ANGLES, g.SONIC_DEFAULT)
    np.testing.assert_allclose(rp.KP, g.SONIC_KP, rtol=1e-9)
    np.testing.assert_allclose(rp.KD, g.SONIC_KD, rtol=1e-9)
    np.testing.assert_allclose(rp.EFFORT, g.EFFORT)
    np.testing.assert_allclose(rp.VELOCITY, g.VELOCITY)
    lay = g.load_layout(g.Path(__file__).resolve().parents[1] / "layout_standup_g1.yaml")
    assert lay.action_ema == rp.ACTION_EMA and lay.action_clip == rp.ACTION_CLIP and lay.history == rp.HISTORY


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.update(typo_key=1), "unknown layout keys"),
    (lambda d: d.pop("kp"), "needs 'kp'"),
    (lambda d: d.update(joint_order=d["joint_order"][:-1], default_pose=d["default_pose"][:-1], kp=d["kp"][:-1], kd=d["kd"][:-1]),
     "not covered"),
    (lambda d: d["joint_order"].__setitem__(1, d["joint_order"][0]), "duplicates"),
    (lambda d: d["joint_order"].__setitem__(0, "left_hip_pitch"), "unknown joints"),
    (lambda d: d.update(kp=d["kp"][:-1]), "28 values for 29"),
    (lambda d: d["obs"]["terms"].append({"name": "base_lin_vel"}), "not supported"),
    (lambda d: d["default_pose"].__setitem__(3, 3.5), "outside the joint range"),
    (lambda d: d.update(ramp_s=0.1), "ramp_s"),
    (lambda d: d.update(control_hz=5), "control_hz"),
    (lambda d: d.update(safety={"stale": 0.1}), "safety: unknown"),
    (lambda d: d.update(handover={"mode": "hold_default"}), "handover: unknown"),
    (lambda d: d.update(start={"orientation": "side"}), "orientation"),
    (lambda d: d["kd"].__setitem__(0, -1.0), "negative gain"),
    (lambda d: d.update(action_ema=0.0), "action_ema"),
])
def test_layout_errors(mutate, msg):
    d = copy.deepcopy(base())
    mutate(d)
    with pytest.raises(g.LayoutError, match=msg):
        g.layout_from_dict(d)


def test_fixed_joints_and_dict_forms():
    d = base()
    arm = [n for n in d["joint_order"] if "wrist" in n]
    keep = [n for n in d["joint_order"] if n not in arm]
    full = dict(zip(d["joint_order"], d["default_pose"]))
    kp = dict(zip(d["joint_order"], d["kp"]))
    kd = dict(zip(d["joint_order"], d["kd"]))
    d["joint_order"] = keep
    d["default_pose"] = {n: full[n] for n in keep}
    d["kp"] = {n: kp[n] for n in keep}
    d["kd"] = {n: kd[n] for n in keep}
    d["fixed_joints"] = {n: {"q": 0.0, "kp": 10.0, "kd": 1.0} for n in arm}
    lay = g.layout_from_dict(d)
    assert lay.n_act == 23
    i = g.JIDX["left_wrist_pitch_joint"]
    assert lay.kp[i] == 10.0 and lay.default[i] == 0.0 and i not in lay.policy_joints
    assert lay.obs_dim() == (3 + 3 + 23 * 3) * 5
    d["fixed_joints"][keep[0]] = {"q": 0, "kp": 1, "kd": 1}
    with pytest.raises(g.LayoutError, match="both in joint_order and fixed_joints"):
        g.layout_from_dict(d)


def test_limit_overrides_and_handover_pose():
    d = base()
    d["limits"] = {"waist_roll_joint": {"range": [-0.26, 0.26], "effort": 40}}
    d["handover"] = {"post_log_s": 5}
    lay = g.layout_from_dict(d)
    i = g.JIDX["waist_roll_joint"]
    assert tuple(lay.joint_range[i]) == (-0.26, 0.26) and lay.effort[i] == 40
    assert lay.handover.post_log_s == 5.0
