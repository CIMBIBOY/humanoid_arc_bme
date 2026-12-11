"""Reposition phase (reposition.py + ScriptedRunner): invariants R1-R5 of the module doc. MuJoCo evidence: handover/reposition_eval.py."""
from pathlib import Path
import math

import numpy as np
import pytest

import getup_runner as g
import yaml
import getup_scripted as gs
import reposition as RP
from conftest import SUPINE, PRONE, UPRIGHT, quat_pitch
from test_scripted import make_traj

LAY = RP.RepositionCfg()


@pytest.fixture
def slay():
    return g.load_layout(g.Path(__file__).resolve().parent.parent / "layout_scripted_g1.yaml")


def quat_about(axis, deg):
    a = math.radians(deg) / 2
    v = np.array(axis, float) / np.linalg.norm(axis)
    return np.r_[math.cos(a), math.sin(a) * v]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ------------------------------------------------------------------------------------------------ R1 orientation
def test_supine_cone_and_what_is_refused():
    assert RP.orientation_refusal(SUPINE) is None
    for off in (0.0, 10.0, 24.0):         # tipped about the pelvis z (head-feet, a roll to a side) or y (left-right, head up/down) axis
        assert RP.orientation_refusal(qmul(SUPINE, quat_about([0, 0, 1], off))) is None
        assert RP.orientation_refusal(qmul(SUPINE, quat_about([0, 1, 0], off))) is None
        assert RP.orientation_refusal(qmul(SUPINE, quat_about([1, 0, 0], off))) is None      # about the vertical: a turn on the spot
    assert "FRONT" in RP.orientation_refusal(PRONE)
    side = qmul(SUPINE, quat_about([0, 0, 1], 90.0))
    msg = RP.orientation_refusal(side)
    assert msg and "SIDE" in msg and ("LEFT" in msg or "RIGHT" in msg)
    sides = {("LEFT" in RP.orientation_refusal(qmul(SUPINE, quat_about([0, 0, 1], d)))) for d in (90.0, -90.0)}
    assert sides == {True, False}
    assert "upright" in RP.orientation_refusal(UPRIGHT)
    assert RP.orientation_refusal(qmul(SUPINE, quat_about([0, 0, 1], 27.0))) is not None      # just outside the 25 deg cone
    assert RP.orientation_refusal([0, 0, 0, 0]) == "the IMU orientation is unusable"


@pytest.mark.parametrize("quat, why", [(PRONE, "FRONT"), (qmul(SUPINE, quat_about([0, 0, 1], 90.0)), "SIDE")])
def test_precheck_says_front_or_side_in_words(lay, quat, why):
    from conftest import lying, segment
    s = g.ReplayLink({**segment(0, 1.0, np.zeros(29), quat), "tick": np.arange(500)}, can_command=True).latest()
    r = g.Runner(lay, None, g.ReplayLink({**segment(0, 1.0, np.zeros(29), quat), "tick": np.arange(500)}), live=False)
    r.link.clock = 0.5
    bad = r.precheck(r.link.latest())
    assert any("not face up" in b and why in b for b in bad), bad


# ------------------------------------------------------------------------------------------------ R2/R3 the profile
def test_target_is_continuous_rate_limited_and_bounded_in_time():
    rng = np.random.default_rng(1)
    for _ in range(50):
        goal = rng.uniform(-1, 1, 29)
        start = goal + rng.uniform(-1.2, 1.2, 29) * rng.uniform(0.0, 1.0)
        rp = RP.Repositioner(start, goal, np.full(29, 50.0), np.full(29, 3.0), SUPINE, LAY, t0=0.0)
        if rp.too_far:
            continue
        tg = np.array([rp.target(0.02 * k) for k in range(int(rp.T / 0.02) + 5)])
        assert np.allclose(tg[0], start) and np.allclose(tg[-1], goal)
        assert np.abs(np.diff(tg, axis=0)).max() <= LAY.max_rate * 0.02 * 1.001            # R2: never faster than max_rate
        assert LAY.min_time_s <= rp.T <= LAY.max_profile_s                                  # R3


def test_too_far_is_refused_not_rushed():
    rp = RP.Repositioner(np.zeros(29), np.full(29, 5.0), np.ones(29), np.ones(29), SUPINE, LAY)
    assert rp.too_far


def drive(rp, track=lambda q, tgt: tgt, quat_of=lambda t: SUPINE, gyro_of=lambda t: np.zeros(3), t_max=40.0, lag=0.0):
    """Closed loop with a kinematic robot: q follows the target (optionally lagging / blocked by `track`)."""
    q = rp.q_from.copy()
    out = []
    for k in range(int(t_max / 0.02)):
        t = 0.02 * k
        r = rp.step(t, q, np.zeros(29), quat_of(t), gyro_of(t))
        out.append((t, r["state"], r))
        if r["state"] in ("abort", "arrived"):
            break
        q = track(q, r["q"])
    return out


def test_reaches_row0_then_ramps_the_gains_then_arrives():
    goal = np.linspace(-0.5, 0.5, 29)
    rp = RP.Repositioner(goal + 0.9, goal, np.full(29, 60.0), np.full(29, 4.0), SUPINE, LAY)
    out = drive(rp)
    states = [s for _t, s, _r in out]
    assert states[-1] == "arrived" and "gains" in states
    assert out[-1][0] <= rp.T + LAY.gain_ramp_s + 0.1 + 0.02                              # R3: nothing waits beyond the bound
    moving = [r for _t, s, r in out if s == "moving"]
    assert np.allclose(moving[0]["kp"], 0.5 * 60.0) and np.allclose(moving[0]["kd"], math.sqrt(0.5) * 4.0)   # low gains while moving
    assert np.allclose(out[-1][2]["kp"], 60.0) and np.allclose(out[-1][2]["q"], goal)


def test_blocked_joint_aborts_with_the_worst_joints_named():
    goal = np.zeros(29)
    rp = RP.Repositioner(goal + 0.8, goal, np.full(29, 60.0), np.full(29, 4.0), SUPINE, LAY)

    def track(q, tgt):
        q2 = tgt.copy()
        q2[22] = 0.8                                  # a right shoulder that is pinned
        return q2
    out = drive(rp, track=track)
    assert out[-1][1] == "abort" and "joint 22" in out[-1][2]["why"]
    assert out[-1][0] <= rp.T + LAY.settle_max_s + 0.05                                     # R3/R4 bounded


def test_residual_between_tol_and_tol_hard_is_accepted_after_the_settle_time():
    goal = np.zeros(29)
    rp = RP.Repositioner(goal + 0.6, goal, np.full(29, 60.0), np.full(29, 4.0), SUPINE, LAY)

    def track(q, tgt):
        q2 = tgt.copy()
        q2[15] = 0.30                                 # sags 0.30 rad: above tol_rad 0.25, below tol_hard 0.35 (arms press on the floor)
        return q2
    out = drive(rp, track=track)
    assert out[-1][1] == "arrived" and out[-1][0] >= rp.T + LAY.settle_max_s - 0.05


# ------------------------------------------------------------------------------------------------ R5 the body must not roll
def test_gradual_roll_aborts_at_the_limit_and_not_before():
    goal = np.zeros(29)
    for ramp_deg_s, aborts in ((2.0, False), (20.0, True)):
        rp = RP.Repositioner(goal + 0.5, goal, np.full(29, 60.0), np.full(29, 4.0), SUPINE, LAY)
        out = drive(rp, quat_of=lambda t: qmul(SUPINE, quat_about([0, 0, 1], ramp_deg_s * t)), t_max=3.0)
        assert (out[-1][1] == "abort") is aborts, (ramp_deg_s, out[-1][2]["why"] if aborts else "")
        if aborts:
            assert "rolled" in out[-1][2]["why"] or "cone" in out[-1][2]["why"]


@pytest.mark.parametrize("ticks, aborts", [(2, False), (3, True)])
def test_gyro_needs_three_ticks(ticks, aborts):
    goal = np.zeros(29)
    rp = RP.Repositioner(goal + 0.5, goal, np.full(29, 60.0), np.full(29, 4.0), SUPINE, LAY)
    out = drive(rp, gyro_of=lambda t: np.array([0, 0, 2.0]) if 0.5 <= t < 0.5 + 0.02 * ticks else np.zeros(3), t_max=2.0)
    assert (out[-1][1] == "abort") is aborts


# ------------------------------------------------------------------------------------------------ in the runner
class FollowLink:
    """Kinematic stand-in for the robot: q follows the commanded target (first-order), supine IMU, no foreign writer."""
    can_command = True

    def __init__(self, q0, quat=SUPINE, t_max=40.0, quat_of=None):
        self.q, self.clock, self.tick, self.cmd, self.published = np.asarray(q0, float).copy(), 0.0, 0, None, []
        self.quat, self.t_max, self.quat_of = quat, t_max, quat_of

    def now(self):
        return self.clock

    def sleep_until(self, t):
        while self.clock + 1e-9 < t:
            if self.cmd is not None and np.all(self.cmd.kp > 0):
                self.q += 0.25 * (self.cmd.q - self.q)
            self.clock += 0.02
            self.tick += 20

    def end(self):
        return self.clock > self.t_max

    def latest(self):
        quat = self.quat_of(self.clock) if self.quat_of else self.quat
        return g.Sample(t=self.clock, q=self.q.copy(), dq=np.zeros(29), tau=np.zeros(29), quat=np.asarray(quat, float), gyro=np.zeros(3),
                        acc=np.array([0, 0, 9.81]), tick=self.tick, temp=np.full(29, 35.0), err=np.zeros(29, int))

    def foreign_lowcmd(self):
        return 0

    def poll_keys(self):
        return []

    def publish(self, cmd):
        self.cmd = cmd
        self.published.append((self.clock, cmd))

    def close(self):
        pass


def safe(q):
    return np.clip(q, g.JOINT_RANGE[:, 0] + 0.15, g.JOINT_RANGE[:, 1] - 0.15)


def make_runner(lay, q0, mode=None, **kw):
    q0 = safe(q0)
    goal = safe(np.linspace(-0.3, 0.3, 29))                     # inside the joint ranges (a goal outside them cannot be reached)
    traj = make_traj(T=300, floor_rows=300, q_floor=goal)       # a plan that stays on the floor at row 0 (no stance envelope)
    traj["q_ref"][:, :] = goal
    gs.ScriptedRunner.traj = traj
    link = FollowLink(q0, **kw)
    r = gs.ScriptedRunner(lay, None, link, live=True, handover=False, verbose=False, max_seconds=40.0, reposition=mode or "on")
    return r, link, traj


def phases(r):
    return [m.split()[1] for _t, m in r.events if m.startswith("-> ")]


def test_runner_ramp_reposition_policy_with_continuous_low_gain_commands(slay):
    rng = np.random.default_rng(3)
    traj_q0 = safe(np.linspace(-0.3, 0.3, 29) + rng.uniform(-0.8, 0.8, 29))
    r, link, traj = make_runner(slay, traj_q0)
    r.run()
    ph = phases(r)
    assert ph[:3] == ["RAMP", "REPOSITION", "POLICY"], r.events
    kp = np.array([c.kp for _t, c in link.published])
    q = np.array([c.q for _t, c in link.published])
    t = np.array([t for t, _c in link.published])
    t_rep = next(t_ for t_, m in r.events if "-> REPOSITION" in m) - r.t_start
    # the RAMP goes to the LOW gains, not to the plan's row-0 gains (kp row 0 = SONIC kp here)
    i = int(np.argmax(t >= t_rep + r.t_start + 0.2))
    assert np.allclose(kp[i], 0.5 * g.SONIC_KP, rtol=1e-6) or np.all(kp[i] <= 0.5 * g.SONIC_KP + 1e-6)
    assert np.abs(np.diff(q, axis=0)).max() <= 0.2 + 1e-9                                  # at most the runner's rate clamp per tick
    assert r.fault is None and abs(q[int(np.argmax(t >= t_rep + r.t_start + 1.0))] - traj_q0).max() < 0.5 * 1.0 + 0.05   # started from where the limbs are


def test_reposition_only_holds_at_row0_and_ramp_only_does_not_reposition(slay):
    q0 = safe(np.linspace(-0.3, 0.3, 29) + 0.5)
    r, link, _ = make_runner(slay, q0, mode="only")
    r.run()
    assert phases(r)[:3] == ["RAMP", "REPOSITION", "ESTOP_HOLD"] and r.fault is None and r.phase == "ESTOP_HOLD"
    assert np.abs(link.q - safe(np.linspace(-0.3, 0.3, 29))).max() < 0.05
    gs.ScriptedRunner.traj = make_traj(T=300)
    link2 = FollowLink(safe(q0))
    r2 = gs.ScriptedRunner(slay, None, link2, live=True, handover=False, verbose=False, max_seconds=10.0, ramp_only=True, reposition="on")
    r2.run()
    assert "REPOSITION" not in phases(r2) and r2.reposition_mode == "off"                    # S2 stays the plain gains ramp


def test_body_rolling_during_reposition_damps_the_lying_robot(slay):
    roll = lambda t: qmul(SUPINE, quat_about([0, 0, 1], 20.0 * max(0.0, t - 3.0)))           # starts to roll 1 s into the reposition
    r, link, _ = make_runner(slay, np.linspace(-0.3, 0.3, 29) + 0.8, quat_of=roll)
    r.run()
    assert r.fault == "reposition_abort" and r.phase in ("DAMP", "FINISHED") and r.exit_code == 2
    assert any("REPOSITION ABORTED" in m for _t, m in r.events)
    assert np.all(link.published[-1][1].kp == 0)                                              # damping: it is lying, that is safe
    assert "POLICY" not in phases(r)


def test_reposition_off_starts_the_plan_at_once(slay):
    r, link, _ = make_runner(slay, np.linspace(-0.3, 0.3, 29), mode="off")
    r.run()
    assert phases(r)[:2] == ["RAMP", "POLICY"]


def test_scripted_ramp_only_holds_instead_of_raising(slay):
    """Found by the reposition-only test: ESTOP_HOLD calls on_hold -> Player.freeze, which needs the plan clock; --ramp-only never starts it."""
    gs.ScriptedRunner.traj = make_traj(T=300)
    link = FollowLink(safe(np.linspace(-0.3, 0.3, 29)), t_max=8.0)
    r = gs.ScriptedRunner(slay, None, link, live=True, handover=False, verbose=False, ramp_only=True)
    r.run()
    assert phases(r)[:2] == ["RAMP", "ESTOP_HOLD"] and not any("EXCEPTION" in m for _t, m in r.events)


def test_reposition_is_off_by_default_and_flags_exclude_each_other(capsys):
    # decision 2026-12-11: MuJoCo N=200 gave 176 stood with reposition vs 183 without, so the default is off
    src = (Path(gs.__file__)).read_text()
    assert 'reposition_default = "off"' in src
    for combo in (["--reposition", "--no-reposition"], ["--reposition", "--reposition-only"]):
        with pytest.raises(SystemExit):
            g.main(["check", "--layout", "x.yaml", *combo])
    with pytest.raises(SystemExit):
        g.main(["check", "--layout", "x.yaml", "--reposition"])     # plain runner: only the scripted runner repositions
