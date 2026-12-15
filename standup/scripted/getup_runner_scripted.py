#!/usr/bin/env python3
"""Get-up runner, SCRIPTED TRAJECTORY mode (no ONNX policy): plays a 50 Hz keyframe trajectory (make_traj.py) with the
joint-space standing balancer (balance.py) at the end, then hands over to SONIC exactly like the policy runner.

    getup_runner_scripted.py --traj traj/getup_v1.npz replay  --layout layout_scripted_g1.yaml --replay ls.npz
    getup_runner_scripted.py --traj traj/getup_v1.npz dry-run --layout layout_scripted_g1.yaml --iface eth0
    getup_runner_scripted.py --traj traj/getup_v1.npz run     --layout layout_scripted_g1.yaml --iface eth0 --allow-lowcmd [...]

Everything except the controller is the policy runner's code, used UNCHANGED: getup_runner_base.py is a byte-for-byte
copy of runner/getup_runner.py (md5 f6c2c3ebae9c77faa3b254416d948aca, copied 2026-12-11 03:53): DDS link, prechecks,
watchdog, per-step clamps (range, rate 10 rad/s, predicted torque <= effort), e-stop table, done detector, SONIC gate,
logging. What this file changes (subclass ScriptedRunner):
  * the "policy" is player_core.Player: target = trajectory row (+ balance offsets), gains = the trajectory's kp/kd row
    (they vary by phase: arms x3 and waist x4 SONIC kp while pushing on the floor, legs x2 from the tuck on);
  * RAMP ramps to the trajectory's first-row gains (layout kp/kd are replaced by them);
  * the player's own abort (IMU tilt beyond the planned envelope of the phase) is an e-stop "plan_deviation"
    (posture lying / half-risen -> damping, standing -> damping; see the base e-stop table);
  * the trajectory is refused at load unless it passes player_core.validate (shapes, finite, ranges, kp <= 4x / kd <= 2x
    SONIC, balancer gains, tilt envelope present); gains are re-checked every tick (bad -> plan_deviation);
  * the player also aborts on a leg tracking error > 0.6 rad for 0.5 s;
  * an operator stop while standing (POLICY_HOLD) freezes the plan at the current row (balancer keeps going);
  * done is only looked for after the trajectory has ended (the player then holds SONIC's default pose with the balancer).
NOTHING HERE HAS RUN ON A ROBOT.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import getup_runner_base as B  # noqa: E402
from player_core import Player, load_traj, validate  # noqa: E402

TRAJ = None
KP_MAX = 4.0 * B.SONIC_KP   # per-joint gain bounds checked at load and on every tick
KD_MAX = 2.0 * B.SONIC_KD


class ScriptedRunner(B.Runner):
    def __init__(self, lay, policy, link, live, **kw):
        super().__init__(lay, policy, link, live, **kw)
        self.traj = TRAJ
        self.player = Player(TRAJ)
        self.player_started = False
        lay.kp = np.asarray(TRAJ["kp"][0], float).copy()   # RAMP goes to the trajectory's first gains
        lay.kd = np.asarray(TRAJ["kd"][0], float).copy()
        self.last_play = None

    def _play(self, t, s):
        if not self.player_started:
            self.player.start(s.q, t)
            self.player_started = True
        cmd = self.player.step(t, s.q, s.dq, s.quat, s.gyro)
        self.last_play = cmd
        return cmd

    def policy_step(self, s):  # used by the base only in GATE_OPEN to keep the controller's state current
        cmd = self._play(self.link.now(), s)
        return cmd["q"], np.zeros(self.lay.n_act)

    def control(self, t, s, height, feet, tilt):
        lay = self.lay
        prev = self.last_cmd.q if self.last_cmd is not None else None
        if self.phase == "RAMP":
            return super().control(t, s, height, feet, tilt)
        if self.phase == "POLICY_HOLD":   # operator stop while standing: stop advancing along the plan, keep balancing
            self.player.freeze(t)
        cmd = self._play(t, s)
        if not (np.isfinite(cmd["kp"]).all() and np.isfinite(cmd["kd"]).all() and (cmd["kp"] >= 0).all()
                and (cmd["kd"] >= 0).all() and (cmd["kp"] <= KP_MAX + 1e-6).all() and (cmd["kd"] <= KD_MAX + 1e-6).all()):
            cmd["abort"] = cmd["abort"] or "bad gains"
        if cmd["abort"]:
            self.say(t, f"PLAN DEVIATION: {cmd['abort']}")
            self.estop(t, "plan_deviation")
            return cmd["q"], np.zeros(lay.n_act)
        if self.phase == "HOLD_FOR_SONIC" and self.maybe_open_gate(t, s, height, tilt):
            return cmd["q"], np.zeros(lay.n_act)
        q = B.limit_command(lay, cmd["q"], cmd["kp"], cmd["kd"], s, prev, self.counts)
        self.send(B.Cmd(q, cmd["kp"].copy(), cmd["kd"].copy()))
        if self.phase == "POLICY" and cmd["done"]:
            if self.done_det.update(t, height, feet, tilt, s.gyro, s.dq[np.r_[0:15]]):
                self.done_t = t
                self.say(t, f"DONE: standing (height {height:.3f} m, tilt {tilt:.1f} deg)")
                if self.handover:
                    self.set_phase(t, "HOLD_FOR_SONIC", "(the balancer keeps the robot up until SONIC's first rt/lowcmd)")
                else:
                    self.estop(t, "done_no_handover")
        return cmd["q"], np.zeros(lay.n_act)


def main(argv=None):
    global TRAJ
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--traj" not in argv:
        print("usage: getup_runner_scripted.py --traj FILE.npz <runner mode and options>")
        return 1
    k = argv.index("--traj")
    path = argv[k + 1]
    del argv[k:k + 2]
    TRAJ = load_traj(path)
    tr = TRAJ
    print(f"trajectory {path}: {tr['T']} rows, {tr['t_end']:.1f} s, phases {tr['phase_names']}, "
          f"max kp {np.max(tr['kp']):.0f}, balancer kx {float(tr['kx'])} ky {float(tr['ky'])}")
    # whole-file check before anything else: keys, shapes, finite, ranges (runner table AND the player's narrower waist),
    # gains within 4x SONIC kp / 2x SONIC kd, balancer gains, and a real tilt envelope (no 180 deg placeholder)
    lo, hi = B.JOINT_RANGE[:, 0], B.JOINT_RANGE[:, 1]
    probs = validate(tr, KP_MAX, KD_MAX, need_envelope="--no-envelope-ok" not in argv)
    if "--no-envelope-ok" in argv:
        argv.remove("--no-envelope-ok")
    if np.any(tr["q_ref"] < lo - 1e-6) or np.any(tr["q_ref"] > hi + 1e-6):
        probs.append("q_ref outside the runner's joint table")
    if probs:
        print("REFUSED: " + "; ".join(probs))
        return 1
    B._load_policy = lambda lay: None   # no ONNX
    B.Runner = ScriptedRunner           # base main() builds the runner by this name
    if "check" in argv:
        print("check: trajectory loaded and inside the joint ranges")
        return 0
    return B.main(argv)


if __name__ == "__main__":
    sys.exit(main())
