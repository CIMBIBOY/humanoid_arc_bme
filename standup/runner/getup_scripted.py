#!/usr/bin/env python3
"""Get-up runner, SCRIPTED TRAJECTORY mode: the keyframe player (scripted/player_core.py + balance.py, imported from there, not
copied) on top of getup_runner.py. The behaviour supervisor (humanoid_arc_bme/behaviour) uses ScriptedRunner and load_checked;
the CLI below is for bench work on one plan:

    getup_scripted.py --traj ../scripted/traj/getup_back_i2w.npz check   --layout layout_scripted_g1_back_i2w.yaml
    getup_scripted.py --traj ../scripted/traj/getup_back_i2w.npz replay  --layout layout_scripted_g1_back_i2w.yaml --replay ls.npz
    getup_scripted.py --traj ../scripted/traj/getup_back_i2w.npz dry-run --layout layout_scripted_g1_back_i2w.yaml --iface eth0
    getup_scripted.py --traj ../scripted/traj/getup_back_i2w.npz run     --layout layout_scripted_g1_back_i2w.yaml --iface eth0 --allow-lowcmd [...]

Everything except the controller is getup_runner.py, unchanged: DDS link, prechecks, watchdog, clamps, the e-stop table
(never damps an upright robot by itself), the PROTOCOL finished check, the SONIC gate, the ZMQ start sender, logging.
What this mode changes:
  * the controller is player_core.Player: target = trajectory row (+ balancer offsets), gains = the row's kp/kd;
  * RAMP ramps to the trajectory's first-row gains;
  * the trajectory file must match `scripted.traj_sha256` in the layout (`run` refuses otherwise, also --ramp-only;
    the other modes warn) and pass player_core.validate with a real tilt envelope (no bypass flag);
  * fall check over the WHOLE plan: the player's per-row envelope on the stance rows, and on the floor rows (where the
    envelope is 180 = off) a finite limit `scripted.floor_tilt_max_deg` (default 100 deg, the layout sets 110: lying is 90, so this catches a
    roll past flat / pelvis turning over; a fall back onto the seat is the player's retry, and the operator's);
  * a plan deviation (tilt beyond the envelope, leg tracking error 0.6 rad for 0.5 s) on a robot that is not upright ->
    e-stop "plan_deviation" (damping, it is low); on an upright robot it is only noted and the balancer keeps going
    (same rule as every other fault the controller survives); bad gains or a non-finite target -> "nonfinite" (upright:
    freeze; otherwise damping);
  * an operator stop while upright (POLICY_HOLD) freezes the plan at the current row, the balancer keeps going;
  * done = the plan has ended AND the PROTOCOL finished check holds (0.5 s).
Robot runs: standup/robot_logs/ (getup_back_i2w, getup_front_f3w).
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import getup_runner as G  # noqa: E402
import reposition as RP  # noqa: E402

PLAYER_DIR = HERE.parent / "scripted"
KP_MAX = 4.0 * G.SONIC_KP   # per-joint gain bounds, as the scripted agent's runner: checked at load and on every tick
KD_MAX = 2.0 * G.SONIC_KD
NOTE_ONLY_PLAN = "plan_deviation"


def _player_modules(player_dir=PLAYER_DIR):
    if str(player_dir) not in sys.path:
        sys.path.insert(0, str(player_dir))
    import player_core
    return player_core


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def supine_gate_abort(row, gate_row, body_x_up, min_up=0.9, window=25):
    """Opt-in posture gate for face-down plans (layout scripted.supine_gate: true). The roll rows end in a still supine hold; in the window
    [gate_row, gate_row + window] (rows) the pelvis x axis must point UP (world z of body x >= min_up: 1 on the back, -1 face down). Returns
    an abort string, or None (gate off: gate_row < 0; outside the window; supine)."""
    if gate_row < 0 or row < gate_row or row > gate_row + window:
        return None
    if body_x_up >= min_up:
        return None
    return f"not supine at the end of the roll (row {row}): body x axis up {body_x_up:+.2f}, need >= {min_up:.2f}"


class ScriptedRunner(G.Runner):
    traj: dict | None = None        # set by main() (or tests) before construction
    reposition_default = "off"      # MuJoCo N=200: reposition 176 stood vs 183 without; --reposition on/only enables it (reposition.py)
    supports_reposition = True
    floor_soft_faults = True

    def __init__(self, lay, policy, link, live, **kw):
        super().__init__(lay, policy, link, live, **kw)
        if self.traj is None:
            raise RuntimeError("ScriptedRunner.traj is not set")
        pc = _player_modules()
        self.player = pc.Player(self.traj)
        self.player_started = False
        sc = lay.scripted or {}
        self.start_pose = str(sc.get("start_pose", "supine"))      # opt-in: "prone" = face-down plan (precheck below)
        self.prone_max_deg = float(sc.get("prone_max_deg", self.PRONE_MAX_DEG))   # opt-in (default = PRONE_MAX_DEG): how far from face down the prone precheck still accepts
        if self.ramp_only or self.start_pose == "prone":
            self.reposition_mode = "off"                          # S2 = the plain gains ramp, nothing moves (REPOSITION assumes a back start)
        self.repo_cfg = RP.RepositionCfg(**{k: float(v) if k != "gyro_ticks" else int(v)
                                            for k, v in (sc.get("reposition") or {}).items()})
        self.repo: RP.Repositioner | None = None
        kp0, kd0 = np.asarray(self.traj["kp"][0], float), np.asarray(self.traj["kd"][0], float)
        if self.reposition_mode == "off":
            lay.kp, lay.kd = kp0.copy(), kd0.copy()               # RAMP goes to the trajectory's first gains
        else:                                                     # RAMP goes to the LOW reposition gains; the Repositioner ramps them up
            lay.kp, lay.kd = self.repo_cfg.gain_scale * kp0, math.sqrt(self.repo_cfg.gain_scale) * kd0
        self.floor_tilt_max = float(sc.get("floor_tilt_max_deg", 100.0))
        # until the end of the player's retry window, while a retry is still left: a failed push lies curled on its back at
        # 113-128 deg (Isaac, scripted agent, 30 randomised v8 trials; passes peak at 86-91), and must reach the retry rows
        self.floor_tilt_max_retry = float(sc.get("floor_tilt_max_retry_deg", self.floor_tilt_max))
        self.retry_end_row = (int(self.traj["retry_row"]) + pc.RETRY_WIN) if int(self.traj.get("retry_max", 0)) > 0 else -1
        self.retry_fwd_z = float(getattr(self.player, "retry_fwd_z", pc.RETRY_FWD_Z))
        # opt-in stillness gate before DONE (layout scripted.require_ready: true): the plan must also have reported player "ready"
        # (gyro rms and tilt low for 1 s after the plan end); after scripted.ready_timeout_s the old behaviour (DONE on the finished
        # check alone) applies, so a robot that never gets still is not held forever. Default off: nothing changes.
        self.require_ready = bool(sc.get("require_ready", False))
        self.ready_timeout_s = float(sc.get("ready_timeout_s", 8.0))
        # opt-in supine gate (layout scripted.supine_gate: true): at the end of the plan's 'roll' phase the robot must lie on its back, else abort
        # (damp). Default off: nothing changes. gate_row = last row of the phase named 'roll' (-1 if the plan has none).
        self.supine_gate = bool(sc.get("supine_gate", False))
        self.supine_gate_min = float(sc.get("supine_gate_min_up", 0.9))
        self.supine_gate_row = -1
        if self.supine_gate:
            names = [str(n) for n in self.traj["phase_names"]]
            if "roll" in names:
                self.supine_gate_row = int(np.where(np.asarray(self.traj["phase"]) == names.index("roll"))[0].max())
        self.plan_done_first_t = None
        self.retries_seen = 0
        self.retry_latch = False      # a retry just fired: keep the retry limit until the robot first comes below 110 deg
        self.last_play = None

    PRONE_MAX_DEG = 25.0

    def precheck(self, s, n_rate=None, foreign_since=0):
        """The base precheck (supine runs: unchanged, "not face up" stays). With scripted.start_pose: prone in the layout (face-down plan)
        the face-up test is replaced by: the pelvis x axis points down within PRONE_MAX_DEG (gravity in body x >= cos 25 deg).
        Every other check (lying, rate, temperature, joints, foreign writer, ...) is the base's."""
        bad = super().precheck(s, n_rate, foreign_since)
        sp = str((self.lay.scripted or {}).get("start_pose", "supine"))
        if sp == "supine" or s is None:
            return bad
        if sp != "prone":
            return bad + [f"layout scripted.start_pose {sp!r}: supine | prone"]
        bad = [b for b in bad if not b.startswith("not face up")]
        g = G.projected_gravity(s.quat)
        if G.tilt_deg(s.quat) >= self.lay.safety.lying_tilt_deg and g[0] < math.cos(math.radians(self.prone_max_deg)):
            bad.append(f"not face down (prone plan): gravity in body x = {g[0]:+.2f}, need >= {math.cos(math.radians(self.prone_max_deg)):.2f} "
                       f"(within {self.prone_max_deg:.0f} deg of face down)")
        return bad

    def _play(self, t, s):
        if not self.player_started:
            self.player.start(s.q, t)
            self.player_started = True
        cmd = self.player.step(t, s.q, s.dq, s.quat, s.gyro)
        gains_ok = (np.isfinite(cmd["kp"]).all() and np.isfinite(cmd["kd"]).all() and (cmd["kp"] >= 0).all()
                    and (cmd["kd"] >= 0).all() and (cmd["kp"] <= KP_MAX + 1e-6).all() and (cmd["kd"] <= KD_MAX + 1e-6).all())
        if not gains_ok or not np.isfinite(cmd["q"]).all():
            raise FloatingPointError("scripted player: bad gains or non-finite target")
        lim = float(self.traj["tilt_lim"][cmd["row"]])
        if cmd["retries"] > self.retries_seen:          # the player restarted the plan this tick (also the LAST retry)
            self.retries_seen, self.retry_latch = cmd["retries"], True
        if cmd["tilt"] < self.floor_tilt_max:
            self.retry_latch = False
        retry_left = (cmd["row"] <= self.retry_end_row and self.player.retries < self.player.retry_max
                      and self.player.freeze_i is None)  # a frozen plan cannot retry
        # only a robot lying curled on its BACK (pelvis x axis up, as the player's retry needs) gets the retry limit; one
        # rolling over onto its front is damped at the normal limit (no retry would ever pick it up)
        on_back = float(G.quat_to_rot(s.quat)[2, 0]) > self.retry_fwd_z - 0.2
        floor_lim = self.floor_tilt_max_retry if ((retry_left or self.retry_latch) and on_back) else self.floor_tilt_max
        if cmd["abort"] is None and lim >= 179.0 and cmd["tilt"] > floor_lim:
            cmd["abort"] = f"tilt {cmd['tilt']:.0f} > {floor_lim:.0f} deg on the floor (row {cmd['row']})"
        if cmd["abort"] is None and self.supine_gate:
            cmd["abort"] = supine_gate_abort(cmd["row"], self.supine_gate_row, float(G.quat_to_rot(s.quat)[2, 0]), self.supine_gate_min)
        self.last_play = cmd
        return cmd

    def after_ramp(self, t):
        if self.reposition_mode == "off":
            return super().after_ramp(t)
        s = self.link.latest()
        q0 = self.last_cmd.q if self.last_cmd is not None else s.q
        self.repo = RP.Repositioner(q0, self.traj["q_ref"][0], self.traj["kp"][0], self.traj["kd"][0], s.quat, self.repo_cfg, t0=t)
        c = self.repo_cfg
        if self.repo.too_far:
            self.say(t, f"REPOSITION REFUSED: the limbs are too far from the plan's start pose ({self.repo.T:.0f} s needed, limit {c.max_profile_s:g} s)")
            self.estop(t, "reposition_abort")
            return
        self.set_phase(t, "REPOSITION", f"(every joint to the plan's row 0 in {self.repo.T:.1f} s, peak {c.max_rate:g} rad/s, gains x{c.gain_scale:g}; "
                                        f"largest distance {self.repo.max_err:.2f} rad; the plan starts when all joints are within {c.tol_rad:g} rad)")

    def reposition_control(self, t, s):
        lay = self.lay
        cmd = self.repo.step(t, s.q, s.dq, s.quat, s.gyro)
        zero = np.zeros(lay.n_act)
        if cmd["state"] == "abort":
            self.say(t, f"REPOSITION ABORTED: {cmd['why']}. The robot is damped (it is lying). Reposition the limbs by hand and start again.")
            self.estop(t, "reposition_abort")
            return cmd["q"], zero
        prev = self.last_cmd.q if self.last_cmd is not None else None
        q = G.limit_command(lay, cmd["q"], cmd["kp"], cmd["kd"], s, prev, self.counts)
        self.send(G.Cmd(q, cmd["kp"].copy(), cmd["kd"].copy()))
        if cmd["state"] == "arrived":
            self.say(t, f"REPOSITION done in {t - self.phase_t0:.1f} s: largest joint error to row 0 {self.repo.err(s.q)[0]:.3f} rad, body rolled at most "
                        f"{self.repo.max_roll_deg:.1f} deg")
            if self.reposition_mode == "only":
                self.estop(t, "reposition_only")
            else:
                self.set_phase(t, "POLICY", "(limbs at the plan's row 0; the plan starts)")
        return cmd["q"], zero

    def on_hold(self, t):
        if self.player_started:           # --ramp-only / --reposition-only stop before the plan clock exists: nothing to freeze (this raised AttributeError)
            self.player.freeze(t)           # a freeze (ESTOP_HOLD) also stops the plan clock: a resume continues at that row

    def policy_step(self, s):  # the base calls this in GATE_OPEN and when resuming from a freeze
        cmd = self._play(self.link.now(), s)
        return cmd["q"], np.zeros(self.lay.n_act)

    def control(self, t, s, height, feet, tilt):
        lay = self.lay
        if self.phase == "RAMP":
            return super().control(t, s, height, feet, tilt)
        if self.phase == "REPOSITION":
            return self.reposition_control(t, s)
        prev = self.last_cmd.q if self.last_cmd is not None else None
        if self.phase == "POLICY_HOLD":   # operator stop while upright: stop advancing along the plan, keep balancing
            self.player.freeze(t)
        cmd = self._play(t, s)
        zero = np.zeros(lay.n_act)
        if cmd["abort"]:
            if self.upright:
                self.note(t, NOTE_ONLY_PLAN, f"({cmd['abort']}) the balancer keeps going")
            elif cmd["abort"].startswith("leg tracking") and self.floor_soft_fault(t, "plan_tracking"):
                pass       # S6: the legs lag on the floor (blocked, or slow under load): the plan and its retry go on, within a finite budget
            else:
                self.say(t, f"PLAN DEVIATION: {cmd['abort']}")
                self.estop(t, NOTE_ONLY_PLAN)
                return cmd["q"], zero
        if self.phase == "HOLD_FOR_SONIC" and self.maybe_open_gate(t, s, height, tilt):
            return cmd["q"], zero
        q = G.limit_command(lay, cmd["q"], cmd["kp"], cmd["kd"], s, prev, self.counts)
        self.send(G.Cmd(q, cmd["kp"].copy(), cmd["kd"].copy()))
        if cmd["done"] and self.plan_done_first_t is None:
            self.plan_done_first_t = t
        ready_ok = (not self.require_ready or cmd.get("ready", False)
                    or (self.plan_done_first_t is not None and t - self.plan_done_first_t > self.ready_timeout_s))
        if self.phase == "POLICY" and cmd["done"] and self.finished_ok and ready_ok:
            self.done_t = t
            v = self.done_det.last
            self.say(t, f"DONE (plan ended, PROTOCOL check held {lay.done.hold_s} s): height {v['height']:.3f} m, tilt "
                        f"{v['tilt']:.1f} deg, retries {cmd['retries']}")
            if self.handover:
                self.set_phase(t, "HOLD_FOR_SONIC", "(the balancer keeps the robot up until the gate)")
            else:
                self.estop(t, "done_no_handover")
        return cmd["q"], zero


def load_checked(path, lay=None) -> tuple[dict | None, list[str], str]:
    """(trajectory, problems, sha256). Problems = player_core.validate (gain bounds, a real envelope) + the runner's ranges."""
    import io
    pc = _player_modules()
    raw = Path(path).read_bytes()         # one read: the hash is of exactly the bytes that are played
    sha = hashlib.sha256(raw).hexdigest()
    tr = pc.load_traj(io.BytesIO(raw))
    probs = pc.validate(tr, KP_MAX, KD_MAX, need_envelope=True)
    lo, hi = G.JOINT_RANGE[:, 0], G.JOINT_RANGE[:, 1]
    if not probs and (np.any(tr["q_ref"] < lo - 1e-6) or np.any(tr["q_ref"] > hi + 1e-6)):
        probs.append("q_ref outside the runner's joint table")
    return tr, probs, sha


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--traj" not in argv:
        print("usage: getup_scripted.py --traj FILE.npz <getup_runner mode and options>")
        return 1
    k = argv.index("--traj")
    path = argv[k + 1]
    del argv[k:k + 2]
    if "--no-envelope-ok" in argv:
        print("REFUSED: --no-envelope-ok does not exist in this runner (the tilt envelope is required).")
        return 1
    mode = next((x for x in argv if x in ("check", "dry-run", "record", "replay", "run", "summary")), None)
    if mode in ("record", "summary"):
        return G.main(argv)
    tr, probs, sha = load_checked(path)
    print(f"trajectory {path}: sha256 {sha}, {tr['T']} rows, {tr['t_end']:.1f} s, phases {tr['phase_names']}, "
          f"max kp {np.max(tr['kp']):.0f}")
    if probs:
        print("REFUSED: " + "; ".join(probs))
        return 1
    lay_path = argv[argv.index("--layout") + 1] if "--layout" in argv else None
    pin = None
    if lay_path:
        lay = G.load_layout(lay_path)
        pin = (lay.scripted or {}).get("traj_sha256")
        pin = str(pin).lower() if pin else None
    if pin != sha:
        why = ("the layout pins no trajectory (scripted.traj_sha256)" if not pin
               else f"the trajectory's sha256 is not the layout's scripted.traj_sha256 ({pin})")
        if mode == "run":
            print("REFUSED:", why)
            return 1
        print("WARNING:", why, "(run would refuse)")
    ScriptedRunner.traj = tr
    pc = _player_modules()
    print(f"player code: {pc.__file__} sha256 {sha256_file(pc.__file__)[:16]}")
    return G.main(argv, runner_cls=ScriptedRunner, policy_loader=lambda lay: None, refusal=lambda lay: None,
                  banner="scripted get-up runner")


if __name__ == "__main__":
    sys.exit(main())
