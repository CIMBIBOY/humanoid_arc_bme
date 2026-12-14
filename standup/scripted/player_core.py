"""Keyframe get-up player: the robot-independent logic (numpy only). Used unchanged by the MuJoCo evaluation
(evaluate.py) and by the robot runner copy (getup_runner_scripted.py).

Trajectory file (npz, 50 Hz, written by make_traj.py):
  q_ref  [T,29]  joint targets (hardware order), feed-forward offsets already included
  kp, kd [T,29]  gains to send
  bal    [T]     1 = standing-balance feedback active (ankle offsets from balance.Balancer)
  com_b  [T,3]   COM in the pelvis frame at the planned pose (for the Balancer)
  e_ref  [T,2]   Balancer error at the planned pose
  phase  [T]     phase index; names in phase_names
  tilt_lim [T]   abort if the IMU tilt exceeds this (deg); taken from the nominal run + margin
  dt, kx, kv, ky, kvy, max_shift   scalars; optional hip_k (hip pitch offset = hip_k * ankle pitch offset)
After the last row the player holds the last row (pose, gains) with the Balancer on: that is the standing hold, which
must hand over to SONIC (see README: hand-over).

Per tick: index = round(t/dt); target = q_ref[i] (+ start blend + balance offsets), clipped to the joint range minus
0.02 rad and to MAX_RATE rad per tick. Abort reasons are returned, never acted on here (the runner decides).
"""
import numpy as np

from balance import Balancer, quat_to_rot

# joint ranges (rad): SONIC g1_29dof.xml = runner/getup_runner.py JOINT_RANGE, except waist roll/pitch +-0.26 (URDF)
JOINT_RANGE = np.array([
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.618, 2.618), (-0.2618, 0.2618), (-0.2618, 0.2618),   # waist roll/pitch: the kinematics URDF's +-0.26 (safer)
    (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
    (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
])
LO = JOINT_RANGE[:, 0] + 0.02
HI = JOINT_RANGE[:, 1] - 0.02
MAX_RATE = 0.2       # rad per 20 ms tick (10 rad/s), as the runner
START_BLEND_S = 1.0  # the first second blends from the measured lying pose into the planned one
MAX_SHIFT_CAP = 0.5  # rad, cap on the balancer's ankle offset (value validated in sim; ankle pitch range is -0.87..0.52)
TRACK_ERR = 0.6      # rad: leg joint |measured - commanded| above this ...
TRACK_TICKS = 25     # ... for this many consecutive ticks (0.5 s) -> abort "tracking"
LEGS = np.r_[0:12]
WAIST_ROLL = 13
RETRY_FWD_Z = 0.3    # pelvis x axis z above this in the retry window = seated/lying on the back -> retry
RETRY_WIN = 50       # rows (1 s) after retry_row in which that is checked
REQUIRED = ("q_ref", "kp", "kd", "bal", "com_b", "e_ref", "phase", "phase_names", "tilt_lim", "dt", "kx", "kv", "ky", "kvy",
            "max_shift")


def validate(tr, kp_max=None, kd_max=None, need_envelope=False):
    """Problems with a loaded trajectory (empty list = fine). kp_max/kd_max: per-joint upper bounds."""
    p = [f"missing {k}" for k in REQUIRED if k not in tr]
    if p:
        return p
    T = len(tr["q_ref"])
    if T < 1 or abs(float(tr["dt"]) - 0.02) > 1e-9:
        p.append("T < 1 or dt != 0.02")
    for k, shp in (("q_ref", (T, 29)), ("kp", (T, 29)), ("kd", (T, 29)), ("bal", (T,)), ("com_b", (T, 3)),
                   ("e_ref", (T, 2)), ("phase", (T,)), ("tilt_lim", (T,))):
        a = np.asarray(tr[k])
        if a.shape != shp:
            p.append(f"{k} shape {a.shape} != {shp}")
        elif not np.isfinite(a.astype(float)).all():
            p.append(f"{k} not finite")
    if p:
        return p
    if np.any(tr["q_ref"] < JOINT_RANGE[:, 0] - 1e-6) or np.any(tr["q_ref"] > JOINT_RANGE[:, 1] + 1e-6):
        p.append("q_ref outside the joint ranges")
    if np.any(tr["kp"] < 0) or np.any(tr["kd"] < 0):
        p.append("negative kp/kd")
    if kp_max is not None and np.any(tr["kp"] > kp_max + 1e-6):
        p.append(f"kp above the bound (max ratio {np.max(tr['kp'] / kp_max):.2f})")
    if kd_max is not None and np.any(tr["kd"] > kd_max + 1e-6):
        p.append(f"kd above the bound (max ratio {np.max(tr['kd'] / kd_max):.2f})")
    if "hand_q" in tr:                                     # opt-in finger posture: (T, 14) in the model's hand joint order, within the Dex3 ranges
        hq = np.asarray(tr["hand_q"])
        if hq.shape != (T, 14):
            p.append(f"hand_q shape {hq.shape} != {(T, 14)}")
        elif not np.isfinite(hq.astype(float)).all() or np.abs(hq).max() > 2.1:
            p.append("hand_q not finite or outside +-2.1 rad")
    ph = np.asarray(tr["phase"])
    if ph.min() < 0 or ph.max() >= len(tr["phase_names"]):
        p.append("phase index out of range")
    if not (0 <= float(tr["max_shift"]) <= MAX_SHIFT_CAP):
        p.append(f"max_shift {float(tr['max_shift'])} outside 0..{MAX_SHIFT_CAP}")
    for k in ("kx", "kv", "ky", "kvy") + (("hip_k",) if "hip_k" in tr else ()):
        if not (0 <= float(tr[k]) <= 40):
            p.append(f"balancer gain {k} outside 0..40")
    for k, hi in (("k_roll", 6.0), ("k_roll_d", 1.0)):     # leg-length roll term: a negative gain destabilises (sim: 0/20)
        if k in tr and not (0 <= float(tr[k]) <= hi):
            p.append(f"roll gain {k} outside 0..{hi:g}")
    if "fb_row" in tr:                                    # opt-in waist-roll feedback (kneeling)
        if np.asarray(tr["fb_row"]).shape != (T,) or not np.isfinite(np.asarray(tr["fb_row"], float)).all():
            p.append("fb_row shape/finite")
        elif np.any(np.asarray(tr["fb_row"]) < 0) or np.any(np.asarray(tr["fb_row"]) > 1):
            p.append("fb_row outside 0..1")
        if "fb_vec" in tr and (np.asarray(tr["fb_vec"]).shape != (29,) or np.abs(np.asarray(tr["fb_vec"], float)).max() > 2.0):
            p.append("fb_vec shape / above 2")
        for k, hi in (("fb_k", 6.0), ("fb_kd", 1.5), ("fb_cap", 0.24)):
            if k in tr and not (abs(float(tr[k])) <= hi):
                p.append(f"{k} outside +-{hi:g}")
    for k in ("pace_noback_pitch_deg", "pace_abort_pitch_deg"):     # opt-in forward-pitch guard of the lift window
        if k in tr and not (0.0 <= float(tr[k]) <= 80.0):
            p.append(f"{k} outside 0..80")
    st = np.asarray(tr["bal"]) > 0
    if int(tr.get("retry_max", 0)) > 0:   # rows up to the end of the retry window are allowed to have no tilt limit
        st[:int(tr["retry_row"]) + RETRY_WIN + 1] = False
    if need_envelope and (not st.any() or float(np.max(np.asarray(tr["tilt_lim"])[st])) >= 179):
        p.append("no tilt envelope on the stance rows (bal > 0): build it with envelope.py")
    return p


def leg_elevation(q_hip, quat):
    """Elevation angle (rad, +up) of a straight leg's axis in the world for hip pitch q_hip and the pelvis orientation quat.
    The leg axis in the pelvis frame is (-sin q, 0, -cos q): q = 0 hangs down, q = -pi/2 points horizontally forward."""
    R = quat_to_rot(quat)
    z = -np.sin(q_hip) * R[2, 0] - np.cos(q_hip) * R[2, 2]
    return float(np.arcsin(np.clip(z, -1.0, 1.0)))


def hip_for_elevation(eps, quat):
    """Inverse of leg_elevation (the flexed branch, q < 0): hip pitch that puts a straight leg at elevation eps."""
    R = quat_to_rot(quat)
    rho = float(np.hypot(R[2, 0], R[2, 2]))
    al = float(np.arctan2(R[2, 0], R[2, 2]))
    c = float(np.clip(-np.sin(eps) / max(rho, 1e-6), -1.0, 1.0))
    return al - float(np.arccos(c))


def load_traj(path):
    z = np.load(path, allow_pickle=False)
    tr = {k: z[k] for k in z.files}
    tr["dt"] = float(tr["dt"])
    tr["T"] = len(tr["q_ref"])
    tr["t_end"] = tr["T"] * tr["dt"]
    tr["phase_names"] = [str(s) for s in tr["phase_names"]]
    return tr


class Player:
    def __init__(self, traj):
        self.tr = traj
        self.bal = Balancer(kx=float(traj["kx"]), kv=float(traj["kv"]), ky=float(traj["ky"]), kvy=float(traj["kvy"]),
                            max_shift=min(float(traj["max_shift"]), MAX_SHIFT_CAP), dt=traj["dt"],
                            hip_k=float(traj["hip_k"]) if "hip_k" in traj else 0.0,
                            k_roll=float(traj["k_roll"]) if "k_roll" in traj else 0.0,          # leg-length roll term (balance.py);
                            k_roll_d=float(traj["k_roll_d"]) if "k_roll_d" in traj else 0.0)    # files without the keys: off
        self.prev_cmd = None
        self.freeze_i = None
        self.bad_ticks = 0
        self.retries = 0
        self.retry_row = int(traj["retry_row"]) if "retry_row" in traj else -1
        self.retry_max = int(traj["retry_max"]) if "retry_max" in traj else 0
        # optional per-file retry threshold (pelvis x-axis z); files without it keep RETRY_FWD_Z = 0.3
        self.retry_fwd_z = float(traj["retry_fwd_z"]) if "retry_fwd_z" in traj else RETRY_FWD_Z
        # optional escalation: on retry r (1-based) the kp of the push rows (phase retry_phase) is multiplied by
        # retry_kp_scale[r-1] (kd by its sqrt); still clipped by validate()'s bounds in the runner
        self.retry_kp_scale = np.asarray(traj["retry_kp_scale"], float) if "retry_kp_scale" in traj else None
        self.retry_phase = int(traj["retry_phase"]) if "retry_phase" in traj else -1
        # optional waist-roll feedback on the rows with fb_row > 0 (kneeling on one shin: the pelvis roll angle and rate move the waist roll
        # target, a counter-lean). Plans without the keys: untouched. fb_k, fb_kd in rad per rad / rad per (rad/s); sign encodes direction.
        self.fb_row = np.asarray(traj["fb_row"], float) if "fb_row" in traj else None
        self.fb_k = float(traj["fb_k"]) if "fb_k" in traj else 0.0
        self.fb_kd = float(traj["fb_kd"]) if "fb_kd" in traj else 0.0
        self.fb_cap = float(traj["fb_cap"]) if "fb_cap" in traj else 0.2
        self.fb_vec = np.asarray(traj["fb_vec"], float) if "fb_vec" in traj else None      # optional per-joint weights (default: waist roll only)
        self.fb_prev, self.fb_rate = None, 0.0
        # optional soft landing of the legs in the sit-up ("hover", plan keys hover_row0/hover_row1/hover_eps_land): between the two
        # rows the hip pitch is not the plan's but the one that holds the legs' world elevation at what it was at row 0 and then
        # lowers it (smoothstep) to hover_eps_land by row 1, using the pelvis pitch from the IMU. The legs then touch the floor
        # at ~0 speed however fast the torso came up. Files without hover_row0: unchanged.
        self.hover_row0 = int(traj["hover_row0"]) if "hover_row0" in traj else -1
        self.hover_row1 = int(traj["hover_row1"]) if "hover_row1" in traj else -1
        self.hover_land = float(traj["hover_eps_land"]) if "hover_eps_land" in traj else -0.12
        self.hover_eps0 = None
        self.hover_hip_min = float(traj["hover_hip_min"]) if "hover_hip_min" in traj else -9.0      # most flexed hip pitch the hover may command
        self.hover_blend = int(traj["hover_blend"]) if "hover_blend" in traj else 0     # rows after hover_row1 over which the hip returns to the plan
        self.hover_last = None
        # optional roll-term fade by knee angle (plan keys roll_fade_k0 <= roll_fade_k1, rad): the leg-length roll term is scaled by
        # clip((knee_mean - k0)/(k1 - k0), 0, 1): off with straight legs (it limit-cycles there), full in the deep squat
        self.roll_fade = (float(traj["roll_fade_k0"]), float(traj["roll_fade_k1"])) if "roll_fade_k0" in traj else None
        # stillness flag (plan key ready_gyro_rms; also ready_tilt_deg, ready_s): ready = plan done and, for ready_s seconds, gyro rms
        # below ready_gyro_rms and tilt below ready_tilt_deg. Reported in the step result either way (default 0.1 rad/s, 2 deg, 1 s).
        self.ready_gyro = float(traj["ready_gyro_rms"]) if "ready_gyro_rms" in traj else 0.1
        self.ready_tilt = float(traj["ready_tilt_deg"]) if "ready_tilt_deg" in traj else 2.0
        self.ready_n = int(round(float(traj["ready_s"]) / traj["dt"])) if "ready_s" in traj else int(round(1.0 / traj["dt"]))
        self._gyro_hist = []
        self._tilt_hist = []
        # optional progress control in a row window ("pace", plan keys pace_row0/pace_row1, pace_k [1/m], pace_dead [m], pace_rho_min,
        # pace_max_delay [s]): the plan clock runs at rate
        #     rho = clip(1 - pace_k * (e_x - pace_dead), pace_rho_min, 1),   e_x = balancer's forward COM error (m) at this row
        # (COM minus the feet's support centre minus the plan's e_ref). A COM that runs ahead of the feet (the forward jackknife of the
        # lift: sim e_x 0.09-0.3 m, normal 0.02-0.07) slows the plan, holds it, and with rho < 0 plays it backwards (hips down, back to
        # the squat) until the COM is back; rows before pace_row0 are never revisited.
        self.pace_row0 = int(traj["pace_row0"]) if "pace_row0" in traj else -1
        self.pace_row1 = int(traj["pace_row1"]) if "pace_row1" in traj else -1
        self.pace_k = float(traj["pace_k"]) if "pace_k" in traj else 15.0
        self.pace_dead = float(traj["pace_dead"]) if "pace_dead" in traj else 0.06
        self.pace_rho_min = float(traj["pace_rho_min"]) if "pace_rho_min" in traj else -0.5
        self.pace_max_delay = float(traj["pace_max_delay"]) if "pace_max_delay" in traj else 8.0
        # optional stall handling in the same window (keys pace_stall_s, pace_back_row, pace_hold_s, pace_retry_max, pace_tau_max): if the plan
        # clock runs below 0.15 for pace_stall_s, or a hip pitch carries more than pace_tau_max Nm (PD estimate kp*(cmd - q) - kd*dq), the
        # clock jumps back to pace_back_row (the seated pose before the lift), holds there pace_hold_s and tries again, at most
        # pace_retry_max times; after that the clock goes on as before (hold at the e_x equilibrium, abort at pace_max_delay).
        self.pace_stall_s = float(traj["pace_stall_s"]) if "pace_stall_s" in traj else 0.0
        self.pace_back_row = int(traj["pace_back_row"]) if "pace_back_row" in traj else self.pace_row0
        self.pace_hold_s = float(traj["pace_hold_s"]) if "pace_hold_s" in traj else 1.0
        self.pace_retry_max = int(traj["pace_retry_max"]) if "pace_retry_max" in traj else 2
        self.pace_tau_max = float(traj["pace_tau_max"]) if "pace_tau_max" in traj else 1e9
        # optional forward-pitch guard in the pace window (opt-in, plan keys pace_noback_pitch_deg, pace_abort_pitch_deg; both 0 = off):
        # while the trunk is pitched forward (positive, from the IMU) by more than pace_noback_pitch_deg the plan is never rewound and
        # no stall/torque retry jumps back to pace_back_row (dropping the hips towards the seat with the COM over the toes made the
        # real robot fall forward, 2026-12-14): the clock is held at the current row (rho >= 0) and the balancer pulls the COM back.
        # Above pace_abort_pitch_deg the plan aborts at once (damping at low height) instead of after pace_max_delay.
        self.pace_noback_pitch = float(traj["pace_noback_pitch_deg"]) if "pace_noback_pitch_deg" in traj else 0.0
        self.pace_abort_pitch = float(traj["pace_abort_pitch_deg"]) if "pace_abort_pitch_deg" in traj else 0.0
        self._pace_abort = None
        self.pace_retries = 0
        self.pace_hold_until = -1.0
        self._stall = 0.0
        self._tau_ticks = 0
        self.t_off = 0.0
        self.rho = 1.0
        self._t_prev = None
        # optional (plan key retry_restart_row): a plan retry restarts at this row instead of row 0 (a plan = roll + back plan must not
        # roll a robot that lies on its back again: the retry restarts the back part). Default 0 = unchanged.
        self.restart_row = int(traj["retry_restart_row"]) if "retry_restart_row" in traj else 0
        self.t_base = 0.0

    def freeze(self, t):
        """Stop advancing along the plan: hold the current row (balancer still active on stance rows)."""
        if self.freeze_i is None:
            self.freeze_i = min(int(round((t - self.t0 - self.t_off + self.t_base) / self.tr["dt"])), self.tr["T"] - 1)

    def _roll_fb(self, tr, i, quat):
        """29-vector: waist-roll offset from the pelvis roll (atan2(R21, R22)) and its low-passed rate on rows with fb_row > 0."""
        R = quat_to_rot(quat)
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        if self.fb_prev is not None:
            self.fb_rate = 0.6 * self.fb_rate + 0.4 * (roll - self.fb_prev) / tr["dt"]
        self.fb_prev = roll
        d = np.zeros(29)
        w = float(self.fb_row[i])
        if w > 0:
            u = w * float(np.clip(self.fb_k * roll + self.fb_kd * self.fb_rate, -self.fb_cap, self.fb_cap))
            if self.fb_vec is None:
                d[WAIST_ROLL] = u
            else:
                d = u * self.fb_vec
        return d

    def start(self, q_meas, t0):
        self.q0_err = np.asarray(q_meas, float) - self.tr["q_ref"][0]
        self.t0 = t0
        self.t_off = 0.0
        self.t_base = 0.0
        self._t_prev = None
        self._pace_abort = None
        self.prev_cmd = np.asarray(q_meas, float).copy()

    def step(self, t, q, dq, quat, gyro):
        tr = self.tr
        tt = t - self.t0
        dtk = tr["dt"] if self._t_prev is None else max(t - self._t_prev, 0.0)
        self._t_prev = t
        if self.pace_row0 >= 0 and self.freeze_i is None:
            ip = min(max(int(round((tt - self.t_off + self.t_base) / tr["dt"])), 0), tr["T"] - 1)
            if self.pace_row0 <= ip <= self.pace_row1:
                ex = float(self.bal.error(q, quat)[0] - tr["e_ref"][ip][0])
                self.rho = float(np.clip(1.0 - self.pace_k * (ex - self.pace_dead), self.pace_rho_min, 1.0))
                pitch = float(np.degrees(-np.arcsin(np.clip(quat_to_rot(quat)[2, 0], -1.0, 1.0)))) if self.pace_noback_pitch > 0 else 0.0
                fwd = self.pace_noback_pitch > 0 and pitch > self.pace_noback_pitch
                if self.pace_abort_pitch > 0 and pitch > self.pace_abort_pitch:
                    self._pace_abort = f"forward pitch {pitch:.0f} > {self.pace_abort_pitch:.0f} deg in the lift window (row {ip})"
                if fwd:
                    self.rho = max(self.rho, 0.0)          # never play the plan backwards (hips down) while leaning forward
                    self._stall, self._tau_ticks = 0.0, 0
                if t < self.pace_hold_until:
                    self.rho = 0.0
                elif fwd:
                    pass
                elif self.pace_stall_s > 0.0 and self.prev_cmd is not None:
                    tau = tr["kp"][ip][[0, 6]] * (self.prev_cmd[[0, 6]] - np.asarray(q)[[0, 6]]) - tr["kd"][ip][[0, 6]] * np.asarray(dq)[[0, 6]]
                    self._tau_ticks = self._tau_ticks + 1 if float(np.max(np.abs(tau))) > self.pace_tau_max else 0
                    self._stall = self._stall + dtk if self.rho < 0.15 else 0.0
                    if (self._stall > self.pace_stall_s or self._tau_ticks >= 3) and self.pace_retries < self.pace_retry_max:
                        self.pace_retries += 1
                        self._stall, self._tau_ticks = 0.0, 0
                        self.t_off = tt + self.t_base - self.pace_back_row * tr["dt"]
                        self.pace_hold_until = t + self.pace_hold_s
                        self.rho = 0.0
                self.t_off += (1.0 - self.rho) * dtk
                self.t_off = min(self.t_off, tt + self.t_base - min(self.pace_row0, self.pace_back_row) * tr["dt"])   # never before the window's first row
                self.t_off = max(self.t_off, 0.0)
            else:
                self.rho = 1.0
        tte = tt - self.t_off + self.t_base
        i = min(int(round(tte / tr["dt"])), tr["T"] - 1)
        done = tte >= tr["t_end"]
        if (self.retry_row <= i <= self.retry_row + RETRY_WIN and self.freeze_i is None
                and self.retries < self.retry_max):
            # the push did not reach the feet and the robot is back on its seat/back (pelvis x axis pointing up):
            # start the whole plan again from the measured pose (low-energy failure; a forward failure is not retried)
            if quat_to_rot(quat)[2, 0] > self.retry_fwd_z:
                self.retries += 1
                last = self.prev_cmd.copy()
                self.start(q, t)
                if self.restart_row > 0:
                    self.t_base = self.restart_row * tr["dt"]
                    self.q0_err = np.asarray(q, float) - tr["q_ref"][self.restart_row]
                self.prev_cmd = last          # keep rate limiting against the last command actually sent
                self.bad_ticks = 0
                self.bal.prev, self.bal.ev = None, np.zeros(2)
                self.hover_eps0 = self.hover_last = None
                tt, i, done = 0.0, self.restart_row, False
        if self.freeze_i is not None:
            i, done = self.freeze_i, self.freeze_i >= tr["T"] - 1 and done
        tgt = tr["q_ref"][i].copy()
        if tt < START_BLEND_S:
            s = tt / START_BLEND_S
            tgt += (1.0 - (3 * s * s - 2 * s * s * s)) * self.q0_err
        if self.hover_row0 >= 0 and self.hover_row0 <= i <= self.hover_row1:
            if self.hover_eps0 is None:
                self.hover_eps0 = float(np.mean([leg_elevation(q[0], quat), leg_elevation(q[6], quat)]))
            f = min(max((i - self.hover_row0) / max(self.hover_row1 - self.hover_row0, 1), 0.0), 1.0)
            f = 3 * f * f - 2 * f * f * f
            eps = self.hover_eps0 + (self.hover_land - self.hover_eps0) * f
            tgt[0] = tgt[6] = self.hover_last = max(hip_for_elevation(eps, quat), self.hover_hip_min)
        elif self.hover_row0 >= 0 and self.hover_blend > 0 and self.hover_last is not None and self.hover_row1 < i <= self.hover_row1 + self.hover_blend:
            f = (i - self.hover_row1) / self.hover_blend
            f = 3 * f * f - 2 * f * f * f
            tgt[0] = tgt[6] = self.hover_last * (1 - f) + tgt[0] * f
        off = np.zeros(29)
        if self.roll_fade is not None:
            k0, k1 = self.roll_fade
            self.bal.roll_scale = float(np.clip((0.5 * (q[3] + q[9]) - k0) / max(k1 - k0, 1e-6), 0.0, 1.0))
        if tr["bal"][i] > 0 or done:
            off, e = self.bal(q, quat, tr["com_b"][i], tr["e_ref"][i])
        if self.fb_row is not None:
            off = off + self._roll_fb(tr, i, quat)
        tgt = tgt + off
        tgt = np.clip(tgt, LO, HI)
        tgt = np.clip(tgt, self.prev_cmd - MAX_RATE, self.prev_cmd + MAX_RATE)
        track = float(np.max(np.abs(np.asarray(q)[LEGS] - self.prev_cmd[LEGS])))
        self.bad_ticks = self.bad_ticks + 1 if track > TRACK_ERR else 0
        self.prev_cmd = tgt
        R = quat_to_rot(quat)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        abort = None
        if not np.all(np.isfinite(tgt)):
            abort = "non-finite target"
        elif tilt > tr["tilt_lim"][i]:
            abort = f"tilt {tilt:.0f} > {tr['tilt_lim'][i]:.0f} deg in phase {tr['phase_names'][int(tr['phase'][i])]}"
        elif self.bad_ticks >= TRACK_TICKS:
            abort = f"leg tracking error {track:.2f} rad > {TRACK_ERR} for {TRACK_TICKS} ticks"
        elif self._pace_abort:
            abort = self._pace_abort
        elif self.t_off > self.pace_max_delay:
            abort = f"plan delayed {self.t_off:.1f} s by the pitch feedback (limit {self.pace_max_delay:.1f} s)"
        self._gyro_hist = (self._gyro_hist + [float(np.dot(gyro, gyro))])[-self.ready_n:]
        self._tilt_hist = (self._tilt_hist + [tilt])[-self.ready_n:]
        ready = bool(done and len(self._gyro_hist) >= self.ready_n and np.sqrt(np.mean(self._gyro_hist)) < self.ready_gyro
                     and max(self._tilt_hist) < self.ready_tilt)
        phase = "HOLD" if done else tr["phase_names"][int(tr["phase"][i])]
        kp, kd = tr["kp"][i].copy(), tr["kd"][i].copy()
        if self.retries and self.retry_kp_scale is not None and int(tr["phase"][i]) == self.retry_phase:
            sc = self.retry_kp_scale[min(self.retries, len(self.retry_kp_scale)) - 1]
            kp, kd = kp * sc, kd * np.sqrt(sc)
        return {"q": tgt, "kp": kp, "kd": kd, "phase": phase, "done": done, "abort": abort, "tilt": tilt, "row": i,
                "retries": self.retries, "ready": ready, "rho": self.rho, "t_off": self.t_off, "pace_retries": self.pace_retries,
                # opt-in Dex3 finger posture (14 joint angles, rad, row-synchronous with q_ref); None for plans without the key
                "hand_q": (np.asarray(tr["hand_q"][i], float).copy() if "hand_q" in tr else None)}
