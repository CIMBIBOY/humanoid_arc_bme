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
    st = np.asarray(tr["bal"]) > 0
    if int(tr.get("retry_max", 0)) > 0:   # rows up to the end of the retry window are allowed to have no tilt limit
        st[:int(tr["retry_row"]) + RETRY_WIN + 1] = False
    if need_envelope and (not st.any() or float(np.max(np.asarray(tr["tilt_lim"])[st])) >= 179):
        p.append("no tilt envelope on the stance rows (bal > 0): build it with envelope.py")
    return p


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

    def freeze(self, t):
        """Stop advancing along the plan: hold the current row (balancer still active on stance rows)."""
        if self.freeze_i is None:
            self.freeze_i = min(int(round((t - self.t0) / self.tr["dt"])), self.tr["T"] - 1)

    def start(self, q_meas, t0):
        self.q0_err = np.asarray(q_meas, float) - self.tr["q_ref"][0]
        self.t0 = t0
        self.prev_cmd = np.asarray(q_meas, float).copy()

    def step(self, t, q, dq, quat, gyro):
        tr = self.tr
        tt = t - self.t0
        i = min(int(round(tt / tr["dt"])), tr["T"] - 1)
        done = tt >= tr["t_end"]
        if (self.retry_row <= i <= self.retry_row + RETRY_WIN and self.freeze_i is None
                and self.retries < self.retry_max):
            # the push did not reach the feet and the robot is back on its seat/back (pelvis x axis pointing up):
            # start the whole plan again from the measured pose (low-energy failure; a forward failure is not retried)
            if quat_to_rot(quat)[2, 0] > self.retry_fwd_z:
                self.retries += 1
                last = self.prev_cmd.copy()
                self.start(q, t)
                self.prev_cmd = last          # keep rate limiting against the last command actually sent
                self.bad_ticks = 0
                self.bal.prev, self.bal.ev = None, np.zeros(2)
                tt, i, done = 0.0, 0, False
        if self.freeze_i is not None:
            i, done = self.freeze_i, self.freeze_i >= tr["T"] - 1 and done
        tgt = tr["q_ref"][i].copy()
        if tt < START_BLEND_S:
            s = tt / START_BLEND_S
            tgt += (1.0 - (3 * s * s - 2 * s * s * s)) * self.q0_err
        off = np.zeros(29)
        if tr["bal"][i] > 0 or done:
            off, e = self.bal(q, quat, tr["com_b"][i], tr["e_ref"][i])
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
        phase = "HOLD" if done else tr["phase_names"][int(tr["phase"][i])]
        kp, kd = tr["kp"][i].copy(), tr["kd"][i].copy()
        if self.retries and self.retry_kp_scale is not None and int(tr["phase"][i]) == self.retry_phase:
            sc = self.retry_kp_scale[min(self.retries, len(self.retry_kp_scale)) - 1]
            kp, kd = kp * sc, kd * np.sqrt(sc)
        return {"q": tgt, "kp": kp, "kd": kd, "phase": phase, "done": done, "abort": abort, "tilt": tilt, "row": i,
                "retries": self.retries}
