"""Per-trial metrics and the JSON result of the pick scenario scripts (pick_plan_sim.py). Pure python (no Isaac, no numpy needed): unit-tested in
tests/onboard/test_pick_trial_metrics.py. The criteria are the audit's test plan (pick_audit/AUDIT.md section 4), all SIM numbers.

Modes
  sweep      step 1  fixed base, one grasp pocket: success = the object is lifted >= lift_min_m and STAYS lifted for hold_s (5 s)
  pickplace  step 2  stand-in pick + lift + place: strict success = skill succeeded, lifted >= lift_min_m, placed within place_tol_m, resting, no fall
  carry      step 3  pick + lift + stand carry_s (20 s) + place: success = strict AND no slip (closure drift < slip_drift_max) AND tilt < tilt_max_deg
"""

from __future__ import annotations

import math

LIFT_MIN_M = 0.05
PLACE_TOL_M = 0.05
REST_TOL_M = 0.02
SLIP_DRIFT_MAX = 0.05
TILT_MAX_DEG = 8.0


class Trial:
    def __init__(self, mode: str, obj_start, hold_s: float = 5.0, place_target_xy=None, lift_min_m: float = LIFT_MIN_M,
                 place_tol_m: float = PLACE_TOL_M, slip_drift_max: float = SLIP_DRIFT_MAX, tilt_max_deg: float = TILT_MAX_DEG):
        if mode not in ("sweep", "pickplace", "carry"):
            raise ValueError("mode: sweep | pickplace | carry")
        self.mode, self.p0, self.hold_s = mode, tuple(float(v) for v in obj_start), hold_s
        self.target, self.lift_min, self.place_tol = place_target_xy, lift_min_m, place_tol_m
        self.slip_max, self.tilt_max_ok = slip_drift_max, tilt_max_deg
        self.lift_max = -9.0
        self.up_since = None
        self.up_longest = 0.0
        self.tilts: list = []
        self.closures: list = []           # (t, closure) while the skill holds (lift / carry / place)
        self.fell = False
        self.slip_events: list = []
        self.release_on = None
        self.phase_log: list = []
        self._last_phase = None

    def update(self, t: float, phase: str, obj_pos, tilt_deg: float, closure: float | None, fell: bool, info: dict | None = None) -> None:
        z_up = float(obj_pos[2]) - self.p0[2]
        if phase in ("lift", "rise", "carry", "place"):
            self.lift_max = max(self.lift_max, z_up)
            if closure is not None and not math.isnan(closure):
                self.closures.append((t, float(closure)))
            if z_up >= self.lift_min:
                self.up_since = self.up_since if self.up_since is not None else t
                self.up_longest = max(self.up_longest, t - self.up_since)
            else:
                self.up_since = None
        if phase != self._last_phase:
            self.phase_log.append({"t": round(t, 2), "phase": phase})
            self._last_phase = phase
        self.tilts.append(float(tilt_deg))
        self.fell = self.fell or bool(fell)
        if info and info.get("request_walk_stop"):
            self.slip_events.append({"t": round(t, 2), "event": info.get("event"), "drift": info.get("drift")})

    def closure_summary(self) -> dict:
        if not self.closures:
            return {"closure_baseline": None, "closure_final": None, "closure_drift_max": None}
        n0 = max(1, min(len(self.closures), 10))
        base = sorted(c for _, c in self.closures[:n0])[n0 // 2]          # median of the first ~0.5 s of holding
        fin = self.closures[-1][1]
        return {"closure_baseline": round(base, 3), "closure_final": round(fin, 3),
                "closure_drift_max": round(max(c - base for _, c in self.closures), 3)}

    def finish(self, status: str, reason: str, obj_end, final_phase: str = "") -> dict:
        end = tuple(float(v) for v in obj_end)
        disp = math.dist(end, self.p0)
        resting = abs(end[2] - self.p0[2]) < REST_TOL_M
        place_err = None if self.target is None else round(math.hypot(end[0] - self.target[0], end[1] - self.target[1]), 3)
        cs = self.closure_summary()
        tilt_max = max(self.tilts) if self.tilts else 0.0
        tilt_mean = sum(self.tilts) / len(self.tilts) if self.tilts else 0.0
        lifted = self.lift_max >= self.lift_min
        placed = place_err is not None and place_err <= self.place_tol
        slipped = (cs["closure_drift_max"] or 0.0) >= self.slip_max or bool(self.slip_events)
        # the object's z at the end relative to the start tells "still in the hand" in sweep mode
        still_up = (end[2] - self.p0[2]) >= self.lift_min
        if self.mode == "sweep":
            ok = lifted and self.up_longest >= self.hold_s and still_up and not self.fell
        elif self.mode == "pickplace":
            ok = status == "succeeded" and lifted and placed and resting and not self.fell
        else:
            ok = (status == "succeeded" and lifted and placed and resting and not self.fell and not slipped and tilt_max < self.tilt_max_ok)
        res = {"mode": self.mode, "success": bool(ok), "failure_reason": "" if ok else self._why(status, reason, lifted, placed, resting, slipped, tilt_max, still_up),
               "skill_status": status, "skill_reason": reason, "final_phase": final_phase,
               "lift_max_m": round(self.lift_max, 3) if self.lift_max > -9 else None, "held_up_s": round(self.up_longest, 2),
               "tilt_max_deg": round(tilt_max, 1), "tilt_mean_deg": round(tilt_mean, 1), **cs,
               "object_displacement_m": round(disp, 3), "object_end": [round(v, 3) for v in end], "place_error_m": place_err,
               "resting": resting, "fell": self.fell, "slip_events": self.slip_events, "phases": self.phase_log}
        return res

    def _why(self, status, reason, lifted, placed, resting, slipped, tilt_max, still_up) -> str:
        if self.fell:
            return "robot fell"
        if status == "failed" and not lifted:
            return f"skill failed before the lift: {reason}"
        if status == "failed":
            return f"skill failed while holding / placing: {reason}"
        if not lifted:
            return "object never lifted" + ("" if status == "succeeded" else f" (status {status}: {reason})")
        if self.mode == "sweep":
            return "object lifted but not held for the required time" if not still_up or self.up_longest < self.hold_s else "unknown"
        if not placed:
            return "object not within the place tolerance"
        if not resting:
            return "object not resting at its start height"
        if slipped:
            return "grip slipped during the carry"
        if tilt_max >= self.tilt_max_ok:
            return f"pelvis tilt {tilt_max:.1f} deg during the trial"
        return f"skill status {status}: {reason}" if status != "succeeded" else "unknown"
