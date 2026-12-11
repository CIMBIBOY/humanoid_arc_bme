"""THE definition of "get-up finished" = the hand-over gate. One source for the robot-side runner (getup_runner.py), the Isaac
harness (handover/handover_common.py), the MuJoCo tools (bc/rollout.py, handover/gate_analyse.py) and the docs
(handover/PROTOCOL.md section 2, runner/ROBOT_TEST_PLAN.md: the tables between the `gate-table` markers are generated from here;
`python gate_spec.py --update-docs` rewrites them, tests/test_gate_spec.py fails when they differ).

Pure python + numpy, no robot libraries (it runs on the Jetson).

What every value means and why it has that value (evidence: handover/PROTOCOL.md section 2, handover/SWITCH_REVIEW.md, and
`handover/gate_stats.py` + `handover/gate_analyse.py`, MuJoCo, scripted get-up v9, N = 200 randomised episodes, 184 reached the gate):

  tilt, gyro, height, hold   unchanged from PROTOCOL.md section 2 (Isaac measurements hf2/hf5).
  dq                         the largest joint speed after an EMA (alpha 0.2 per 50 Hz gate tick, time constant about 0.09 s) of
                             |dq|, legs + waist (motors 0-14) and arms (15-28) separately. RAW |dq| is NOT the definition: on a
                             pinned, still robot the raw encoder speed jitters 0.1-0.38 rad/s and a raw limit of 0.25 never passed.
                             The gate must therefore be evaluated once per 50 Hz tick (the runner's tick); bc/rollout.py's old
                             `gate_task` (raw, 0.25 rad/s) was a stricter, different thing and is informational only.
  leg / waist / arm angle    largest distance of the joint group from SONIC's default angles. The deploy's ramp moves EVERY joint
                             from the captured angle to the default in `ramp_s` (>= 0.5 s), so a joint that is `err` away is moved at
                             err / ramp_s. The tolerance is the distance at which that ramp speed equals the speed the gate already
                             allows a joint to have: tol = dq limit x ramp_s_min = 0.3 x 0.5 = 0.15 rad (legs, waist), 0.6 x 0.5 =
                             0.30 rad (arms). The legs' 0.15 rad of PROTOCOL.md is exactly this rule; now it is applied to all
                             joints. MuJoCo v9, 184 gate-reaching episodes: largest deviation at the gate legs 0.052, waist 0.018,
                             arms 0.058 rad, so no good get-up is refused (margin 3x, 8x, 5x). The deploy's own limit is 1.0 rad on
                             every joint (patch v3 `worst_err > 1.0`): a last-resort refusal, not the gate.
  silence_s                  0.08 s of silence from the runner's LAST command to SONIC's first rt/lowcmd, then the runner takes back
                             over. PROTOCOL.md used to say "gate + 0.1 s": measured from the touch, 0.1 s is 0.12 s of silence for the
                             motors, longer than the 0.1 s the simulator holds a last command before going passive (the G1's
                             behaviour is unverified), so the runner's value, 0.08 s from the last command = 0.06 s after the touch,
                             is the correct one. SONIC's own worst case from the touch is about 29 ms (test_switch_invariants).
"""
from __future__ import annotations

import dataclasses
import math
import re
import sys
from pathlib import Path

import numpy as np

# SONIC deploy default pose (policy_parameters.hpp default_angles), motor order. The one copy; every other module imports it.
SONIC_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                          0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], dtype=float)
LEGS = slice(0, 12)
WAIST = slice(12, 15)
ARMS = slice(15, 29)
LEGS_WAIST = slice(0, 15)

RAMP_S_MIN = 0.5            # the deploy's standing-start INIT ramp is 0.5 .. 3 s (patch v3 validates 0.5 <= ramp <= 3)
GATE_TICK_S = 0.02          # the gate is evaluated at 50 Hz (the EMA factor below is per tick)


@dataclasses.dataclass(frozen=True)
class GateSpec:
    tilt_deg: float = 3.0
    gyro_rad_s: float = 0.25
    dq_legs_rad_s: float = 0.3      # legs + waist
    dq_arms_rad_s: float = 0.6
    dq_lowpass: float = 0.2         # EMA factor per 50 Hz tick
    height_m: float = 0.70
    leg_err_rad: float = 0.15       # = dq_legs_rad_s * RAMP_S_MIN
    waist_err_rad: float = 0.15     # = dq_legs_rad_s * RAMP_S_MIN
    arm_err_rad: float = 0.30       # = dq_arms_rad_s * RAMP_S_MIN
    hold_s: float = 0.5


@dataclasses.dataclass(frozen=True)
class HandoverSpec:
    sonic_wait_s: float = 0.08      # silence limit from the runner's LAST command (see the module doc)
    post_log_s: float = 10.0        # watch / log after the release (PROTOCOL section 4: 0-10 s)


GATE = GateSpec()
HANDOVER = HandoverSpec()


def lowpass(dq_f, dq, alpha: float):
    dq = np.asarray(dq, float)
    return dq.copy() if dq_f is None else dq_f + alpha * (dq - dq_f)


def gate_values(dq_f, q, gyro, tilt: float, height: float) -> dict:
    """The measured quantities of the gate (dq_f = the low-passed joint speeds, see `lowpass`)."""
    q = np.asarray(q, float)
    dev = np.abs(q - SONIC_DEFAULT)
    return {"tilt": float(tilt), "gyro": float(np.linalg.norm(gyro)), "dq_legs": float(np.max(np.abs(dq_f[LEGS_WAIST]))),
            "dq_arms": float(np.max(np.abs(dq_f[ARMS]))), "height": float(height), "leg_err": float(dev[LEGS].max()),
            "waist_err": float(dev[WAIST].max()), "arm_err": float(dev[ARMS].max())}


def gate_good(spec, v: dict) -> bool:
    """True when every value is inside its limit. NaN is never good."""
    return bool(v["tilt"] <= spec.tilt_deg and v["gyro"] <= spec.gyro_rad_s and v["dq_legs"] <= spec.dq_legs_rad_s
                and v["dq_arms"] <= spec.dq_arms_rad_s and v["height"] >= spec.height_m and v["leg_err"] <= spec.leg_err_rad
                and v["waist_err"] <= spec.waist_err_rad and v["arm_err"] <= spec.arm_err_rad)


def blocking(spec, v: dict) -> list[str]:
    """Which values block the gate (for the operator): 'name value'."""
    lims = (("tilt", spec.tilt_deg, 1), ("gyro", spec.gyro_rad_s, 1), ("dq_legs", spec.dq_legs_rad_s, 1),
            ("dq_arms", spec.dq_arms_rad_s, 1), ("height", spec.height_m, 0), ("leg_err", spec.leg_err_rad, 1),
            ("waist_err", spec.waist_err_rad, 1), ("arm_err", spec.arm_err_rad, 1))
    return [f"{k} {v[k]:.3f}" for k, lim, up in lims if k in v and not ((v[k] <= lim) if up else (v[k] >= lim))]


# ---------------------------------------------------------------------------------------------------------------- the docs table
def markdown_table(spec: GateSpec = GATE, hand: HandoverSpec = HANDOVER) -> str:
    rows = [
        ("IMU tilt (pelvis z axis from vertical)", f"<= {spec.tilt_deg:g} deg",
         "measured, patched deploy, forward lean at the hand-over: 3 deg 4/4 survive; 4.5 deg swings to 22-28 deg; 6 deg 0/3 (hf2, hf5)"),
        ("gyro norm", f"<= {spec.gyro_rad_s:g} rad/s", "the robot is not swinging"),
        ("largest joint speed, EMA {:g} per 50 Hz tick (about 0.09 s), legs + waist".format(spec.dq_lowpass),
         f"<= {spec.dq_legs_rad_s:g} rad/s",
         "measured with the patched deploy, all joints moving at the hand-over: 0.2 rad/s 4/4, 0.6 rad/s 3/3 (hf2, hf5). Raw (unfiltered) "
         "|dq| is not the definition: a still, pinned robot shows 0.1-0.38 rad/s of encoder jitter and a raw 0.25 never passed"),
        ("largest joint speed, the same EMA, arms", f"<= {spec.dq_arms_rad_s:g} rad/s", "as above"),
        ("pelvis height from FK (joint angles + IMU, feet assumed flat; `getup_runner.estimate_height`)", f">= {spec.height_m:.2f} m",
         "SONIC's default angles read 0.757 m, knees +0.1 rad 0.746 m, all joints zero 0.792 m. Within 7 mm below the MuJoCo collision geometry's "
         "true height for legs within +-0.15 rad (the old harness FK read up to 39 mm too low)"),
        ("largest leg joint distance from SONIC's default angles", f"<= {spec.leg_err_rad:g} rad",
         f"= dq limit x ramp {RAMP_S_MIN:g} s: the deploy's ramp moves a joint this far away no faster than the gate lets it move already"),
        ("largest waist joint distance from SONIC's default angles", f"<= {spec.waist_err_rad:g} rad", "same rule (legs + waist dq limit)"),
        ("largest arm joint distance from SONIC's default angles", f"<= {spec.arm_err_rad:g} rad",
         f"same rule (arm dq limit {spec.dq_arms_rad_s:g} x {RAMP_S_MIN:g} s). MuJoCo v9, 184 gate-reaching episodes: arms at most 0.058 rad, "
         "waist 0.018, legs 0.052"),
        ("all of the above held continuously for", f"{spec.hold_s:g} s", "then the next 50 Hz tick opens the gate"),
        ("silence limit after the touch", f"{hand.sonic_wait_s * 1e3:.0f} ms after the runner's LAST command (= 60 ms after the touch)",
         "if the deploy has not written by then the runner takes back over; the simulator's motors go passive 0.1 s after the last command"),
    ]
    out = ["| signal | limit | why |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(out)


BEGIN, END = "<!-- gate-table:begin (generated by runner/gate_spec.py --update-docs; do not edit) -->", "<!-- gate-table:end -->"
DOCS = ("handover/PROTOCOL.md", "runner/ROBOT_TEST_PLAN.md")


def docs_block(path: Path) -> str | None:
    txt = path.read_text()
    m = re.search(re.escape(BEGIN) + r"\n(.*?)\n" + re.escape(END), txt, re.S)
    return m.group(1) if m else None


def update_docs(standup_dir: Path) -> list[str]:
    done = []
    for rel in DOCS:
        p = standup_dir / rel
        txt = p.read_text()
        new = BEGIN + "\n" + markdown_table() + "\n" + END
        if BEGIN in txt:
            txt2 = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _m: new, txt, flags=re.S)
        else:
            continue
        if txt2 != txt:
            p.write_text(txt2)
            done.append(rel)
    return done


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    if "--update-docs" in sys.argv:
        print("updated:", update_docs(here))
    else:
        print(markdown_table())
