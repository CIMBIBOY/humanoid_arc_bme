# Safety layer review: what can stop or disarm the robot mid-walk (2026-11-30)

Status: FIRST PASS by reading `runner.py`, `pose_gate.py`, `runner_config.py`, `operator.py` (Supervisor.check), `operator_runtime.py` (`_runtime_fault`, `_tick`). NOT yet reviewed: `obstacle_stage.py` (676 lines), the sink's walk-hold logic in `groot_controller.py`. No safety default was changed. Changes below are PROPOSALS: each needs the user's approval and a Sonnet review before it goes near the robot.

## How a stop works today
`runner.tick`: every reason except `speed_capped` is "hard": the command becomes ZERO in that tick, the stop is held `hold_ticks` (3 ticks = 0.15 s at 20 Hz) after the cause clears, and the base command is zero (`obstacle_stop` alone may still turn in place). The controller sink turns zero into a planner IDLE message. There is no ramp: a walking robot goes from 0.3 m/s to IDLE in one tick. (Measured on the bare floor, gS1: a straight walk stopped this way is clean, tilt <= 3.3 deg; a robot that is already stumbling or turning is a different case.)

## Triggers (hard reasons in `runner.py`) and the real-robot risk
| Trigger | Condition (default) | Real-robot risk | Proposal |
|---|---|---|---|
| `pose_jump` | pelvis yaw change > 0.3 rad + 1.5 rad/s * dt, or position > 0.3 m + 1.0 m/s * dt between accepted poses | The gate cannot tell a LIO failure from the robot's own stumble. In sim: 11 mid-walk onsets in 79 trials, 4 of them in the 14 trials that tilted >= 25 deg; 10 of the 14 falls had no safety stop before the tilt rose. So it is a symptom more often than a cause. | Keep the check; log it; decide after the first robot data |
| `pose_stale` / `none` | pose older than 0.5 s | DLIO dropout under load; a stop mid-stride | grace period before stopping (see below) |
| `pose_variance_too_high` | sigma > 0.3 m / 0.3 rad | LIO degradation (open space, few features) | keep, log |
| `depth_stale`, `no_*_depth`, `bad_depth` | depth frame older than 0.3 s | camera/USB hiccup | grace period |
| `lidar_stale`, `lidar_near_unobserved` | lidar older than 0.3 s | lidar at 10 Hz: one delayed frame is enough | grace period |
| `costmap_unhealthy`, `ground_not_ok` | ground check fails (1 tick to fail, 1 to recover) | a single bad frame stops and restarts the walk: stop-and-go | require 2-3 ticks to fail |
| `obstacle_stop` | stop distance table | the intended stop; stopping distance 6-20 cm from 0.3 m/s | keep immediate |
| `bad_stamp` | tick stamp not increasing or a forward jump > 1.0 s | LATCHED until `reset()`: one 1 s scheduler stall (GC, load) stops the robot for good | allow recovery after N good ticks, log it |
| `scheduler_failed`, `exception:*` | any stage exception | fail-closed by design | keep |

## Supervisor / runtime disarms (`operator.py`, `operator_runtime.py`)
| Trigger | Condition | Risk | Proposal |
|---|---|---|---|
| `tilt_limit` | ONE sample of pelvis tilt > 20 deg (shipped) | a single IMU spike disarms; no debounce. Walking tilt p99 is about 7 deg (gT1/gK/gS), so the margin is large, but a spike during a footstep is not excluded | debounce 3 samples (60 ms) |
| `deadman_timeout` | heartbeat age > timeout | network drop while walking; the old default disarms | `deadman_action: inhibit` already exists: use it for autonomy |
| `link_lost`, `state_stale` | LowState older than limits | DDS hiccup | keep |
| `runtime_fault: motor_error` | ANY motor error bit (the meaning of the bits is UNKNOWN, comment in code) | a spurious bit stops the run | check the bit meanings on the robot before relying on it |
| `motor_temp`, `lowstate_tick_frozen`, `disk_low` | thresholds | disk_low in the middle of a walk: unlikely but a hard disarm | warn first, disarm only when standing |
| `controller_fault` | sink fault (facing lead saturated 1 s, frame errors) | a wrong frame disarms | keep |

## Proposals in order of value
1. Measure first: every robot run logs `runner._reason_counts` and the supervisor events; read them after the first session before changing any default.
2. A short GRACE for the sensor-age triggers (pose/depth/lidar stale): keep the last command for at most 0.3-0.5 s (0.1-0.15 m at 0.3 m/s, inside the stop-distance budget) before the hard stop. Not for `obstacle_stop`.
3. Debounce `tilt_limit` over 3 samples.
4. Unlatch `bad_stamp` after N good ticks.
5. Sim-only experiment (not a default): expose `max_jump_yaw` / `max_jump_m` as runner config keys and loosen them in sim to see whether the mid-stride stop worsens stumbles.

## Evidence from sim (Isaac experiment log): p84/p85 20 Hz logs
Trial p85 #1: tilt began rising at 1.7 s; `pose_jump` stop at 2.05 s (command 0.294 -> 0 in one tick, yaw rate spike 4.15 rad/s); walk restarted at 2.3 s; fall at 3.1 s.
