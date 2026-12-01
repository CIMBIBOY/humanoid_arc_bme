# Route follower: specification (draft, 2026-11-30)

Status: DRAFT. Numbers marked (TBD) are filled from the SONIC test `sonic_gait_test.py --exps K` (gK1.json), not guessed.

## Purpose
Walk the robot along a given smooth route (list of points, rounded corners) to its end and stop there. The route comes from the planner (`navmap`); the follower never invents a path and never steers around obstacles on its own (the obstacle stage only stops).

## Interface to SONIC (verified in docs/source/tutorials/gamepad.md and references/planner_onnx.md)
- Planner message every tick: `mode`, `movement` (unit direction, world/deploy heading frame), `facing` (unit direction), `speed` (m/s).
- SONIC follows both with a critically damped spring: the gamepad rotates the facing continuously (right stick, +-0.02 rad per frame) and sets the movement direction with the left stick. A smooth path is a smoothly rotating movement direction and facing at constant speed.
- Our sink (`groot_controller.py`) integrates the follower's `wz` into the facing target and rotates the body velocity into a movement direction.

## Follower behaviour (what it must do)
1. **Align first.** If the heading error to the route start direction is above `align_rad` (TBD), turn in place at the allowed rate, then walk. No long saturated crab-walk at the start.
2. **Constant speed** `v_cruise` (0.3 m/s unless the SONIC test shows 0.25 tracks as well), reduced only where the SONIC test shows a slower speed tracks a curve better.
3. **Track the route:** movement direction = direction to a carrot point `L` metres ahead on the route; facing = movement direction, slewed at most `facing_rate_max` (TBD, from the test); no heading bias, no avoidance steering.
4. **Cross-track error** is corrected through the carrot (a proportional pull), never by redrawing the route from the drifted pose. A route change (replan) joins the old route a few metres ahead.
5. **Stop** at the end of the route with the IDLE brake (unchanged).
6. **Every deviation has a logged reason:** `why` string per tick (align / track / slowed for curve / saturated).

## Acceptance numbers (measured in sim; to be filled)
| Test | Metric | Must be |
|---|---|---|
| Straight, 3 m | cross-track RMS / max | TBD / TBD |
| Circle R = 1.0 m (v 0.3, w 0.3) | fitted radius error, tilt max | TBD |
| S-curve | RMS deviation from the ideal path | TBD |
| c1 plain (10 trials) | goal reached, tilt trips | >= p63 (5/10 reached, 2 tilt trips) |
| c8 box (10 trials) | goal reached | TBD |

## Out of scope for the follower
Obstacle detection, planning, evidence layer, the obstacle stage, localisation. The follower's only inputs are the pose and the route.
