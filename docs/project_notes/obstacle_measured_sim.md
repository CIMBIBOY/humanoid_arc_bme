# Obstacle-guard numbers measured in Isaac (SONIC deploy, sim G1, SONIC default arm pose) - 2026-11-28

**These are ISAAC numbers** (rigid contacts, sim arm pose, flat floor, one deploy boot, small N). They are NOT validated on the real robot: confirm on the gantry on Monday.
No shipped default was edited. Logs: gates/p5_b.json (braking, N=5/speed, 0 guard pauses), gates/p5_a1.json (turns, first pass, nominal D), gates/p5_a2.json (turns, D_actual recorded, 0 pauses), p5/swept_radius.py (URDF kinematics cross-check). Harness: scripts/isaac/p5_sim.py (adapted from sonic_gait_test.py: planner messages straight to the real deploy, physics only). Source hashes are in each JSON ("tree").

## B. Braking from steady speed (pelvis travel after the stop command until MA speed < 0.03 m/s for 0.5 s; N=5, 0 falls)

| cmd | achieved steady (median) | IDLE: travel median / worst | IDLE: time median / worst | guard-style (ramp 4.5 m/s^2, IDLE below 0.3): travel median / worst | time median / worst |
|---|---|---|---|---|---|
| 0.3 m/s | 0.27 | 0.076 / 0.151 m | 1.20 / 1.65 s | 0.098 / 0.162 m | 1.65 / 1.75 s |
| 0.4 m/s | 0.36 | 0.138 / 0.151 m | 1.45 / 1.65 s | 0.144 / 0.196 m | 1.35 / 1.55 s |
| 0.5 m/s | 0.46 | 0.146 / 0.269 m | 1.65 / 1.95 s | 0.192 / 0.337 m | 1.60 / 1.80 s |

(The earlier gait test's IDLE medians 0.084 / 0.131 / 0.187 m are the same order. Achieved speed is 85-92 % of the command: SONIC slow-walk under-delivers. Walk-start tilt trips are not in this table: none occurred in these 30 runs.)

## A. Turn-in-place swing against a tall wall (wall plane, z 0-1.6 m, 3 m wide; turns 90 / 180 deg at 0.25 / 0.5 rad/s, both directions; wall straight ahead = "front", wall on the robot's right = "side")

p5_a2: 144 runs requested, N=1 per cell (not 3: the full grid already took 35 min of Kit time), 22 rejected because the robot fell/was displaced before the turn (placed too close), 122 valid, 0 falls during a turn. Distances below are the ACTUAL pelvis-axis-to-wall distance measured after the 2.5 s settle (the robot drifts 0.07 m away to 0.24 m toward the wall in that settle, so the nominal placement distance is not usable).

| case | zero contact (any link) for every run with D_actual >= | + 0.05 m margin |
|---|---|---|
| front wall, turn left (+) | 0.40 m | 0.45 m |
| front wall, turn right (-) | 0.38 m | 0.43 m |
| side wall, turn away from it (left, +) | 0.45 m | 0.50 m |
| side wall, turn toward it (right, -) | 0.45 m | 0.50 m |

* Toward and away do NOT differ (0.45 vs 0.45): a turn in place sweeps a circle; the difference is the pelvis drift while turning (median 0.085 m, max 0.23 m over all turns), which is why the side/180 deg cases need ~0.05 m more than front/90 deg.
* Largest contact distance by case: front 90: 0.39; front 180 0.25/0.5: 0.33/0.39; side 90: 0.42 (0.25) / 0.33 (0.5); side 180: 0.45 / 0.42.
* Largest-radius link: the HANDS (palm, middle/index finger links, wrist_yaw); with feet (ankle_roll) next at the smallest D. Reach past the pelvis axis toward the wall (incl. drift): fingers 0.39, wrist/forearm 0.38, hand palm 0.38, elbow 0.37, shoulder 0.36, torso/pelvis 0.17.
* URDF cross-check (SONIC default arm angles, link origins by forward kinematics + stated hand extents): swept radius of the finger links 0.33 m from the axis at the origin, 0.49 m with a 0.16 m finger+hand extent; max forward reach 0.39 m, max lateral reach 0.41 m. The measured contact radius (0.45) lies inside that range.
* Lidar offset from the body axis: Mid-360 at pelvis (-0.004, 0, +0.460) m (essentially ON the axis, 0.46 m above the pelvis); the D435 sits 0.054 m ahead of the axis. So a lidar reading is a distance from the axis within 1 cm; a camera reading is 5 cm short of the axis distance.

## C. What the numbers say

d_stop(v) = brake_worst(v) + reaction_s * v + margin, with reaction_s 0.4 s, margin 0.15 m, brake_worst = worst of IDLE and the guard-style ramp stop (0.162 / 0.196 / 0.337 m):

| v | brake worst | + 0.4 v | + 0.15 | d_stop (reading, from the axis) | current ramp rule: reading at which v is no longer allowed (sqrt(2*0.3*(d-0.5)) = v) | difference |
|---|---|---|---|---|---|---|
| 0.3 | 0.162 | 0.12 | 0.15 | **0.43 m** | 0.65 m | ramp rule is 0.22 m more conservative |
| 0.4 | 0.196 | 0.16 | 0.15 | **0.51 m** | 0.77 m | 0.26 m |
| 0.5 | 0.337 | 0.20 | 0.15 | **0.69 m** | 0.92 m | 0.23 m |

* Current ramp rule (a_stop 0.3, d_margin 0.5): at 0.3 m/s (SONIC walks below 0.3 as IDLE) the robot is stopped at a reading of 0.65 m and then travels about 0.1-0.16 m, i.e. ends ~0.5 m from the obstacle: about 0.1 m more than the measured need (0.43 m needed incl. margin). The 0.5 m `d_margin` is therefore generous by ~0.2 m at all three speeds in Isaac; the stopdist mode with the table above would let the robot approach 0.2 m closer. The worst cases (0.337 m at 0.5 m/s, 3 of 5 runs above 0.19 m) are why 0.5 m/s needs 0.69 m.
* `turn_clearance_m` 0.45: measured need 0.40-0.45 m (any link, pelvis axis to wall) + 0.05 m margin = 0.45-0.50 m. 0.45 is therefore **about right** for front/side turns but leaves no margin for 180 deg side turns with drift; it is NOT unnecessary and not too large. A turn AWAY from the nearer sector needs the same distance geometrically (no gain), so `turn_clearance_away_m` can stay None (= 0.45) unless the real robot shows less drift.
* The other "0.30" in the stage (walk_min_mps / the dead band) is SONIC's own floor and is unrelated to these distances; nothing measured suggests changing it.

## Ready-to-use block (values are Isaac-measured; do not ship before the real-robot check)

```yaml
obstacle_stage:
  mode: stopdist
  stop_table: [[0.30, 0.162], [0.40, 0.196], [0.50, 0.337]]   # worst measured stop travel (m), Isaac N=5; the shipped table has IDLE medians 0.084/0.131/0.187
  reaction_s: 0.4
  stop_margin_m: 0.15
  turn_clearance_m: 0.50          # measured 0.40-0.45 + 0.05 margin (0.45 keeps zero margin for 180 deg side turns with pelvis drift)
  turn_clearance_away_m: null     # toward/away not different geometrically
  walk_min_mps: 0.3
```
Caveats: N=5 per speed for braking and N=1 per cell for the wall turns; one deploy boot; flat floor; rigid contacts (a real wall/person is softer but the real hand is also not rigid-free); the hand extent of the real Dex3 is not checked against the sim collision hulls; the sim arm pose is the deploy default with no upper-body command.
