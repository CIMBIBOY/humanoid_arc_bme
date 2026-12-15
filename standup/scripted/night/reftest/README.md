# reftest: hand collision reference test (Isaac Sim only)

Question it answers: given a G1 joint trajectory, does a Dex3 hand touch or come too close to (a) the hips/thighs/pelvis, (b) the other hand,
(c) torso, legs, the other arm and the own upper arm, (d) the floor?  Hard requirements: hand-hip and hand-hand must never touch.

## Run (one Isaac instance, ~1-2 min incl. start-up)
    taskset -c 16-21 standup/scripted/night/pipeline/py.sh standup/scripted/night/reftest/reftest.py \
        --log standup/robot_logs/2026-12-14/getup_run_20261214_195728.npz --plan-name getup_back_i2 [--out X.json]
Inputs (exactly one): `--log` runner log (labels: ramp / plan phases situp,tuck,squat,rise,stand / hold / sonic = after the swap; give `--plan-name`
to split the POLICY phase), `--plan` plan npz (add `--root-log LOG` for root orientation, else joint-space only and the floor is n/a),
`--clip` Isaac clip npz (root pose + all 43 joints incl. fingers), `--synth hip|hands|none` (synthetic controls).
Options: `--contact-mm 5`, `--near-mm 20`, `--stride N`, `--use q|q_cmd`, `--selftest`, `--rebuild-hulls`.
Output: table on stdout, JSON (default `results/reftest_<input>.json`: per-tick min distance per category and side, worst pair, per-phase summary).
Exit code: 0 = pass, 1 = any tick with hand-hip or hand-hand distance < contact-mm, 2 = error.

## Method
Per tick the root pose (log quat + `height` as pelvis z, or the clip's root) and joints are SET in the Isaac articulation (gravity off, self-collision off,
drive targets = positions, velocities 0, USD joint limits opened so poses are never clamped), one physics step, then the PhysX link transforms are read
(Isaac's own FK; checked against the USD at q=0: 3.5e-5 m, joint read-back 1e-8 rad).  Collision geometry = the USD colliders of the G1 asset plus
`isaac_common/colliders.py` (hip/arm/waist/ankle meshes the asset lacks): 53 hulls on 46 bodies.  Each collider's convex hull is posed with the link
transform and the exact separation is computed with GJK (`convex.py`, tested in `test_convex.py`).  Overlap is reported as a negative distance
(upper bound of the penetration depth by SAT over facet normals).  PhysX contact reports are deliberately not used (robot-robot contacts do not appear in them).
Hand = palm, 7 finger links, wrist_yaw (each side).  Categories: hip = hip pitch/roll/yaw (both legs) + pelvis; hand = the other hand; torso = torso+head,
waist; legs = knees, ankles, feet; arm = other arm + own shoulder/elbow; floor = lowest hand-hull vertex above the lowest point of the whole robot (0 = the hand is a support)
(`floor`), and above z=0 with the log's pelvis height (`floor_pelvis_height`, JSON only).  For the worst tick of each phase the table also gives the distance
between the raw collider-mesh point clouds of that pair (a check how much of a hull overlap is hull slack).

## Caveats (read before trusting a number)
* Fingers are not in the runner logs: the Dex3 default pose (open) is used.  Clips carry their fingers.
* Convex hulls fill concavities (PhysX's own `convexHull` approximation does too, up to 64 vertices), so distances are conservative; compare the raw-mesh figure.
* Root orientation comes from the IMU quaternion, root height from the runner's `height` estimate; floor distance uses the lowest body point as the floor.
* Plan rows are aligned to log ticks 1:1 from the first POLICY tick (plan 920 rows, log 921 POLICY ticks); the mean |q_cmd - q_ref| of that alignment is in the JSON.
* After the SONIC swap the log still carries measured joints (SONIC drives them); the SONIC phase is evaluated from them.

## Results (2026-12-14, JSON in results/; distances = hull mm, negative = overlap; ct = ticks < 5 mm)
| input | hand-hip min (ct) | hand-hand min (ct) | verdict |
|---|---|---|---|
| log 12-14 (i2 + SONIC) | -50.6 (513): tuck -3.6 (14), rise 4.1 (7), after swap -50.6 (492) | 56.4 (0) | FAIL |
| log 12-11 (candA9 + SONIC) | -46.5 (640): ramp/situp/tuck/rise/stand contacts, after swap (485) | 41.3 (0) | FAIL |
| plan i2 (joint space only) | 19.3 (0) | 56.2 (0) | PASS |
| clip front_isaac_plane_stood | -73.7 (8) | -40.6 (27) | FAIL |
| clip front_isaac_scene_fail | 40.4 (0) | -53.0 (47) | FAIL |
| synth hip / hands (positive controls) | -43.7 (54) / 192 | 69 / -27.5 (67) | FAIL (expected), exit 1 |
| synth none (standing default, negative control) | 192 | 69 | PASS, exit 0 |
After-swap contact is the right/left Dex3 thumb_2 at its DEFAULT finger pose against the hip_roll link (raw-mesh surfaces ~0.3-2 mm apart): the real finger pose there is unknown.
