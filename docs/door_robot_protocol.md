# Door opening on the real G1: staged test protocol

Code: `humanoid_arc_bme/onboard/skills/door.py` (skill), `door_task.py` (door description, geometry, clearance model),
`door_runner.py` (handle from depth, task file, live dry run), `door_dryrun.py` (preflight + offline dry run), `door_sim.py`
(kinematic stand-in). Configuration: `config/door_task.yaml` (per door, set by the operator), `config/door_skill.yaml`
(skill parameters), `config/autonomy.yaml` section `door:`.

**Status: nothing in this skill has run on hardware.** It was ported from the Isaac/SONIC door script (removed in the 2026-12 cleanup) and
tested only against a kinematic stand-in (no forces, no balance, no slip). Read "Not verified" below before the first stage.

## The four former blockers: what is relaxed, how it is scoped, how to roll it back

All relaxations are OFF by default. They exist only for ONE door task that the operator confirmed with them, and are bound to it by a
skill permit (`onboard/api/skill_permit.py`): per task id, expiring (`permit_ttl_s`, 240 s from the Confirm), revoked for good by STOP,
disarm, a fault, an input-mode change or the task's end, never re-granted for the same task, capped by hard ceilings in code
(vx 0.5, vy 0.3, wz 0.5 m/s; reverse <= 0.35 m/s and <= 3 m). HOLD (hold-to-run) and the deadman gate motion exactly as before; STOP
always wins. Every grant / refusal / revoke / rear-budget use is a run-log event (`skill_permit_*`, `obstacle_permit`) and a line in the
door log; the runner logs `skill_exemption` / `skill_exempt` events.

How the operator turns them on (per task): `POST /api/command {"text": "pull the door open, rear clear 2 meters"}` returns the list
`relaxations` (what will be relaxed) and `confirm_with`; only `POST /api/confirm {"id": ..., "accept_relaxations": true}` enables them.
A plain Confirm runs the task with the global limits (it then refuses: below SONIC's minimum walk / reverse needed).

| # | Former blocker | What changed (only while the permit is active) | Proof (tests) | Roll back |
|---|---|---|---|---|
| 1 | S1 vx 0.2 m/s < SONIC's ~0.3 m/s minimum walk | the runtime's S1 base clamp and operator envelope use `config/g1_limits_door.yaml` (vx 0.5, vy 0.3, wz 0.5; everything else identical to g1_limits.yaml); the skill commands 0 or >= 0.3 m/s; the runtime's acceleration ramp is unchanged | test_door_relaxations.py: `test_runtime_without_permit_keeps_global_limits`, `..._raises_speed_only_while_active`, `..._still_needs_hold`, `..._stop_revokes_for_good_and_teleop_ignores_it`, `..._expires`, `..._refuses_a_permit_above_the_ceiling`, `test_door_profile_differs_from_global_only_in_base_speed` | delete `limits_profile:` from the `door:` section of config/autonomy.yaml (or the profile file): no permit can be issued |
| 2 | reverse walking for a pull | (a) the runner allows reverse only if a FRESH lidar fed this tick's costmap and its rear corridor (+-0.35 m, 0.15-2 m behind, inflated cells) is clear beyond 0.3 m + v^2/(2 a_stop); (b) the runtime allows reverse only inside the operator's "rear clear N m", capped at the pelvis arc length + 0.3 m, at 0.3 m/s, counted every tick, then blocked | `test_rear_gate_tall_obstacle_behind_stops`, `test_rear_gate_clear_rear_allows_slow_reverse`, `test_rear_gate_needs_a_lidar`, `test_reverse_without_exemption_is_still_unsensed`, `test_runtime_rear_budget_caps_reverse_distance_and_speed`, `test_executor_confirmed_pull_gets_a_bounded_permit_and_exemption` | do not say "rear clear" (pulls are then refused), or remove `limits_profile` |
| 3 | the guard stops in front of the door | the runner removes depth/lidar points inside the door leaf (at the current estimated angle, +-5 cm) and 5 cm of each jamb edge (+-5 cm), 0-2.3 m high, map frame, from the door task geometry, BEFORE the floor fit, corridor, costmap and lidar clearance. Nothing else is removed; without a healthy pose nothing is removed | `test_guard_stops_for_the_door_without_exemption`, `test_exemption_removes_only_the_door` (a chair in front still stops), `test_exempt_mask_without_pose_keeps_everything` | remove `limits_profile` (no permit, no exemption) |
| 4 | no handle in the camera view | the handle detector uses the D435 (or a configured forward camera) with its waist-aware extrinsic; a "look" step leans the torso back (waist pitch -0.17 rad) and looks again; a second look at the stance refines the bar (must agree within 5 cm); the operator may give `manual_handle` in the door task; otherwise a refusal states the distance band where the handle is visible | test_door_frames.py: `test_d435_view_band_for_a_handle`, `test_handle_from_a_robot_depth_frame_synthetic`, `test_handle_from_recorded_frames_as_robot_depth_frames` (HANDLE_DEPTH_DIR), `test_manual_handle_fallback` | `look_waist_pitch_rad: 0` in door_skill.yaml; `handle_source: camera` in the task |

### What the lidar rear gate can NOT protect against (item 2): obstacles close behind the robot (inverted Mid-360)

**Mount (user report 2026-11-26): the real Mid-360 is mounted INVERTED** (upside down; sensor_mounts.yaml mid360 `robot: roll_deg 180`,
the simulator's default "inverted" mount does the same). It sits ~0.46 m above the pelvis (~1.24 m above the floor), pitched 2.3 deg
down (ASSET value; whether the inverted unit is still pitched DOWN is UNMEASURED), vertical FOV -7..+52 deg in its own frame, so about
-52..+7 deg in the body: it looks DOWN, not up. Lowest ray: ~54.3 deg below horizontal in front, ~49.7 deg behind. An object of height z
is hit from d >= (1.24 - z) / tan(lowest ray):

| object height | 0.1 m | 0.3 m (box, doorstop, pet) | 0.5 m (chair seat, child) | 1.0 m (table, chair back) |
|---|---|---|---|---|
| seen from (behind, 49.7 deg) | 0.97 m | 0.80 m | 0.63 m | 0.20 m |
| (in front, 54.3 deg) | 0.82 m | 0.68 m | 0.53 m | 0.17 m |
| (old upright assumption, behind / in front) | - | 11.6 / 5.8 m | 9.1 / 4.6 m | 3.0 / 1.5 m |

So the earlier conclusion "the lidar is blind to low obstacles behind the robot" is WRONG for the real mount: beyond ~0.8-1.0 m it sees the
floor and low objects all around. What it cannot see: (a) a ring within ~0.8 m of the body below the torso (the floor is first hit
0.89 m ahead, 1.06 m behind, at 0.78 m pelvis height), where a low object right behind the heels stays invisible; (b) OVERHEAD: above
~+5..9 deg (a door frame top, a shelf at head height is seen only beyond ~2 m); (c) whatever the robot's own head shell, shoulders and
arms occlude (UNMEASURED; the runner masks returns from the arms, `lidar_arm_radius_m`). All of this is computed from the configured
extrinsic, not measured: run the standing-scan floor check (sensors/lidar_mount_check.py, on by default in autonomy.yaml) first.

Within the 1-1.5 m of a pull, the lidar now sees low obstacles from ~0.8-1.0 m behind the robot, but not inside that ring (an object
the robot backs towards leaves the view as it comes within ~0.8 m). The down-tilted D435 sees nothing behind. The costmap (pipeline/perception/costmap.py) is body-centred over +-3 m (so it
covers 360 deg and the 1.5 m needed), is NOT shifted with the robot's motion, and clears a cell 1 s after its last hit: an object seen
earlier and no longer hit is forgotten, nothing is remembered as the robot walks back. **Therefore the operator's "rear clear for N m" is the
protection against low obstacles, children and pets behind the robot: check the floor behind the robot for the whole arc before every
pull, and keep the spotter behind it.** The reverse budget and the 0.3 m/s cap bound the damage if that check is wrong.

### Pose: DLIO -> pelvis (all door motion depends on it)

The skill's pose is the localizer's (`sensors/dlio.py`, /dlio/odom_node/odom) converted to the PELVIS with the measured waist joints and
the Mid-360 mount (`skills/door_frames.py`); DLIO's pose is its body (lidar/IMU) frame, which turns with the torso. Fields used: pose,
x/y variance, `healthy`, arrival stamp (DlioSource stamps on arrival; DLIO's own processing latency is not compensated). A pose older than
0.3 s or unhealthy: the skill holds (base 0, arm as it is), then falls back (hand open, back out, home) in the pelvis frame of the last
good pose. The skill works in DLIO's odom frame only: the handle seen at the start (and refined at the stance) is converted once; drift
between the look and the grasp shows up as a missed grasp ("closed on nothing" -> fallback). **Check `localizer.frame` (lidar | pelvis)
against DLIO's baselink parameter on the robot before stage 1.**

### Camera view of the handle (item 4), shipped D435 mount (47.6 deg down, 0.474 m above the pelvis, 56.5 x 87 deg FOV)

Pelvis-to-handle horizontal distance at which a 12 cm vertical bar is fully in view (computed by `door_frames.visible_distances`):

| handle height | upright | leaning back 0.17 rad (the "look" step) |
|---|---|---|
| 0.9 m | 0.20-0.87 m | 0.20-1.63 m |
| 1.0 m | 0.25-0.60 m | 0.20-1.10 m |
| 1.1 m | never | 0.26-0.56 m |

Staging: (1) bring the robot (teleop or the nav goal) to ~0.8-1.0 m in front of the door, facing it; (2) "open the door": the look step
leans back if the handle is not found; (3) the skill plans and walks to the stance (0.3-0.5 m from the bar), takes a second look there and
refines the bar; (4) if the handle is never seen, the refusal states the band above, or set `manual_handle: [forward, left, height]`
(tape-measured from the robot's pelvis ground point, robot squarely facing the door) with `handle_source: camera_then_manual`.
A forward head camera is needed for handles above ~1.05 m or for detection from more than ~1.1 m: a RealSense D435/D455 on the head
looking ~5 deg down at ~0.5 m above the pelvis, its pose MEASURED into `sensor_mounts.yaml` (`head_rgbd`, tag MEASURED), its serial given to
a second `RealSenseSource` whose frames fill `SensorFrame.head_depth` (the hub does not do that yet), and `door.camera: head_rgbd`.

## Under SONIC (Isaac findings R2/R7/R8/R11/R12, robot code response)

* **STAND HOLD (2026-11-27, user requirement: SONIC cannot get up after a fall).** Our layer never cuts the robot loose. STOP, disarm, the
  deadman, the 20 deg tilt trip, a latched fault (tick exception, controller exception, watchdog), a stalled control loop and a "damp"
  request all end in STAND HOLD. The GR00T adapter streams the IDLE planner message at ~20 Hz (zero speed, current facing, NO upper-body
  or hand fields, so the arms are released at once to SONIC's own pose) until the operator arms again (same preflight) or shuts the
  process down. The deploy's stop control (command stop=1, keyboard O) and lowcmd damping are never sent on the SONIC path
  (robot_runtime.yaml groot.stand_on_disarm: stream; "burst" = the old 1 s of IDLE, then silence). The UI shows STAND HOLD and says that
  commands are inhibited. Limits: the tilt trip and ground_not_ok cannot catch a robot that is already falling; they only stop our
  commands. If the whole process dies, the deploy returns to IDLE by itself after its 1 s planner timeout. That is the worst case this
  layer can cause, and SONIC keeps balancing in it.

* **Arm slot order (fixed 2026-11-26).** The planner's `upper_body_position` is sent in the SONIC deploy's slot order
  (`robot_runtime.yaml groot.upper_body_order: sonic`; docs/onboard.md). Before the fix the door skill's arm targets would have driven
  the wrong motors. Preflight: with the robot hanging, command one arm joint at a time (+0.2 rad) and confirm the right joint moves.

* **Sway-tolerant gates.** SONIC's turn in place sways the pelvis 2-7 cm and 10-16 deg in single 50 ms ticks and tilts it 10-14 deg
  without falling; the first door-skill version aborted 14/14 Isaac runs on that. Now: turning at <= 0.3 rad/s; the jump gate is
  physically bounded (see the abort list); smaller jumps are caught by the grasp/grip/clearance checks they would trip; tilt aborts when
  > 15 deg for > 0.5 s or > 20 deg at once; the base laws use a filtered pose (straight-line fit over 0.5 s). The runtime's 20 deg disarm
  and STOP/HOLD are unchanged. UNVERIFIED: the Isaac pulls peaked at 15-22 deg tilt; the runtime's 20 deg disarm would end some of them.
* **Gait floor for "go forward" (Move).** `executor.min_walk_mps: 0.3` (autonomy.yaml): a Move commands 0 or >= 0.3 m/s, computed by the
  stack itself (the guard and the stop logic see the speed really sent: keep the GR00T controller's own `min_walk_speed` at 0, which
  is what made the Isaac "1.2 m" Move travel 1.57 m), stops 0.12 m early (stopping distance), and the stack zeroes any guard-capped speed
  below the floor (tighten only). Because 0.3 m/s is above the global S1 cap, a Move needs `accept_relaxations` at Confirm (a "nav" skill
  permit: forward only, vx <= 0.3, no reverse, expires); without it the Move is refused with that reason. Roll back:
  `min_walk_mps: 0`. The Pick docking walk is floored the same way (Pick also needs accept_relaxations; the straight-in stops 0.12 m
  early). The pipeline runner's own speed envelope (0.2 m/s) follows an active permit too (forward only, expiring, hard ceilings):
  without that it clamped the floor back to 0.2 and the floor turned the move into 0 (Isaac R14).
* **Short control ticks.** The stance search (~1000 IK pairs, ~6 s of CPU on a desktop, more on the Jetson) runs in a worker thread
  (`plan_in_thread`); it used to take 35-63 ms of every 50 ms tick, which would stall the robot's autonomy loop (the GR00T sender's
  0.15 s step deadline) and in Isaac put the realtime simulation behind SONIC's wall clock.
* **HOLD release stops faster.** The runtime ramps the command toward zero at 3x the acceleration (g1_limits.yaml
  operator.accel.stop_factor; 1.0 = the old symmetric ramp).
* **Gentle starts (Isaac R13).** The door skill ramps its walk commands up from rest at <= 0.5 m/s^2 (yaw <= 1 rad/s^2), caps walking at
  0.35 m/s, turns in place first and then walks straight (no sideways step). A step from rest to 0.49 m/s tipped SONIC to 26 deg in 0.25 s.
* **Phantom obstacle 0.2-0.4 m ahead (R7/R8/R12): cause found.** The costmap corridor counts INFLATED cells (0.30 m) inside |y| <= 0.35 m,
  so a wall 0.6 m to the side reads as an obstacle where its inflation enters the corridor, about 0.2 m ahead (the down camera's first
  floor view): reproduced in tests/onboard/test_costmap_corridor.py (walls at +-0.62 m, nothing ahead -> stop at 0.225 m). Opt-in fix
  `runner.costmap_corridor: footprint`: only occupied cells inside the swept body (0.37 m half width) count, with the same forward
  distance semantics (minus the robot radius); a box ahead and a wall inside the body still stop. Shipped OFF (less lateral margin:
  the user's decision). Other causes NOT ruled out (unverified on frames): the robot's own hands/feet in the down view
  (`camera_self_radius_m` 0 on the robot), the camera tilt while stepping, the costmap not shifting with motion (1 s decay).
* **"go forward" drifts off the door centre line (R12): not fixed.** A Move drives to a point fixed at submission; there is no doorway
  centring. Pass a door with the door skill (`pass_through`, push doors), not with a Move.

## Roles and fixed rules (every stage)

* Two people: the operator (laptop, HOLD and STOP) and a spotter at arm's length with the gantry/harness line or a hand on the
  handle at the robot's back. The robot is on the gantry for stages 1-3 until stage 3c.
* The runtime starts disarmed. Arm (typed code, green preflight) -> the command is typed in the gateway -> **Confirm** -> motion only
  while HOLD is pressed (the door task pauses when HOLD is released; base 0, arm frozen; a long pause runs into the skill's timeouts
  and its fallback). **STOP** (`/api/stop`, no token needed) cancels the task at once: base 0, hand opens, arm held where it is.
  Disarm hands the upper body back to SONIC.
* Edit `config/door_task.yaml` for the door (tape-measured): `mode`, `hinge_side`, `door_width_m`, `handle_backset_m`,
  `handle_height_m`. The task and skill files are re-read for every "open the door".
* Change one thing per run. Record: run log directory, `door.log` JSONL, video from the spotter's side, the door angle by a
  protractor mark on the floor.

## Preflight (before every stage)

    python -m humanoid_arc_bme.onboard.skills.door_dryrun --preflight-only --stage <stage> \
        --handle handle.json --pose x,y,yaw [--joints joints.json] [--limits <door limits file>]

Required checks (`*`): task / skill config / S1 limits valid; base limits against the minimum walk (for `full`); reverse for a pull
(`full`); joint feedback complete (with `--joints`); pose present; handle sane (vertical bar, 6-40 cm, height within
`handle_height_tol_m` of the task, within 1.6 m, normal toward the robot); hinge within 2.5 m; a plan exists (stance, planned
clearance, joint margin); monotonic clock. Informational: limits validated on the robot, wall clock / NTP, battery (`unknown`).
Also check the runtime's own preflight in the UI (state fresh, rates, tilt, motor temperature/errors, disk, heartbeat).

## Stage 0: dry run (computes and logs every command, sends none)

Entry: the runtime and the autonomy stack start; `door.dry_run: true` in config/autonomy.yaml (the shipped default).

0a offline (no robot motion at all): record the handle estimate (or a depth frame .npz) and the pose, then

    python -m humanoid_arc_bme.onboard.skills.door_dryrun --stage full --handle handle.json --pose x,y,yaw --out dry.jsonl

The stage is executed against the kinematic stand-in built from the same door estimate; every command is logged with any S1
violation (must be 0: base 0 or >= min walk and inside S1, all joint targets inside the S1 ranges). Exit code 1 on a violation.

0b live: arm the robot standing under SONIC, type "open the door", Confirm. The skill runs on the live measured state; the
executor sends base 0 and no arm fields; every computed step goes to `~/g1_runs/door_log.jsonl` (first line: handle, hinge,
status). Nothing moves, so the log ends in walk/pregrasp (timeout) by design.

Pass: handle found and within 1.5 cm of a tape measurement of the bar centre; hinge within 3 cm of the measured hinge axis; the
planned stance is reachable and clear; no S1 violation. Abort criteria: none needed (nothing is sent). If anything above fails: do
not go on.

## Stage 1: reach in free air (`stage: reach_free_air`)

Purpose: arm and waist motion under SONIC with the skill's own commands; measure the FK bias and the tracking error. No door.

Entry: stage 0 passed; nothing within 1 m in front of and to the right of the robot; robot on the gantry; `door.dry_run: false`;
`stage: reach_free_air` in door_skill.yaml. The skill places a virtual vertical bar where the best grasp candidate needs no walking;
the hand stays open; base command always 0 (checked in tests).

Procedure: "open the door" -> Confirm -> hold HOLD through pregrasp, palm-first approach, hold, retreat, home (~25 s).

Abort (operator STOP / spotter): any contact; arm motion faster than expected; tilt > 5 deg. Automatic aborts: arm error > 8 cm for
> 1 s, joint within 0.02 rad of its S1 limit, tilt > 10 deg, timeouts.

Measure: the tool point against a ruler at the end of the approach -> `fk_bias` (sim value 0.004, 0, -0.044 m); the tracking error
in the log (`track_cm`); pelvis height (`pelvis_height_m`). Pass: 3 runs, no automatic abort, tracking < 3 cm at the end of the
approach, tilt change < 3 deg.

## Stage 2: touch the handle, no pull (`stage: touch`)

Entry: stage 1 passed with the measured `fk_bias` in door_skill.yaml; the door task file measured for this door; the door has no
closer spring (or it is disconnected); the robot is placed at the stance the preflight prints (within 5 cm and 5 deg) unless the base
can walk (blocker above); gantry on.

Procedure: "open the door" -> Confirm -> HOLD: pregrasp, approach, close, hold 3 s, release, retreat, home. The door must not move.

Abort: door moves > 3 deg; the robot leans into the door; any finger or wrist jam. Automatic: closed on nothing (closure >= 0.95), bar
not in the pocket after the close (> 3 cm across, > 4.5 cm along), grip lost during the hold, arm error, joint limit, tilt, timeouts.

Pass: 5/5 runs grasp (measured closure 0.80-0.93), release and return home; record the closure values (the 0.95 threshold is a
simulation value).

## Stage 3: open (`stage: full`)

Entry: stage 2 passed 5/5; the operator accepts the relaxations at Confirm (door profile; for a pull "rear clear N m" after checking the
floor behind the robot for the whole arc, spotter behind); a fresh lidar in the frame (`lidar.enabled: true` in autonomy.yaml, the
rear gate needs it); the clearance body model measured (`shoulder_half_width_m`, `pelvis_half_width_m`, `body_half_depth_m`); a person holds the door edge
lightly for 3a.

3a: `open_target_deg: 20`; 3b: 45; 3c: 80, gantry slack. Three runs each before the next. **Spotter position: on the HINGE side,
at least 0.3 m from the frame, never in the swing and never beside the latch jamb.** The guard exemption removes only the leaf (+-5 cm) and
5 cm of each jamb edge (+-5 cm), so a person there is still an obstacle, but anyone standing against the jamb edge itself is not seen.

Abort (operator): the base walks into the door or the frame; tilt > 7 deg; the hand slips and the arm flails; anything unexpected.
Automatic: grip lost (pocket > 3 cm off the bar's circle or > 4.5 cm off its height, or the fingers close fully), door angle (estimated
from the hand) rising < 2 deg in 5 s, clearance to the panel or the frame < 1.5 cm at once, or < 3 cm for 1 s (in the 1.5-3 cm band the door is not advanced and the base
only moves if that increases the clearance; the base also holds when its predicted pose 0.5 s ahead would come closer than 3 cm. The
body model is a GUESS: measure the torso before relying on the 1.5 cm; SONIC's stopping distance may exceed the 0.5 s lookahead), arm error > 8 cm for > 1 s, tilt > 15 deg for > 0.5 s or > 20 deg at once (the runtime itself disarms at 20 deg), joint limit, timeouts,
pose lost or stale > 0.3 s, a pose jump (> 0.30 m / 0.8 rad in one tick, or more than walking can do in 0.5 s: 0.7 m/s + 0.15 m sway), the estimated door angle changing > 60 deg/s over 0.25 s or > 5 deg in one tick (nominal opening ~29 deg/s at the 0.3 m/s minimum walk),
HOLD released > 2 s while pulling/pushing (grip and clearance are still checked while paused). Fallback: base 0, the grip is kept until the measured base speed is ~0 (at most 1.5 s, the runtime ramps the
base down), then the hand opens and backs out along the approach, the arm returns to SONIC's default, then the upper body is released.

Pass: the door at the target (floor protractor) within 5 deg of the skill's estimate, no fall, no contact of the body with the door.

## Not verified on hardware (all of it), in order of risk

1. Balance while pulling/pushing a real door with the arm extended under SONIC (Isaac only; the stand-in has no forces).
2. SONIC's minimum walking speed and stepping accuracy on the real robot (0.3 m/s is a simulation finding; the stance tolerance is 6 cm).
3. The Dex3 wrap of a 12 mm vertical bar: the pocket geometry, the closure thresholds, slip. The real hand's joint directions.
4. The FK bias (simulation value) and the arm's tracking error; the door angle estimate depends on both and on the localizer
   (pose drift becomes angle error directly).
5. The handle detector on a real depth camera (tested on simulated depth with a guessed noise model) and the camera's view of the
   handle; only a vertical bar is supported (no lever, no knob).
6. The clearance body model (guessed widths; arms not modelled except the grasping one, which is excluded).
7. The arm lead for push (0.05 rad) and the arc-tangent base gate: chosen in the kinematic stand-in, not in physics.
8. Doors with a closer spring or a latch (none modelled; the latch must be open/unlatched).
9. The relaxations themselves: the door profile speeds (0.5 m/s), reverse at 0.3 m/s, and the guard exemption have run only in unit
   tests and the kinematic stand-in. The Mid-360's vertical FOV, its rear coverage (own head/torso occlusion), DLIO's published frame and
   latency, and the D435's real view of the handle are all UNVERIFIED on the robot.
