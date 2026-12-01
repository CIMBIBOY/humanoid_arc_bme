# Robot-code engineer notes (door skill / robot path), started 2026-11-25

## Baseline
- System python3 lacks fastapi -> use /var/lib/sim-cache/work/venvs/bme_test/bin/python3 (py3.11) for the full suite.
- Baseline tests/onboard (not isaac): 1920 passed, 32 skipped, 1 xfailed (89 s).

## handle_detect.py: scipy removed
- numpy versions of gaussian_filter (exact, diff 3e-16), 8-connected label (identical labels), nearest fill (exact distances; ties may differ).
- d100/d100_side/d70 clean+noisy: same outputs as scipy, centre err 0.24-0.8 cm vs truth (0.9521, 2.389, 1.0), bar vertical 12.8-13.6 cm, 0.12-0.16 s each.

## Door skill (onboard/skills/door.py, door_task.py, door_sim.py)
- Kinematic stand-in results (NOT physics): pull 0.906 m door -> 80.7 deg success (allow_reverse=True); push 0.906 -> 80.7 success.
- Findings during development:
  * door_plan's pull gate on the door normal stops the base following beyond ~60 deg -> panel closes in on the body (clearance abort). Using the arc tangent gate for both modes.
  * Push: with laterals limited to +-0.30 every reachable stance is >= 0.88 m from the hinge; rigid following then hits the latch-side wall. Laterals +-0.45 give stances at ~0.6 m that clear. Ranking now: planned clearance (cap 15 cm) then joint margin.
  * Push with arm lead 0 deadlocks in the stand-in (base sits at its lead, arm holds bar). arm_lead_rad_push 0.05, pull 0.
  * Clearance lookahead must not predict past the base target.
- BLOCKERS for the real robot (not fixed, by design, safety not weakened):
  * S1 base_vel_max vx 0.2, vy 0.1 < SONIC min walk 0.3 -> skill refuses at plan with an explicit reason.
  * Pull needs reverse walking; runtime obstacle stage blocks rear motion without a rear sensor; skill default allow_reverse=False refuses pull stances needing reverse.
  * Pipeline runner guard stops in front of doors (docs/onboard.md).
  * Handle camera: D435 is pitched ~48 deg down; head_rgbd is a PLACEHOLDER. Handle at 1.0 m may be outside the D435 view.

## 2026-11-26 progress
- New: onboard/skills/{door.py, door_task.py, door_sim.py, door_runner.py, door_dryrun.py, pick_object.py}; config/{door_task.yaml, door_skill.yaml};
  autonomy.yaml `door:` (dry_run true by default); docs/door_robot_protocol.md; docs/onboard.md section.
- Changed: handle_detect (no scipy), grasp_search (iter_candidates generator, pocket param, pocket_for_radius; search() unchanged result 102),
  command types/grammar (OpenDoor, intent "door"; INTENTS unchanged for jev), executor (OpenDoor, HOLD pause, STOP opens hand), stack (SensorFrame.head_depth/held,
  TaskObservation.depth/roll/pitch/held, door=), autonomy (held flag into frame), autonomy_main (build_door).
- Tests new: test_door_skill (26), test_door_integration (9), test_door_dryrun (8), test_handle_detect (17), test_pick_object (6).
- numpy-only check: sitecustomize blocking scipy/torch/fastapi/cv2/...: 58 passed, 8 skipped. PyYAML needed (S1 limits loading in kinematics/dex3 already).
- No python3.10 on this machine: syntax checked with ast feature_version=(3,10) only.
- groot_controller.py uncommitted diff: build_planner_message accepts vr_position(9), vr_orientation(12), vr_compliance(3), upper_body_trajectory(2..10 x 17);
  GrootPlannerController._optional() never sends them; only scripts/isaac/* use them. No tests cover the new fields. They bypass S1 clamping if a caller uses them.
- Request to sim engineer appended to requests_for_sim.md (run DoorSkill in Isaac).

## 2026-11-26 "fix the four blockers" + review fixes
- Opus review (10 findings) fixed: Slew bypass for door commands; step() exception keeps arm held (was releasing); _corr reset at release;
  HOLD pause runs all checks (fire -> fail with hand open); pass-phase abort stops; door residue refuses walking until disarm; autonomy
  exception path re-sends arm targets; held defaults False; retreat 15 cm before home; executor pose supervision skipped for door (skill's own).
- 1 speed: config/g1_limits_door.yaml + api/skill_permit.py (hard ceilings), runtime applies only armed+ros+unexpired+not revoked; gateway accept_relaxations.
- 2 reverse: runner rear gate on lidar-fed costmap (sector_min_distance(-1)); runtime rear budget (operator "rear clear N m", capped at arc+0.3, 0.3 m/s).
  Rear lidar geometry: lowest ray behind ~4.7 deg below horizontal (2.3 deg down pitch). Only > ~1.1 m tall seen within 1.5 m behind. Costmap 1 s decay, no egomotion.
- 3 guard: runner exemption (door leaf + jamb posts, map frame, before floor fit). Forward-camera test scene cannot see floor < 1.13 m: tests use the down D435.
- 4 camera: door_frames.py (torso FK, waist-aware D435), look step (waist pitch -0.17), refine at stance, manual_handle, visibility band in the refusal.
- DLIO: pelvis_from_lidar with waist; stale > 0.3 s -> hold then fallback; fake localizer test (drift 0.3 mm/tick + 100 ms ok; 1 mm/tick fails safe).
- numpy-only door tests: 89 passed, 12 skipped.

## 2026-11-26 second safety review (8 items) fixed
- pause: grip+clearance checked while HOLD released in open; >2 s paused in open -> fail hand open.
- release keeps grip until measured base speed <= 0.03 m/s (cap 1.5 s); DoorObservation.base_speed (from TaskObservation.base_speed / pose source).
- jump gates: pose step > 5 cm / 0.15 rad per tick; door angle > 60 deg/s (0.25 s mean) or > 5 deg/tick. 30 deg/s tripped nominal openings (min walk 0.3 m/s at ~0.6 m radius = ~29 deg/s).
- autonomy: mode != ros while a task runs -> stack.stop + permit None.
- exemption: jamb edges 5 cm (+-2 cm + 3 cm margin), leaf +-5 cm; spotter on the hinge side >= 0.3 m from the frame (protocol 3a).
- gateway text from the profile files; rear budget also with a wired obstacle sensor; protocol pose timeout 0.3 s.
- exception in step: grip kept on that tick, release rule applies.
- groot_controller: extras removed; isaac/planner_extras.py; _message_builder hook; sim request: one line in isaac/sonic.py.
- mutation check: 11/11 mutants killed (tests/onboard/test_door_review2.py).

## 2026-11-26 sim findings R2-R12 + review addition
- Gates: jump gate physically bounded (median/trend gates failed: median lags 12.5 cm at 0.5 m/s; extrapolated trend false-alarms on accelerations).
  Tilt 15 sustained 0.5 s / 20 hard. wz 0.3. Filtered pose (line fit) for base laws.
- Grasp close check 2 cm across (sim strict); in-motion grip 3 cm (FK estimate moves ~1 cm).
- Gait floor executor.min_walk_mps 0.3 + nav permit + stack tighten + stop lead 0.12 m. Pick docking not floored.
- Phantom: costmap inflated corridor; footprint option off by default.

## 2026-11-26 R13/R14
- Door skill: ramp up <= 0.5 m/s^2 (yaw 1 rad/s^2), walk cap 0.35, turn first then straight body-forward (walk wz <= 0.15). Ramp ticks flagged info.ramp.
- Runner: set_speed_permit -> envelope from active permit (forward vx_max, reverse only if vx_min<0, hard ceilings, expiry via tick stamp). Door path was also clamped at 0.2 before.
- Pick: relax field + gait floor + nav permit for docking; entry tolerance includes stop lead.

## 2026-11-26 sk3 tilt / S2 phantom / S4
- Fields skill vs nav identical during the turn. Plan tick compute 35/63 ms -> threaded stance search (ticks <= 0.5 ms). Hypothesis: realtime harness catch-up. Unverified.
- nearest_cell diagnostic event in the runner. S2 home-pose phantom not explained.
- RateLimiter stop_factor (g1_limits.yaml operator.accel.stop_factor 3.0).

## 2026-11-26 R15/R16/S4
- Arm abort after correction (saturated or 5 s), waist margin 0.03 (79 candidates; 0.06 broke reach), stretch_ik_m 0.02, stand-in arm_offset_m. Latency 100 ms pull now ends at the clearance limit (safe abort) with the new stance.
- Costmap near_body_min_z_m 0.12 (autonomy.yaml), validator max 0.14.
- GrootPlannerController IDLE burst 1 s after STOP/disarm; idle() pumps when unthreaded.

## 2026-11-26 NAV + PICK priority
- pick_object: carry phase, place_at, threaded plan, pause, headroom 3 cm. Executor pick_skill pick_object (autonomy.yaml), grasp_obj/place_obj phases,
  carry stepped every tick, STOP keeps held object.
- Nav: along-track arrival (floor), costmap.gap_ahead -> TaskObservation.gap_y -> heading bias in Move, autonomy feeds DLIO pose to rt.nav.

## 2026-11-26 R17/R18
- pick: reach_sweep best (0.275, -0.35); margins grasp/pre/lift; extra 0.02; headroom 0.02; one-hand small boxes (top grasp); squat posture plumbing (off).
- costmap_floor_relative; NavSessionAdapter external_pose forwarding (previous fix was a no-op!); require_external_pose; walk_profile decoupled.

## 2026-11-26 R20
- Blocked cells analysis: footprint edge |y| 0.325, x 0.27-0.43, z 0-0.15, often 0 points this frame -> near_fresh_radius_m 0.6; min(plane, aligned) heights; diag uses costmap heights.
- Cross-track law (P lookahead 0.4 + I 1.0 clip 0.35) for floored Move legs; Route command + /api/route.

## 2026-11-26 X1 / R21 (skill logic)
- Reach test (door + pick): setpoint within goal_tol 1 cm of a low-passed goal (tau 0.15 s; off in the door's open phase where base/door move)
  + measured within reach_tol 3 cm, 3 ticks in a row. Old pre-step `n < 1e-3` reproduced the timeouts in a scratch copy with 5 mm noise.
- Close (door): align step (hand open until mean across-bar offset over 0.5 s <= 1.2 cm, max 2 s), then close 3 s; 2 cm check on the mean.
- Close (pick, one hand): align (mean hand error <= 1 cm over 0.3 s, max 1.5 s); closed on nothing -> one retry via pregrasp, then abort.
  Stand-in engages the cup only within 1.5 cm at close command: the approach ending at 3 cm explains "closed on nothing" there; Isaac cause unverified.
  The test cup plan grasps +3 cm above centre (dz 0 does not solve with headroom at the best reach pose): top finger ~1 cm over the rim: unverified.
- Box: two-hand plan waist bounded |yaw| 0.30, |roll| 0.05, |pitch| 0.08 rad (was unbounded IK); out of reach -> "step closer". Whether the lean
  came from the waist or from SONIC balancing the extended arms: unverified.
- Doorway clearance: hard 1.5 cm at once; 1.5-3 cm band tolerated 1 s (door not advanced, no stretch, base only moves if clearance grows);
  lookahead hold now lets moves that increase clearance. Push at walking speed can still jump the band in one tick (stand-in stop lag).

## 2026-11-26 Inverted Mid-360 (user report)
- Full mount rotation R = Rz(yaw) Ry(pitch_down) Rx(roll) (sensors/mounts.mount_rotation); sensor_mounts.yaml mid360 `robot:` override roll 180
  (sim entry unchanged: isaac/sensors.py un-rolls its own inverted lidar). autonomy.yaml lidar.mount: sensor_mounts (one source with door DLIO).
- Consumers: lidar.py geometry-free, but near band (0.3,1.2) never coverable -> RunnerConfig.lidar_near_x [0.95,1.65]; inverted lidar sees own
  hands -> arm skeleton mask (lidar_arm_radius_m 0.10); torso-mounted + floor visible -> waist correction (lidar_waist_correct).
  door_frames SensorMount roll/yaw; mounts_from_config(raw, where); DoorRunner default mount inverted.
- Floor check (sensors/lidar_mount_check.py) gates LivoxSource at start-up (3 deg / 8 cm, 3 scans).
- Unverified: real tilt/sign/height, head-shell occlusion, Mid-360 IMU orientation for DLIO (also inverted), D435 extrinsic vs waist (not corrected).

## 2026-11-26 SONIC upper-body slot order (TOP PRIORITY) + R22
- groot_controller: SONIC_UB_ORDER_MOTOR (hpp), upper_body_order (class default ours; cli serve --groot from robot_runtime.yaml groot.upper_body_order,
  default sonic); isaac/sonic.py subclass forces sonic and no longer reorders itself. ub_order_check.py passes sonic/standin/wbc.
- g1_limits_firstwalk.yaml garbled line 15 -> comment (one validated_on_robot key, false). deploy/scripts/test.sh -> tests/onboard/*.
- R22 a: costmap_min_obstacle_z_m 0.12; b: arm skeleton mask camera/lidar 0.10; c: line_trace + status.message; d: disarm detail.
- R23: pocket fit (0.38, 0.5) from one Isaac measurement; URDF vs deploy MJCF Dex3 dims differ (0.119/0.0458 vs 0.1415/0.0528).
- R24: elbow S1 = hardware; plan margin check both arms (6%), left extra margin, joint-space pre-grasp for two hands, grip probe phase.
- R27/R28: turn yaw floor min_turn_wz 0.25 (autonomy), runner pure-turn not zeroed by cap 0 (turn clearance rule), executor no-motion watchdog
  (6 s, localizer pose), preflight upright settle 0.5 s ("settling"). navmap walked_m integrates pose noise (their file): request written.
- c2g_sonic_m3: runner stop_detail (limiting source, distances, cell incl. n_camera/n_lidar) -> TickOutput.stop_detail -> stack.stop_detail ->
  gateway status["guard"] + runlog "guard_stop"; executor turn phase not blocked by turn_only stops. Runner events were not persisted: causes unknown.
- grasp_style top (old scripted strategy): heading-frame wrist, pocket (0.12, 0.045, 0), rise -> optional ready -> above 0.15 -> descend,
  fixed finger angles, grip = finger shortfall >= 0.10 rad. Sim stand-in cup s2: hand exactly on the pocket (truth) yet fingers reached
  targets with no shortfall -> suspect stand-in hand control/collisions. Our Dex3 CLOSED preset swings thumb_0 to -1.05 rad (old demo kept 0).

## 2026-11-28 obstacle guard `stopdist` mode (default unchanged = ramp)
- ObstacleStage: mode ramp|stopdist, stop_table, reaction_s, stop_margin_m, turn_clearance_away_m; d_stop(v); configure(stage, cfg) validates on a copy.
- robot_runtime.yaml `obstacle_stage:` (absent = ramp). Example: config/obstacle_stopdist_example.yaml. GuardClient.scan_age().
- Turn away/toward is classified only with heading-aware sources (+-45 deg bins); straight-only sources use the stricter turn_clearance_m.
- 2026-11-28 c2g 0.0 clearance: root cause = fail-closed runner ticks returned 0.0, and the stage memory latched it. Now None + clearance_why + clearance_state event
  + RunnerClearance adapter (stage warning). Self box z_lo 0.15 and the costmap's min() height. Example stopdist config now has the Isaac
  worst-case table (0.162/0.196/0.337), turn 0.50; d_stop 0.432/0.506/0.687.
- 2026-11-28 review P6: HIGH-1/2/3, MEDIUM-1..4, LOW-1/3/5 fixed in our tree; INSTALL + go.sh parts as snippets in requests_for_robot_code.md.
  Suite 2327 passed / 34 skipped / 1 xfailed / 0 failed. Probe_v1 case 3 (flag, same deploy, no id) is refused only with deploy_age wired (cli does).
- 2026-11-28 sim c2g g1-g3: lidar self bands (runner ON, teleop guard OFF + status nearest/near_point/near_side), ground gate 3/3 hysteresis,
  sensor_mounts sim_sonic 0.788 (the cause of ground_not_ok flapping = 0.068 m pelvis-height error). Suite 2339 passed / 0 failed.

## 2026-11-28 ObstacleStage memory glitch deadlock (sim c2g C1#0, C3#1, C5#1)
- Files: onboard/nav/obstacle_stage.py (memory_confirm_frames, memory_confirm_s, _confirmed(), _cand, _tick; CONFIG_KEYS; RECOMMENDED_CONFIRM_*),
  isaac/session.py (sim stage turns the debounce on), onboard/runtime/cli.py (robot turns it on before the yaml `obstacle_stage:` block, which can override),
  tests/onboard/test_memory_glitch_debounce.py (new). Not committed.
- Design: a reading below memory_range_m LATCHES (or tightens) the memory only after it was seen on 3 consecutive control ticks spanning >= 0.3 s;
  an inf / far frame breaks the run. The LIVE reading is still used at once, so a real near reading still stops the robot in frame 1; only the latching
  is delayed. A glitch (0.5 then inf) therefore never leaves a 0.017 m/s cap. Real obstacle seen for >= 0.3 s then lost in the blind zone is still
  remembered and still holds (tests). Memory release rules, clear_memory endpoint, STOP/HOLD, turn_memory are untouched.
- Class default stays 1 frame / 0 s (old behaviour) because ~14 older tests latch from a single call; the runtime wiring sets 3 / 0.3 s.
- No new "probe" for an already latched memory below the walk floor: lidar is blind inside 1 m and a probe would only drive toward a possibly real
  obstacle without new information. Existing exits remain: back away (S), slow turn (memory >= 0.40 m), operator clear_memory.
- For the safety reviewer: (1) a real obstacle seen only briefly (< 3 ticks / 0.3 s, e.g. flickering lidar or a fast-passing person) is no longer remembered after it
  leaves view; the live reading still stops that frame. (2) The run is not tied to the value: 5 near frames at 0.9 then one at 0.5 tightens at once
  (conservative). (3) Debounce is per control tick, so the tick rate matters; at < 10 Hz the 0.3 s term dominates. (4) A memory already latched by a
  persistent glitch still deadlocks as before (needs S / turn / clear_memory). (5) Test run excluded modules needing fastapi/torch (not installed here):
  tests/export, tests/test_registry.py, tests/navmap/test_nav_api.py, test_service_with_real_planner.py, tests/onboard/test_command_gateway.py.

## 2026-11-28 depth-camera waist correction (approved patch from notes_sim.md; dev tree humanoid_arc_bme, nothing committed)
Files: onboard/stack.py (new RobotStack._camera_in_body, JOINTS_MAX_AGE_S 0.25, SensorFrame.joints_stamp as LAST field; step() feeds the corrected frame to TickInput.down_depth), onboard/pipeline/runner_config.py (camera_waist_correct=True new, lidar_waist_correct default False->True, bool validation), onboard/runtime/autonomy_main.py (reads camera_waist_correct, lidar default from RunnerConfig), onboard/sensors/hub.py (passes state.stamp as joints_stamp), config/autonomy.yaml (camera_waist_correct: true), tests/onboard/test_camera_waist_correct.py (12 tests).
Design: pose-level waist_correct: M=Rw R0^T, t=tw-M t0, p'=M(p-h)+t+h, R'=M R_cam, h=(0,0,pelvis_height); uses self_model._torso/_torso0 (same maths as waist_correct; test checks points equal waist_correct). Waist angles = measured waist joints of the same frame. FAIL CLOSED (flag on): joints None / waist joint missing / non-finite / joints_stamp older than 0.25 s or in the future / any exception -> depth frame dropped this tick -> runner reports no_down_depth, clearance None, speed cap 0, stop. Flag off: frame unchanged. |waist|<1e-3: unchanged. Unit test: 15 deg lean, floor tilt raw 15.0 deg, corrected 0.000 deg; runner end-to-end ground_not_ok only without correction.
NOT done: roll/pitch paired with image capture time. Not small: needs an IMU ring buffer in SensorHub, interpolation, and proof that depth stamps and state stamps share a clock; the sim lag is a sim artifact (0.5 s) not isolated. Skipped on purpose.
Not corrected: perception _perceive (scene objects / grasp) still uses the raw down_depth pose; door skill uses its own mount.in_pelvis.
Doubts for the safety reviewer:
1. Hub._joints returns None when there is NO Dex3 hand feed -> joints None -> with the flag on the camera is dropped every tick and the robot cannot move. Fail-closed but a possible regression for a hand-less setup; waist could be taken from state directly. Decide.
2. Staleness check assumes state.stamp and the loop clock (now) are the same clock (unitree.state_from_lowstate gets stamp injected by the caller; not verified). A different clock would stop the robot permanently (loud, safe). joints_stamp None (cpusim, tests) = not checked.
3. 0.25 s max age is a guess. The IMU roll/pitch has no such age check (pre-existing).
4. Correct sign/convention verified only against the synthetic renderer (forward lean = +waist_pitch) and the sim diagnosis equation; not against the real torso_link URDF on hardware.
5. pelvis_height_m (0.78 robot placeholder, unmeasured) enters the position of the corrected pose (small effect on tilt, matters for floor offset gate max_plane_offset 0.05).
6. autonomy.yaml camera.mount_torso_xyz is labelled 'torso frame' but autonomy_main uses it as pelvis-relative + pelvis height; waist_correct assumes pelvis-relative. Real mount pitch 50 deg / xyz are placeholders (no camera analogue of lidar_mount_check).
7. lidar_waist_correct default is now True: with lidar disabled it has no effect; with it on and joints missing the lidar already drops.
Real robot: config/sensor_mounts.yaml has d435 and mid360 parent torso_link, IMU imu_pelvis; autonomy_main builds the camera pose with camera_pose_from_mount at waist zero and RealSense -> DepthFrame -> the same RobotStack.step path, so the fix applies by code reading. NOT verifiable without the robot: that the waist joints and IMU really arrive with the same clock/latency, real mount values, real torso lean amplitude, that the robot still moves with the flag on (hands feed, joints age), floor-fit behaviour on real frames.
Tests: full suite (minus tests/export) 2439 passed; the named safety suites + new test pass. Not runnable here (missing torch/fastapi/uvicorn/gymnasium): tests/export/* (torch), tests/test_registry.py (gymnasium), tests/navmap/test_nav_api.py, tests/navmap/test_service_with_real_planner.py, tests/onboard/test_command_gateway.py (collection errors), plus test_r27_r28::test_gateway_status_carries_the_guard_detail fails on missing uvicorn (not related).

## 2026-11-28 SONIC command shaping (5 approved fixes from the command audit; dev tree humanoid_arc_bme, no commit, no Kit run)
Files changed (onboard): nav/obstacle_stage.py (shaping + turn_memory fix), runtime/operator.py (RateLimiter.start_floor), runtime/groot_controller.py (walk_hysteresis.hold_s, guard_limited), runtime/operator_runtime.py (sets controller.guard_limited), runtime/cli.py (wiring), runtime/autonomy_main.py (new executor keys), task/executor.py (settle gate, walk hold, TaskObservation.yaw_rate), stack.py (SensorFrame.yaw_rate), sensors/hub.py (gyro z), isaac/session.py + isaac/scenarios.py + scripts/isaac/run_scenarios.py (sim uses the robot's dead band). Config: config/robot_runtime.yaml, config/autonomy.yaml. Tests: NEW tests/onboard/test_command_shaping.py (39); edited 9 older tests only where the new default changes them (settle_gate_hold_s=0 in 4 one-tick executor tests; old turn_memory rule via turn_memory_close_s=0 in test_safety_review_fixes; yaml-default asserts in test_walk_hysteresis / test_stopdist_mode).
Rules:
1 Walk start: Supervisor ramp (RateLimiter.start_floor, = hysteresis start_speed 0.3, else min_walk_speed) starts a translation request at 0.3 in the request direction (request < 0.3 also starts at 0.3, then slows to the request); the 1.5 m/s^2 ramp only shapes speed above it. It runs BEFORE S1 and the obstacle stage, which can still lower it. Key groot.walk_start_floor (default true). SIM: RobotSession now takes min_walk_speed 0.3 + walk_hysteresis + the floor from robot_runtime.yaml groot (was 0); scenarios.py / run_scenarios.py --min-walk-speed default None = the yaml value (pass 0 to get the old sim).
2 Min walk hold 1.5 s from the walk start, three places: (a) ObstacleStage (walk_hold_s): a SOFT cut keeps the walk at min(request, speed last allowed); (b) executor (walk_hold_s): no walk->turn toggle on heading error 0.35-0.8 rad; (c) controller (walk_hysteresis.hold_s): a non-zero request sagging under continue_speed keeps walking at 0.1 unless the guard limited it.
 SOFT (held, and need 3 ticks + 0.15 s): stage reasons stopdist / blocked / turn_only / capped whose nearest reading (result.distance = min(live, memory)) is >= hard floor; executor heading error < 0.8 rad mid-leg; sagging non-zero request not limited by the guard.
 HARD (never delayed/held; anything unlisted is hard): no_reading, bad_reading, bad_command, no_sensor; nearest reading < max(0.30 m, brake distance + reaction travel at max(request, current speed) + 0.05 m) = 0.332 m at 0.3 m/s, 0.587 m at 0.5; STOP, HOLD/key release (brake), deadman/heartbeat loss (disarm or inhibit), disarm, tilt trip, permit end / zero request / task cancel (a zero request has nothing to hold; output never above the request), arrival brake, executor heading error >= 0.8 rad, gap > 0.5 s between stage ticks (all shaping state cleared).
 DEVIATION to check: the user said a hard obstacle needs a LIVE reading, "not memory alone". I count the memory as hard when its remaining distance is below the hard floor (the lidar blind zone means a low box inside ~0.6 m is known only from memory; ignoring it for 1.5 s would walk into it). A memory above the hard floor is soft. Test: test_memory_inside_the_hard_floor_is_hard_but_a_memory_above_it_is_soft. Memory travel is integrated from the held command, so a held walk toward a remembered point is cut when the remaining distance reaches the floor.
3 Flip debounce (stage cap_flip_ticks 3, cap_flip_s 0.15): a soft open->0 cut needs both before the output drops (and the 1.5 s hold must have passed); after ANY cut (hard too) the release 0->open needs the same persistence ("release_hold"). Standing with a cut: no delay. Memory confirm (3 ticks/0.3 s) and turn_memory rules unchanged. turn_memory deadlock: below turn_memory_min_m (0.40) the slow turn (0.25 rad/s) is now allowed when the LIVE front is clear of the turn clearance, the memory is >= turn_memory_floor_m 0.25, the IMU heading is known, and at most turn_memory_close_s 15 s of such turning was spent on this memory (cumulative; 90 deg needs ~6.3 s at 0.25 rad/s, 15 s covers a gait delivering ~40%). Forward stays blocked by the stop distance; a live 0.35 m obstacle blocks forward AND turn. 0 = old rule.
4 Settle gate (executor): before a floored leg, yaw rate < 0.2 rad/s for 0.5 s (IMU gyro z via SensorFrame/TaskObservation.yaw_rate; fallback = localizer yaw difference) and heading error <= 0.175 rad (= creep tolerance); timeout 6 s -> task FAILED "settle gate: ... not walking". Keys settle_gate_hold_s (0 = off), settle_gate_yaw_rate, settle_gate_heading_tol_rad, settle_gate_timeout_s.
5 walk_hysteresis default ON in robot_runtime.yaml (start 0.3, continue 0.1, hold_s 1.5). Class default in GrootPlannerController stays off (unit tests); cli and sim take the yaml.
Config keys/defaults: robot_runtime.yaml groot.walk_hysteresis{enabled true,start_speed 0.3,continue_speed 0.1,hold_s 1.5}, groot.walk_start_floor true, obstacle_stage{walk_hold_s 1.5,cap_flip_ticks 3,cap_flip_s 0.15,hard_floor_m 0.30,hard_margin_m 0.05,turn_memory_floor_m 0.25,turn_memory_close_s 15}; autonomy.yaml executor{settle_gate_hold_s 0.5,settle_gate_yaw_rate 0.2,settle_gate_heading_tol_rad 0.175,settle_gate_timeout_s 6.0,walk_hold_s 1.5,walk_hold_hard_err_rad 0.8}. ObstacleStage CLASS defaults are off (1/0/0) like the memory confirm; cli.py / isaac session turn them on (RECOMMENDED_*), the yaml block overrides.
Safety reviewer must check: (1) the hold is the first place the stage returns MORE than it computed (never more than the request or the speed last allowed; runtime's out<=in defence still holds); (2) hard/soft split above, esp. memory-as-hard and hard_margin 0.05; (3) soft band is thin by design (0.332-0.432 m at 0.3 m/s); (4) a ramp start of 0.3 for a request below 0.3 raises that request for a few ticks (S1 / stage still clamp after); with S1 vx cap < 0.3 (g1_limits.yaml first-walk 0.2) it is clamped back and the controller stays IDLE as before; (5) controller hold raises 0.02-0.1 requests to 0.1 for <=1.5 s only if the guard did not limit them; (6) the runner's own Guard stop (PipelineRunner safety=stop) and the executor's blocked logic are NOT shaped (only the runtime stage is); (7) close slow turn: swinging hands vs a remembered point 0.25-0.40 m ahead that the live sensors cannot see; (8) STOP/HOLD/deadman/stand hold paths untouched; tests prove IDLE inside the same call/tick during a soft hold.
Unverified without the robot: whether SONIC keeps stepping at 0.1-0.3 m/s once walking (Jetson session: nothing below 0.3) - Monday gantry step 6 must confirm, else set continue_speed 0.3; the 1.5 s hold and 0.332 m hard floor vs real stop distance (stop_table is Isaac data); gyro z as yaw rate (pelvis frame, upright); 0.2 rad/s / 0.5 s settle numbers; the close-turn hand clearance; whether a start at 0.3 helps the real gait (the audit's 0.8-1.0 s settle time is unchanged). No Kit/Isaac run was made; sim scenarios will now behave differently (dead band 0.3, hysteresis, floor start).
Tests: baseline before edits: 2417 passed, 1 failed (test_r27_r28::test_gateway_status_carries_the_guard_detail, needs fastapi) + 3 collection errors (test_command_gateway, test_nav_api, test_service_with_real_planner: fastapi). See the final line below for the after-run.
AFTER the changes: tests/onboard + navmap + cpusim + simrobot = 2466 passed, 51 skipped, 1 xfailed (the only failure, test_r22_nav cross_track_trace, was my own test edit and is fixed; re-run of it and the 14 named safety/executor suites = 175 passed). Skipped for lack of fastapi/torch: test_command_gateway, test_nav_api, test_service_with_real_planner (collection) + test_r27_r28::test_gateway_status_carries_the_guard_detail; tests/export and the top-level tests/conftest.py-based files need torch (not run).

## 2026-11-28 four nav-review fixes (scratch copy work/humanoid_arc_fix/humanoid_arc_bme; patch work/humanoid_arc_fix/four_fixes.patch, NOT applied to the dev tree; no Kit run)
Apply (dev tree idle): cd /var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme && patch -p1 < /var/lib/sim-cache/work/humanoid_arc_fix/four_fixes.patch (dry-run was clean). Files: config/{autonomy,robot_runtime}.yaml; humanoid_arc_bme/{navmap/service.py, onboard/nav/obstacle_stage.py, onboard/pipeline/runner.py, runner_config.py, onboard/runtime/autonomy_main.py}; scripts/isaac/{c2g_sim.py, c2g_metrics.py NEW}; tests NEW test_nav_fixes.py (29), navmap/test_replan_remaining.py (6), test_c2g_metrics.py (5); 4 old tests edited only to pin the old behaviour (test_costmap_corridor, test_r22_nav, test_r27_r28: footprint_subtract_inflation=True; test_safety_review_fixes _p6_seen: memory_release_s=0).
1 Reference points (VERIFIED in code): camera distance_positive, lidar distance and the cost-map cell are all x ahead from the body axis; stage d_stop / hard floor use that axis distance for every source. Only the footprint cost-map term differed (raw - inflation 0.30). Now near = cell near edge (raw - resolution/2 = raw - 0.025), never farther than the real wall; key RunnerConfig.footprint_subtract_inflation (default False; True = old reading), autonomy.yaml runner.footprint_subtract_inflation. Sim wall test: camera d-0.00, lidar d-0.02, costmap d-0.05..d (one cell), old costmap d-0.30. Side effect: the RUNNER's own guard (d_margin 0.3) now stops a costmap obstacle at raw ~0.33, not ~0.6 (same as camera); the stage (d_stop 0.432 / ramp d_margin 0.5) still stops first. footprint mode is not the shipped default (inflated), sim c2g uses footprint.
2 Memory far-reading release (ObstacleStage): memory_release_s 3.0, memory_release_margin_m 0.15, memory_release_min_m 0.40 (camera blind_until 0.38 + 0.02; nearer = never released this way, only measured turn / back-away / expiry / operator CLEAR MEMORY), memory_travel_gain 0.75, attr measured_speed (None, not wired). Live reading = source's own reading (inf counts as far); any reading within memory+margin, a gap > 0.5 s, or rem < min restarts the clock. Travel: toward-memory keeps the full SENT command; back-away travel and the 'moved' clock count 0.75 of it (and min with measured_speed if set). HARD causes, 3-tick latch debounce, shaping fixes untouched. Keys also in robot_runtime.yaml obstacle_stage (configure() accepts them).
3 Navmap service: replan compared with the REMAINING previous plan (min of total and _remaining from the current pose). LITERAL 'shorter than remaining by 0.5' would still reject every detour (a detour is longer than what was left), so: if a lethal disc was painted, or trigger off-path, or jamb / stop near a known doorway -> allowed up to detour_max_m (1.5, new GoalConfig key) LONGER than remaining; nothing new on the map (memory-only stop, stuck, same path) -> must still be progress_min_m (0.5) SHORTER than remaining. A memory-only stop that fails that waits retry_wait_s and retries (max_retries 2, even if the robot moved) instead of FAILED at once. Paint skipped (event blocked_cells_skipped) when stop_detail limiting = memory (nearest_cell.source or guard.limiting), no live distance in guard.distances, or a costmap cell with n_points 0. Lidar stops (n_points 0 by contract) and reports without source still paint. max_replans 3, distance caps, persistent-stop rule unchanged.
4 c2g_sim.py cross-track via new c2g_metrics.py: max_cross_track_m = each trace point vs the plan ACTIVE at its time (last plan seen with sim_t <= t); new fields max_cross_track_vs_plan0_m, max_cross_track_vs_last_plan_m (the old number), cross_track_per_plan_m. A replan seen up to 0.5 s late (poll) is measured against the old plan for that gap (slightly larger value, conservative).
Suites in the scratch copy (python3 -B, no fastapi/uvicorn/torch): whole tests/ except tests/export + isaac smoke: 2523 passed, 51 skipped, 1 xfailed; not runnable here (missing fastapi/uvicorn): tests/test_registry.py, tests/navmap/test_nav_api.py, tests/navmap/test_service_with_real_planner.py, tests/onboard/test_command_gateway.py, and test_r27_r28::test_gateway_status_carries_the_guard_detail (the same, uvicorn). The named suites (safety_review_fixes, p6_review_fixes, stopdist_mode, guard_process, r22_nav, clearance_fail_closed, lidar_self_bands, memory_glitch_debounce, camera_waist_correct, command_shaping, facing_reference, navmap service) all pass.
Safety reviewer must check: (a) the costmap term is now OK to be 0.30 m farther: confirm d_stop 0.432 / hard floor 0.30 are measured from the same axis for the real camera/lidar mounts (the camera and lidar points are body-frame x, i.e. from the pelvis axis, not the body front: the mount offsets are still unmeasured); (b) the far-reading release treats a live inf as 'clear' for a memory >= 0.40 m: a low box in the real camera's view that the depth analysis misses (floor misfit, self-mask band) would be forgotten after 3 s - the lidar cannot back it up inside 1 m; (c) the 0.40 m min vs the blind_until ~0.38 m is sim/mount data, not measured on the robot; (d) a memory-only stop no longer closes the way in the planner, so the route may be tried again through the same place (bounded by retries 2, persistent-stop rule 3 stops/15 s, max_replans 3); (e) detour_max_m 1.5 is a judgment number; (f) runner-only users of footprint mode lose the extra 0.3 m at runner level.
Unverified without the robot / Kit: none of this ran in Isaac (unit and synthetic-wall tests only); real SONIC walking ratio (0.75 gain from the sim 0.77x); real camera blind zone and the lidar's ~1 m low-object blind zone; whether the 0.025 m half-cell is the right quantisation allowance on the real costmap; measured_speed is not wired from the runtime (no base-velocity source in the stage).
