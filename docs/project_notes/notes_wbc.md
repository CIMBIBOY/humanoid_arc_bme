# Decoupled WBC as a second whole-body controller (2026-11-26)

Labels: **[M: file]** measured, **[C: file]** read in code, **[I]** inferred. Nothing here moves hardware. No commits, nothing installed from the internet.

## 1. What was built (simulation only)

- `humanoid_arc_bme/isaac/wbc.py` (NEW): `WbcPolicy` (numpy + onnxruntime 1.23.2 CPU, 1 thread; 86-value obs x 6 frames, Balance if
  |cmd| < 0.05 else Walk, target = action*0.25 + default) and `WbcDeploy`, a lockstep controller with the same surface as the stand-in
  (`step(LowState, SimState, now) -> LowCmd`, `on_message`, `restart`, `status`, `running`). It reads the SAME planner/command messages
  groot_controller.py sends to SONIC: movement x speed -> body (vx, vy), `facing` -> heading loop on IMU yaw, mode 0 = IDLE -> Balance,
  `height` -> base height 0.55-0.78, `upper_body_position` (UPPER_BODY_JOINTS order, no reorder) -> arms straight to motors, waist -> torso
  rpy command; 1 s planner silence -> IDLE, 1 s upper-body silence -> arms ramp 1 rad/s to rest; `command stop` -> no more lowcmd; NaN -> fail
  closed. Gains/limits: g1_29dof_gear_wbc.yaml MOTOR_KP/KD, motor_effort_limit_list. 50 Hz control / 200 Hz physics (G1Sim), same Isaac asset,
  motor order = g1_layout.MOTOR_JOINTS. Inference 0.03-0.09 ms per call on this x86 box [M].
- Gravity comp (optional, HUMANOID_ARC_WBC_GCOMP=1): tau_g on the 14 arm motors = PhysX's generalized gravity force of the articulation at
  the measured configuration (`Articulation.get_generalized_gravity_forces`), clipped to the effort limits. That is the TRUE sim mass model
  (perfect; optimistic vs a real robot). NVIDIA uses pinocchio RNEA (v = a = 0) on its URDF, and only in its sim env (see 3.1).
- Waist integrator (OURS, default ON, HUMANOID_ARC_WBC_WAIST_I=0 = NVIDIA's plain path; sections 2.0, 2.4): corr += 2/s x (waist cmd -
  measured waist q), only while the stack commands the upper body, Balance runs and >= 2 s after the band release; held while walking; decays
  0.1 rad/s when released; |corr| <= 0.2 (HUMANOID_ARC_WBC_WAIST_CMAX).
- Start band (SIM ONLY, HUMANOID_ARC_WBC_BAND_S, default 2 s): after every (re)start the root is pinned, the motors PD-hold the start pose, the
  policy is off; then release + fresh history (NVIDIA's elastic band / our gantry). Stop holdoff: no turning in place for 1.5 s after the speed
  command goes to 0; standing heading deadband 0.10 rad on / 0.03 off (section 2.1).
- Selection: `HUMANOID_ARC_CONTROLLER=wbc` (or `--controller wbc`) in run_scenarios.py / nav_run.sh, pick_skill_sim.py / pick_run.sh,
  door_skill_sim.py / skill_run.sh, arm_balance_test.py, wbc_walk_test.py. SONIC stays the default everywhere it was. Under WBC the stack uses
  the plain `GrootPlannerController` (min_walk_speed 0, no SONIC reorder).
- Scripts: scripts/isaac/wbc_walk_test.py, wbc_start_diag.py (NEW), wbc_run.sh / wbc_batch1_arm.sh / wbc_queue2.sh / wbc_queue3.sh (NEW,
  /var/lib/sim-cache/work).
  CPU-only: scratch_exp/x4/waist_mj.py, waist_walk_mj.py (NEW).
- Edits to the sim engineer's files (minimal, all additive `wbc` branches): isaac/scenarios.py (WBC_PELVIS_HEIGHT_M 0.75 and the `wbc` branch in
  Bench: start pose, WbcDeploy, attach), scripts/isaac/run_scenarios.py, pick_skill_sim.py, door_skill_sim.py, arm_balance_test.py (`wbc` choice;
  arm test sends UPPER_BODY_JOINTS order to WBC), nav_run.sh (controller from the env, default sonic).
  pick_skill_sim.py (this session, WBC only: table + object parked 50 m away until the driver's own post-start re-placement; 2 lines, commented).
  Upper-body order: wbc_walk_test.py passes upper_body_order="ours" (onboard default became "sonic" at 13:57); ub_order_check.py ran before
  every Kit job of wbc_queue2/3 (all PASS).
- **onboard/**: NOT edited.

## 2. Results

### 2.0 Waist (MuJoCo, NVIDIA's model, CPU only) [M: scratch_exp/x4/res_waist*.json, res_waist_walk.json]
12 cases (waist yaw/roll/pitch +-0.1/+-0.3 rad, 1 s ramp, 6 s hold, arms at rest), 1 run each:
| variant | joint err <= 0.02 | <= 0.05 | max | falls | max tilt change |
|---|---|---|---|---|---|
| NVIDIA plain (rpy_cmd = FK(waist cmd)) | 1/12 | 7/12 | 0.121 | 0 | 2.9 deg |
| + constant pitch offset -0.075 in rpy_cmd | 1/12 | 7/12 | 0.117 | 0 | 1.9 deg |
| + integrator on measured waist q (KI 2/s, clip 0.3) | **12/12** | 12/12 | **0.007** | 0 | 2.3 deg |
- Plain path: rest pitch bias +0.065 rad (torso pitch +0.075 at rpy_cmd 0), roll gain ~0.5, backward pitch barely tracked (-0.1 -> -0.002).
- Walking 0.3 m/s 8 s with a held waist pose (3 poses; 2 seeds gave identical numbers, so N=1 per pose): integrator vs plain: same distance
  (1.79-2.04 m), 0 falls, max tilt 6.6-7.6 vs 7.2-7.6 deg, waist error while walking mean 0.043-0.045 vs 0.042-0.100 rad, after the stop
  0.003-0.009 vs 0.019-0.074. => integrator adopted in isaac/wbc.py (default on). All Isaac runs below have it ON.

### 2.1 Stand / walk in Isaac [M: gates/wbc_walk1.json, wbc_walk2.json, wbc_walk3d.json, wbc_walk3.json; 0 guard pauses]
Isaac 6.0.1, house3 spawn room, physics only, lockstep 200 Hz physics / 50 Hz control, the stack's GrootPlannerController (min_walk_speed 0),
command straight forward, facing held. No gravity comp in these runs.
- wbc_walk1 (first version): stands (pelvis 0.749 m, drift 0.008-0.011 m after 3 s) but START TRANSIENT 0.83-0.85 m, tilt 15 deg (the policy
  started cold while the robot dropped 5 cm from the 0.80 m spawn); walks at 0.3/0.5 hit the room wall (forward stopped at 2.07 m) = INVALID;
  the 3 reps were bit-identical (deterministic lockstep) = N=1. Fixes: 2 s band (root pinned, PD start pose, policy off: NVIDIA's elastic band,
  SIM ONLY), start-joint jitter 0.01 rad per start, walks capped at 2.0 m.
- wbc_walk2 -> stops at 0.3/0.5 took 3.4 s to never (0.55-1.15 m after the zero command). wbc_walk3d (diagnostic): the command was 0 but the
  heading loop's turn-in-place pulses (|wz| 0.15-0.35, err > 0.06 rad) switched the Walk policy on for 1.25-1.6 s of every stop. Fix: no turn in
  place for 1.5 s after the speed goes to 0 (unless |err| > 0.5 rad), standing deadband 0.10 on / 0.03 off.
- **wbc_walk3 (final, N=3 per speed, 0 falls):**
| cmd m/s | speed m/s (last 60 % of walk) | ratio | lateral per 3 m | yaw drift | stop time (< 0.04 m/s for 0.5 s) | stop dist | max tilt |
|---|---|---|---|---|---|---|---|
| 0.1 (10 s) | 0.084-0.085 | 0.84-0.85 | -0.22..-0.51 | -1.8..-2.8 deg | 0.75-0.9 s | 0.011-0.018 m | 8.3 |
| 0.3 (6.7 s) | 0.192-0.232 | 0.64-0.77 | -0.04..-0.17 | -1.5..+2.1 | 1.6 / 3.1 / 1.65 s | 0.015 / 0.558 / 0.036 | 12.4 |
| 0.5 (4 s) | 0.330-0.399 | 0.66-0.80 | -0.15..+0.16 | -5.1..+6.2 | 1.2 / never / 2.7 s | 0.078 / 1.809 / 0.581 | 11.7 |
  Starts (N=3): transient 0.08-0.12 m (was 0.83), max tilt 7.8-8.1 deg, drift 0.007-0.016 m after 3 s, pelvis 0.746-0.749 m.
  Outliers: 0.3 rep1 = a heading correction after the holdoff (0.8 s of Walk); 0.5 rep1 = Balance only (Walk 0.05 s) yet 1.8 m and never still:
  cause NOT found (the room's wall is ~2.9 m ahead of the spawn: 1.32 + 1.81 m; not proven). 0.5 rep2 0.58 m with 0.7 s of Walk (heading).
  Speeds are below MuJoCo's 90-97 % [I: partly the short 4-6.7 s walks (acceleration inside the window), partly Isaac contact/asset]. Still 0.1 m/s
  = 0.085 m/s real walking (no stepping in place), unlike SONIC (floor ~0.3 m/s, notes_sim.md).

### 2.2 Arm 16 cases in Isaac (arm_balance_test.py protocol, as X3) [M: gates/wbc_armbal_nog.json, wbc_armbal_g.json; 0 pauses]
| controller | <= 0.02 rad | <= 0.03 | max | mean | falls | max tilt change |
|---|---|---|---|---|---|---|
| SONIC baseline (X3, notes_sim.md) | 7/16 | - | 0.196 | - | 0 | 1.4 deg |
| SONIC + arm override (X3) | 3/16 | - | 0.166 | - | 0 | 1.63 |
| WBC, no gravity comp | 9/16 | 10/16 | 0.066 | 0.024 | 0 | 0.59 |
| WBC + gravity comp (PhysX model) | **10/16** | **12/16** | **0.044** | **0.018** | 0 | 0.48 |
- Errors are sign-consistent (+ steps -0.017..+0.007, - steps +0.013..+0.044 with comp): residual sag / [I] the rest-pose drift (rest_pose_err
  0.048 / 0.089 rad incl. the waist). armbal_nog ran without the band, armbal_g with it (both measure after 5 s standing).
- Walk with an arm pose held (0.4 m/s 4 s, 3 runs): only the FIRST walk is valid (1.16-1.17 m; arm error median 0.05 / 0.09 rad, max 0.06 / 0.11,
  tilt change 3.9 / 6.2 deg, no fall); runs 2-3 moved 0.03-0.74 m: the robot reached the room wall (same cause as wbc_walk1) [I: this probably
  also explains X3's "only the first of 3 walks moved"].
- Upper-body order: scripts/isaac/ub_order_check.py PASS for sonic / standin / wbc (gates/ub_order_wbc_check.json) before the onboard reorder move.

### 2.3 First nav / pick / push batch (wbc_nav_1..3, wbc_cup_s1..6, wbc_push_s1..6; 14:22-14:38, 0 guard pauses) - SUPERSEDED
Ran with gravity comp ON and the waist integrator ALWAYS on (clip 0.3). Kept for the record:
- nav (N=3): S1 3/3, S2 3/3, S3 0/3 (stack commands 0 from 0.6 m before the doorway: speed_capped / guard distance 0.43-0.48 m on jamb points
  z 0.2-1.25 m; the controller is not involved), S10 0/3 (4/7 commands done in 2/3 runs; both 2.15 m Moves 'arrived' 2.03-2.05 m in ~10 s;
  the Move through the open door stalls like S3, or 'blocked').
- cup (N=6): 0/6, 4/6 'out of reach' at plan, 1 waist_roll limit, 1 pelvis tilt 20.8; start shift 0.37-0.62 m, pelvis height at plan 0.31-0.75 m
  = the robot was not standing when the skill planned. INVALID as a controller test, see 2.4.
- push (N=6): 0/6, 0 falls, max tilt 7.5-7.7 deg; walked to the stance 6/6; failures waist near limit 3/6 (roll 0.19-0.2, yaw 0.455-0.47),
  pregrasp timeout 12 s 3/6 (same classes as SONIC sk5 / stand-in x1r).

### 2.4 Start diagnostics (scripts/isaac/wbc_start_diag.py, pick driver's start replicated; N=1 each) [M: gates/wbc_diag1..8.json]
| run | table | gravity comp | waist integrator | result after the 2 s band |
|---|---|---|---|---|
| diag1 | at start | on | always, clip 0.3 | steps BACK 0.85 m in 4 s, corr pitch -> -0.25 |
| diag2 | none | on | always, 0.3 | back 0.5 m |
| diag3 | none | off | always, 0.3 | stands (0.04 m) |
| diag4 | none | on | off | stands (0.04 m) |
| diag5 | at start | on | always, clip 0.10 | back 0.63 m |
| diag6 | at start | on | gated (final) | back 0.65 m (corr 0) |
| diag7 | placed at 4 s (as the driver) | on | gated | stands until 4.0 s, then SHOVED 0.8 m back, tilt 13.5 |
| diag8 | placed at 4 s, --edge 0.045 | on | gated | 0.05 m at the placement, then still |
- Two causes: (1) gravity comp + an always-on waist integrator during the release transient winds the torso-pitch command back and the Balance
  policy steps backward -> integrator now GATED (only while the upper body is commanded, Balance, >= 2 s after release; decays 0.1 rad/s when
  released; clip 0.2). (2) the pick harness's table: with --edge 0.11 its near edge is 0.163-0.165 m ahead of the pelvis, and the rest-pose hand
  tool points are 0.163 m ahead at ~0.70 m height (G1ArmKinematics.fk of SONIC's default arms) = INSIDE the 0.76 m solid block. Stand-in arms
  rest at 0 (hanging) and miss it. [I] SONIC (same rest arms) probably hit it too in pk3_* (shifts up to 0.85 m, tilt 20-30): told the sim agent.
  WBC cup runs below use --edge 0.045 (near edge 0.23 m, cup 4.5 cm inside it) and park the table until the driver's re-placement.
- Offline (CPU, PickObjectSkill.start with WBC's start pose, pelvis 0.72-0.788, pitch +-1.5 deg, waist pitch +0.065): plan OK in 8/8 -> the
  'out of reach' was the shoved robot, not WBC's joint state.

### 2.5 FINAL controller (band, stop holdoff, gated waist integrator clip 0.2, arm gravity comp ON), 0 guard pauses in every run
Gates: wbcf_walk, wbcf_cup_s1..6 (+ wbcf_cupnoi_s1), wbcf_push_s1..6, wbcf_nav_1..3 (14:5x-15:3x). Lidar mount = the new default (inverted);
SONIC's nav numbers were taken with the old upright mount (comparison caveat).
- **Walk** (wbcf_walk, N=3 per speed, 0 falls): 0.1 m/s -> 0.088-0.089 (88-89 %), stop 0.75 s / 0.007-0.018 m, lateral -0.41..-0.46 per 3 m;
  0.3 -> 0.185-0.239 (62-80 %), stop 0.5-1.05 s / 0.025-0.034 m; 0.5 -> 0.327-0.404 (65-81 %), stop 1.35 s / 0.08 m, 4.5 s / 0.64 m and once never
  (1.41 m, the same unexplained 0.5 m/s outlier as in wbc_walk3). Starts 3/3: transient 0.075-0.116 m, drift 0.009-0.019 m, pelvis 0.746-0.749.
- **Pick cup_table** (N=6, --edge 0.045, see 2.4): strict success **0/6**, 0 falls, max tilt 7.0-7.9 deg, start shift 0.027-0.034 m. 6/6 planned and
  reached APPROACH (pregrasp done in 3.3 s), 6/6 aborted in approach on 'waist_roll near its limit' (0.192-0.196 rad). The measured waist roll
  swings ~0.0 <-> 0.16 rad between 0.25 s samples during the approach and yaw creeps 0.2 -> 0.36; the same with the integrator OFF (wbcf_cupnoi_s1:
  approach at 9.2 s, same abort at 0.193). Cause (policy torso tracking vs the skill's closed-loop waist commands) NOT determined: the commanded waist
  is not logged.
- **Push door** (N=6, --vary seeds 1-6, grasp_1): success **0/6**, 0 falls, max tilt 8.0-9.5 deg, door max 0-1.3 deg. Final phases: release 4,
  home 1, retreat 1. Aborts: waist yaw/roll within 0.02 of its limit 5/6 (yaw 0.455-0.46, roll 0.198-0.202), arm error 13.6 cm 1/6, 'hand not aligned
  with the bar: 1.6 cm across after 2 s' 1/6 (the furthest: alignment check before the close).
- **Nav** (N=3, nav_run.sh with HUMANOID_ARC_CONTROLLER=wbc, footprint + nav permit + d435, 4 starts each 0 falls, transient 0.0):
  S1 **3/3** (drift 0.038 m), S2 **3/3** (goal error 0.036-0.056 m), S3 0/3 (stack stop 0.22-0.57 m before the door plane: obstacle_stop on the
  jamb or speed_capped), S10 0/3 (4/7 commands done in 3/3, the 2.15 m Moves arrive; stalls in the Move through the open door like S3).
  The 3 runs are near-identical (deterministic lockstep), so N=3 here is weaker than 3 independent trials.

### 2.6 Comparison (same drivers; numbers for SONIC / stand-in from notes_sim.md)
| test | SONIC | stand-in (AGILE) | Decoupled WBC (final) |
|---|---|---|---|
| walk 0.1 m/s | steps in place (floor ~0.3) | - | 0.088 m/s, stop 0.75 s |
| walk 0.3 / 0.5 m/s | walks (0.24-0.30 in nav) | - | 0.19-0.24 / 0.33-0.40 |
| arm 16 cases <= 0.02 rad | 7/16 (max 0.196) | (tracks 0.3-0.5 cm in skills) | 10/16 (max 0.044) with comp, 9/16 without |
| nav S1 / S2 / S3 / S10 | 6/6, 2/6, 0/6 (N=6), 0/3 | - | 3/3, 3/3, 0/3, 0/3 |
| STOP/HOLD from a walk | 1.2-4+ s (S8) | - | walk test 0.5-1.35 s typical, outliers 4.5 s / never at 0.5 m/s |
| pick cup (N=6) | 0/6, pregrasp waist/tilt aborts, tilt 11.6-30.5 [table/hand intersection, 2.4] | 0/6, close reached 2/6 | 0/6, approach 6/6, waist-roll abort 6/6, tilt <= 7.9 |
| push door (N=6) | 0/6 (sk5), pregrasp/approach | 0/6, open 2/12 incl. pull (x1r) | 0/6, waist-limit 5/6, tilt <= 9.5 |
Verdict [I]: WBC is the better base for slow positioning (real walking at 0.1 m/s, quick stops, S2 3/3) and for the arms (tighter, stiffer),
and it removes the SONIC 0.3 m/s floor. It does NOT yet make pick or push succeed: the next blocker is the waist (soft, oscillating roll under
the skills' commands, aborts on the limit check). Next: log the commanded waist in the drivers, then either a stiffer waist mode (waist motors
taken out of the policy, like the arms - untested and a change to NVIDIA's design) or keep the skills' waist away from roll/yaw limits.

## 3. Real robot: design note ONLY (nothing implemented that can move hardware)

### 3.1 NVIDIA's real-robot path, as shipped [C: GR00T-WholeBodyControl/decoupled_wbc]
- Entry point: `control/main/teleop/run_g1_control_loop.py --interface real`, inside NVIDIA's docker image (`docker/run_docker.sh`), host on the G1
  network with static IP 192.168.123.222. 50 Hz loop (`ControlLoopConfig.control_frequency`): `env.observe()` (rt/lowstate via unitree_sdk2)
  -> `wbc_policy.set_observation` -> goal from the ROS 2 topic CONTROL_GOAL_TOPIC (teleop policy / PICO / our adapter) -> `get_action` ->
  `env.queue_action` (rt/lowcmd with MOTOR_KP/KD of g1_29dof_gear_wbc.yaml).
- Operator keys: `]` activate the policy, `o` deactivate (the lower body then commands the measured q: "hold where you are", NOT damping),
  `9` release/hold (elastic band, sim), w/s/a/d/q/e velocity steps of 0.2, z zero, 1/2 height +-0.1.
- Goal message keys: `target_upper_body_pose` (arms + hands; waist too with `enable_waist`), `navigate_cmd` (vx, vy, wz body frame),
  `base_height_command`, `target_time` (an interpolation policy ramps the upper body; `upper_body_joint_speed` default 1000 rad/s = no limit).
  Teleop-mode timeout: no goal for 1 s -> a safe goal is injected (nav cmd to 0, upper body interpolation reset).
- Safety in NVIDIA's code: `JointSafetyMonitor` (arms 6 rad/s, fingers 50 rad/s; position limits warn only). A velocity violation sets
  kp = 0, tau = 0 and shuts the system down: **the robot goes limp and falls** [C: control/envs/g1/utils/joint_safety.py:368, :439-446].
  Keyboard e-stop kills the tmux session (no damping command of its own) [C: control/utils/keyboard_dispatcher.py:219-244].
- Gravity compensation on the real robot: the flag exists (`enable_gravity_compensation`, `gravity_compensation_joints` default arms), but
  `G1Env.queue_action` sends `body_tau = 0` [C: control/envs/g1/g1_env.py:216-229]; the pinocchio tau_g is only added in the robocasa sim env
  [C: control/envs/robocasa/sync_env.py:244-275]. So **on hardware NVIDIA ships no working arm gravity comp**; we would have to add it.
- Policy files: Balance.onnx / Walk.onnx (each 1.9 MB, ~0.47 M params, MLP estimator 516->256->256->35 + actor 121->512->256->256->15,
  ops Gemm/Elu/Clip/Concat...). Licence: NVIDIA Open Model License (file next to the weights). onnxruntime CPU: 0.033 ms per call on this
  x86 box, 1 thread [M: measured here]. On the Jetson Orin CPU [I]: < 0.5 ms, no GPU/TensorRT needed (unlike SONIC's encoder/decoder).

### 3.2 What our deployment would need
1. **Process**: one WBC process on the Jetson, our own minimal port (isaac/wbc.py's `WbcPolicy` is numpy + onnxruntime only and was checked
   bit-exact against the MuJoCo port of NVIDIA's code), NOT NVIDIA's docker/ROS 2 stack (heavy, x86 docker image, keyboard-driven). It must:
   read rt/lowstate (unitree_sdk2, after the vendor motion service is released, as for SONIC), run at 50 Hz with a real-time loop, write rt/lowcmd
   with CRC, and accept the SAME ZMQ planner/command messages the stack already sends to SONIC (groot_controller.py), so the onboard stack needs
   no change for the base and arms. Alternatively run NVIDIA's `run_g1_control_loop.py --interface real` and write a small bridge
   (our planner message -> CONTROL_GOAL_TOPIC); quicker to trust, harder to run on the Jetson [I].
2. **Joint order**: WBC motor order = Unitree G1 29-DoF motor order = onboard g1_layout.MOTOR_JOINTS (legs L, R, waist, left arm, right arm)
   [C: wbc_mj.py MOTOR_NAMES, g1_layout.py]. The upper-body field must be sent in UPPER_BODY_JOINTS order, NOT SONIC's interleaved
   UB_ORDER_MOTOR (isaac/sonic.py reorders only for SONIC). One wrong order = an arm thrown across the body: day-1 wiggle test (0.05 rad) per joint.
3. **Safety layer / limits changes (onboard, owned by the robot-code agent; NOT changed by me)**:
   - WBC walks at 0.1-0.2 m/s (Isaac numbers in section 2). The SONIC-specific gait floor must become a per-controller parameter:
     `config/autonomy.yaml executor.min_walk_mps: 0.3`, `config/door_skill.yaml min_walk_mps: 0.30`, `GrootPlannerController(min_walk_speed)`,
     the gateway text "walk at SONIC's minimum walking speed" (command_gateway.py:342/357) and the nav permit / accept_relaxations path that exists
     only to exceed S1's 0.2 cap. With WBC: floor 0 (executor), door skill min_walk ~0.10-0.15 (it is also the skill's "slow" speed, so 0 would
     stall it: door.py:1078/:1176), no permit needed for 0.2 m/s Moves. Keep the permit code for SONIC; select by a `controller:` key.
   - S1 base limits (vx 0.2, validated_on_robot false) can stay for WBC; they were too low only for SONIC.
   - Arm joint-target path: WBC writes the arm targets straight to stiff motors (kp 100/100/40/40/20). The S1 rate limit in
     `clamp_joint_targets` becomes the ONLY arm speed limit (NVIDIA's interpolation default is unlimited): keep it <= 1 rad/s and make the
     WBC process clamp too (defence in depth). Torque limit = motor_effort_limit_list.
   - Waist: with `enable_waist` the waist command goes in as a torso orientation command (policy-tracked, not stiff); the S1 waist
     placeholders (+-0.26 roll/pitch) still apply.
4. **HOLD / STOP mapping** (must stay safe):
   - HOLD released / deadman lost / stack STOP / disarm -> the stack sends IDLE planner messages (groot_controller.on_disarm, 1 s burst) ->
     WBC: navigate_cmd 0 -> Balance policy stands; arms: last commanded targets are dropped after 1 s and ramp (1 rad/s) to the rest pose.
     Planner silence 1 s -> IDLE by itself (same timeout as SONIC / NVIDIA's teleop timeout).
   - Emergency: `command stop` (allow_control_stop) -> the WBC process exits -> no lowcmd. On the G1 what the motors do then is UNKNOWN
     (same open item as SONIC). Prefer a defined damping command (kp 0, kd ~2-5 on all motors, robot sinks) from the WBC process itself,
     tested on the gantry, plus the vendor remote's damping (L2+B) as the independent path.
   - Do NOT copy NVIDIA's "velocity violation -> kp=0" into autonomy without a gantry; replace with: freeze arm targets at measured q,
     stand (Balance), alert. A limp robot is a fall.
   - `o` semantics (lower body commands measured q, no policy): useful as "freeze" only on the gantry.
5. **Gravity compensation mass model**: tau_g for the 14 arm joints from the URDF (pinocchio RNEA with v = a = 0, as NVIDIA's sim; or a
   numpy RNEA over the arm chain only: shoulder -> wrist -> Dex3 hand). Needs: the Dex3 hand mass (0.6-0.7 kg per hand in the URDF, unverified),
   any payload (cup 0.3 kg) as an option, and a CLIP to <= 50 % of the motor effort limit so a model error cannot drive an arm. In sim it was
   computed by PhysX from the true model (optimistic). Day-1: measure the steady PD torque (kp x sag) at rest with comp off, compare to the model.
   Implementation plan: pinocchio is the simplest path (NVIDIA's code already calls `robot_model` RNEA; aarch64 wheels exist on conda-forge,
   install NOT done, tell the main session first). Fallback: a 40-line numpy RNEA over the two 7-joint chains (torso -> hand), with the torso
   orientation taken from FK of the measured waist and the pelvis IMU, since gravity direction matters. Ramp the comp in over 2 s at activation,
   drop it to 0 on STOP/damping, and never feed it while the policy is inactive.
6. **Deadman**: unchanged in the stack (hold-to-run heartbeat >= 5 Hz, owner-only). WBC side: the 1 s planner timeout is the second line;
   add a lowstate watchdog (stale > 100 ms -> stop publishing / damp) inside the WBC process, as the SONIC deploy has (500 ms) [C: CONTINUE_HERE].
8. **Waist**: NVIDIA's plain path tracks the waist command softly and with a bias (MuJoCo [M]: 1/12 within 0.02 rad, max 0.12, +0.065 rad
   pitch at rest). Our skills' IK assumes the commanded waist, so the hand would be off by ~0.1 rad x 0.4 m = 4 cm. Use the waist integrator
   (lowstate waist q only, KI 2/s, |corr| <= 0.3 rad, reset on every (re)start and on HOLD/STOP); on the robot additionally freeze it when the
   waist torque saturates or the joint is within 0.05 rad of its limit, and log corr (a growing corr = model/contact problem). Day-1 test 3b.
9. **Controller selection on the robot**: one key (`controller: sonic|wbc`) read by the runtime at start, that picks (a) the planner message
   upper-body order (SONIC: UB_ORDER_MOTOR reorder; WBC: none; since 2026-11-26 13:57 this exists onboard as
   GrootPlannerController(upper_body_order="sonic"|"ours"), config robot_runtime.yaml groot.upper_body_order, DEFAULT "sonic": a WBC deployment
   MUST set "ours", and its day-1 wiggle test is the check; in sim session.py defaults to "ours" for stand-in/WBC and
   pick/door/walk drivers pass it), (b) executor.min_walk_mps / door_skill min_walk_mps / GrootPlannerController
   min_walk_speed (SONIC 0.3; WBC 0 for the executor, ~0.10-0.15 for the door skill's "slow"), (c) whether Moves need the nav permit /
   accept_relaxations (SONIC yes when > S1's 0.2 cap; WBC no), (d) pelvis_height_m for perception (SONIC 0.788, WBC measured in Isaac, see 2).
   Never switch while armed; restart the control process.
7. **Jetson inference**: two small MLPs, onnxruntime CPU, 1 thread, pinned core, SCHED_FIFO for the 50 Hz loop; log loop jitter. The
   wall-clock stall sensitivity seen with SONIC (falls at 80 ms stalls every 0.17 s) is UNTESTED for WBC: test with injected stalls in sim first.

### 3.3 Risks
- **Waist under manipulation** (Isaac, 2.5): the measured waist roll swings ~0.16 rad during the pick/door approach with or without our integrator;
  the skills then abort on the joint-limit check (12/12 cup+push runs ended on waist/arm checks). On hardware a waist oscillation near its
  limit is a mechanical risk: keep the abort, log commanded vs measured waist, test the 12-case waist protocol on the gantry first (3.4 / 3b).
- **Stop at 0.5 m/s**: 1 of 3 sim stops at 0.5 m/s never came to rest within 5 s (1.4-1.8 m, Balance policy, cause unknown): cap WBC Moves at
  0.3 m/s until measured on the robot.
- **Sim-only evidence**: every WBC number is from MuJoCo (NVIDIA's model) and Isaac (our asset, armature 0.03/0.001, implicit PhysX PD).
  Neither is the real robot. Policy trained in an unknown simulator; real-robot performance of these exact files is only NVIDIA's claim.
- **Limp-on-violation** in NVIDIA's safety monitor (above) -> fall. Replace before use.
- **Arms are stiff and fast**: straight-to-motor targets with kp 100 at the shoulder: a wrong joint order, a bad IK solution or a target jump
  hits at full PD force (no policy smoothing). Risk to people near the arm and to the hand on a door. Rate-limit + torque clip mandatory.
- **Gravity comp model error** (hand mass, payload, cable drag) -> steady arm offset or drift; wrong sign -> the arm pushes down/up hard.
- **Drift**: WBC drifts right / yaws (MuJoCo: 5-10 deg per 10 s open loop); our wrapper closes the heading on the IMU yaw, the stack's DLIO
  cross-track law is still needed (unmeasured on hardware).
- **Door / contact**: the WBC policy was not trained for pulling a door; arm loads go straight into the base (no whole-body force handling).
- **Two controllers to maintain**: the stack must never send SONIC-order arm fields to WBC or vice versa; mode switch only while standing,
  disarmed, with a full restart of the control process.
- **Policy switch Balance <-> Walk at |cmd| = 0.05**: tiny heading corrections can toggle policies (our wrapper uses a deadband); on the real robot
  the switch transient is unmeasured.
- **Licence**: NVIDIA Open Model License for the weights (check the terms for a university demo; not reviewed by me).

### 3.4 Day-1 measurements (gantry, two people, vendor remote in hand)
1. Boot, `]`-equivalent activation on the gantry, stand 60 s: pelvis height vs the 0.74 command, tilt, joint temperatures, loop jitter.
2. Joint order: each of the 17 upper-body joints +0.05 rad, one at a time, watch which one moves.
3. Arm 16-case test (same protocol as sim: +-0.1/+-0.3 rad, 1 s ramp, 6 s hold) with gravity comp OFF, then ON: steady error, pelvis tilt.
   Plus the steady PD torque at rest (comp off) vs the model's tau_g per arm joint (validates the mass model).
3b. Waist 12-case test (yaw/roll/pitch +-0.1/+-0.3, as scratch_exp/x4/waist_mj.py) with the integrator OFF then ON: joint error, corr, tilt.
4. Walk on the gantry then free on a taped line: 0.1 / 0.2 / 0.3 / 0.5 m/s x 3: speed, lateral drift per 3 m, yaw drift, stop time and distance.
5. STOP / HOLD release from 0.3 m/s x 3 each: time to still, distance (sim bound 1.0 s).
6. Height command 0.74 -> 0.65 -> 0.74 (pelvis z, tilt).
7. Policy timeout: kill the stack's sender while standing and while walking at 0.2 m/s: does it stop within 1 s.
8. Emergency path: the WBC process's damping command and the vendor remote damping, from standing, on the gantry.
