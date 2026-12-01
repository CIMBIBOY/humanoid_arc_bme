# Experiments X2 / X4 / X5 (plan_review.md section c), 2026-11-26

All CPU only (nice -n 10), no Kit/GPU, nothing installed, no commits. Scripts and outputs: /var/lib/sim-cache/work/scratch_exp/{x2,x5}.
Python with mujoco 3.6.0 + onnxruntime CPU + numpy: the Sumo pixi env, used read-only with `-I` and PYTHONDONTWRITEBYTECODE=1:
`SUMO_PY=/var/lib/sim-cache/work/sumo_test/sumo/.pixi/envs/default/bin/python3`. No other venv here has mujoco; `.venv_sim`
(NVIDIA's sim env: tyro, pinocchio, unitree_sdk2py, cyclonedds) was never installed.

## X2: SONIC 16-case single-joint arm test in NVIDIA's MuJoCo model

**How it was run (important).** The real C++ deploy (gear_sonic_deploy/target/release/g1_deploy_onnx_ref) runs its encoder and decoder only through
TensorRT on the GPU (include/encoder.hpp, control_policy.hpp; ldd shows libnvinfer and libcudart). There is no onnxruntime path for them, so it
cannot run here under the CPU-only rule. Instead, scratch_exp/x2/sonic_mj.py ports the deploy's control tick to Python:
- **Weights:** the real release and sonic_v1_1 encoder and decoder ONNX files, run on onnxruntime CPU.
- **Inputs and outputs:** the observation layout, history, action scale, kp/kd, default angles and joint maps are all copied from
  g1_deploy_onnx_ref.cpp and policy_parameters.hpp. The input dimensions match the ONNX files (1762 or 1751, and 994).
- **Physics:** NVIDIA's sim2sim model and settings: scene_43dof.xml, 200 Hz physics, PD with the deploy's kp/kd every physics step, torque
  clipped to NVIDIA's motor_effort_limit_list.
- **Protocol:** identical to scripts/isaac/arm_balance_test.py:
  - stand 5 s, then rest = the measured upper-body pose;
  - targets are rest ±0.1 and ±0.3 rad on R shoulder pitch, R shoulder roll, R elbow and L shoulder pitch;
  - 1 s min-jerk ramp at 20 Hz updates, then hold;
  - the error is the mean over the last 2 s of a 6 s move.

**Deviations (inferred to matter little, not verified):**
- The motion reference is a static standing frame (the planner's seed context), not the planner's IDLE output. planner_sonic.onnx was not run.
- No DDS or thread timing. I checked sensitivity with a 1-tick (20 ms) action delay: counts changed by 0 to 3.
- The port was not cross-checked bit-for-bit against the GPU deploy. Its sanity evidence: it stands for every case with tilt change ≤2 deg, and the
  policy visibly compensates gravity sag.

**Results (N = 16 cases per variant, 1 run each; the sim is deterministic; std within the hold <1 mrad):**

| | within 0.02 rad | within 0.03 | max abs err | mean abs err | rest-hold err | falls | max tilt change |
|---|---|---|---|---|---|---|---|
| release, Isaac (gates/armbal_release.json) | 7/16 | | 0.209 | 0.045 | 0.175 | 0 | 1.4 deg |
| release, MuJoCo | **7/16** | 9/16 | **0.104** | 0.031 | 0.058 | 0 | 1.1 deg |
| release, MuJoCo, +1 tick delay | 6/16 | 9/16 | 0.105 | | | 0 | 0.8 deg |
| v1.1, Isaac | 6/16 | | 0.137 | 0.048 | 0.063 | 0 | 0.95 deg |
| v1.1, MuJoCo | **7/16** | 9/16 | **0.117** | 0.041 | 0.027 | 0 | 2.05 deg |
| v1.1, MuJoCo, +1 tick delay | 4/16 | 7/16 | 0.118 | | | 0 | 2.07 deg |

**Case agreement with Isaac:** signs agree in 10/16 cases for both variants. Pearson r is 0.49 (release) and 0.72 (v1.1). The same worst cases
appear in both sims: R shoulder roll +0.3 (MuJoCo −0.104 / −0.117, Isaac −0.098 / −0.137) and R elbow +0.3 / +0.1 (v1.1 MuJoCo −0.098 / −0.086).
Full table: scratch_exp/x2/compare.txt.

**Mechanism (measured in MuJoCo):**
- The policy's own PD target sits 0.04-0.26 rad beyond the goal. It is compensating the PD sag of the soft arm gains (shoulder kp 14.3 N·m/rad).
- The remaining error is under- or over-compensation: `policy_target_minus_goal_rad` and `pd_sag_rad` per case are in res_*.json.

**Verdict on the go threshold** ("offsets ≤0.03 rad in MuJoCo → the Isaac asset is wrong"): **not met**.
- The offsets are real SONIC behaviour: 7/16 within 0.02, worst about 0.10-0.12 rad, which is about 5-6 cm at the hand (using the notes' 0.1 rad ≈ 5 cm).
- The Isaac asset inflates the worst cases: release max 0.21 vs 0.10, and rest error 0.175 vs 0.058. So the Isaac numbers are pessimistic by about 2x at
  the tail, but they are not the cause.
- Decision 1 (stiff arms for manipulation) stands on sim evidence. The hardware day-1 test is still the decider.

Reproduce:
`cd /var/lib/sim-cache/work/scratch_exp/x2 && PYTHONDONTWRITEBYTECODE=1 nice -n 10 $SUMO_PY -I sonic_mj.py --variant release --out res_release.json`
(about 18 s wall). Variants: `--variant sonic_v1_1` and `--latency-ticks 1`.

## X4: Decoupled WBC in MuJoCo (run after the coordinator fetched the two policy files; sha256 verified)

**Harness:** scratch_exp/x4/wbc_mj.py, a headless CPU port (no torch, no pynput) of
decoupled_wbc/control/policy/g1_gear_wbc_policy.py and g1_decoupled_whole_body_policy.py.
- Observations: 86 values per frame, 6 frames oldest-first, zero-padded.
- Lower body: the policy's 15 outputs × 0.25 + defaults.
- Upper body: the commanded q goes straight to the motors.
- rpy_cmd: the torso orientation from FK of the commanded q. height_cmd defaults to 0.74.
- Deploy settings from control/main/teleop/configs/g1_29dof_gear_wbc.yaml: MOTOR_KP/KD for all 29 motors (shoulders 100/100/40, elbow 40,
  wrists 20), 200 Hz physics, 50 Hz control, motor_effort_limit_list.

**Assumptions and port gaps:**
- (1) g1_gear_wbc.yaml names policy/ft92.onnx and ft109.onnx, which don't exist. I followed the deploy config (configs.py:80): Balance.onnx
  when |cmd| < 0.05, otherwise Walk.onnx.
- (2) decoupled_wbc's own meshes are LFS pointers too. I used a scratch copy of its scene_43dof.xml / g1_29dof_with_hand.xml with meshdir set
  to gear_sonic's meshes. The two models are otherwise identical except for the feet (WBC: 4 spheres; SONIC scene: a box) and one camera.
- (3) No DDS, threads or interpolation policy. The test supplies the 1 s min-jerk ramp at 20 Hz itself, as in X2.
- (4) Arm start pose = SONIC's default arm pose (shoulder pitch 0.2, roll ±0.2, elbow 0.6), so the cases match X2.
- (5) Gravity compensation is off by default in the deploy (configs.py:140). It is optional on the real robot (g1_env.py:46). I ran it
  both ways; "on" uses MuJoCo qfrc_bias instead of pinocchio.
- (6) Walking N = 3 seeds per speed (±0.01 rad initial joint jitter), but the sim is so deterministic that the seeds agree to ±0.002 m/s.
  Treat it as N ≈ 1 per speed.

**Arm test (same 16 cases and protocol as X2; N = 16, 1 run each):**

| | within 0.02 | within 0.03 | max abs err | mean abs err | rest-hold err | falls | max tilt change |
|---|---|---|---|---|---|---|---|
| SONIC release (X2, MuJoCo port) | 7/16 | 9/16 | 0.104 | 0.031 | 0.058 | 0 | 1.1 deg |
| SONIC v1.1 (X2, MuJoCo port) | 7/16 | 9/16 | 0.117 | 0.041 | 0.027 | 0 | 2.05 deg |
| Decoupled WBC, no gravity comp (deploy default) | 5/16 | 7/16 | 0.093 | 0.041 | 0.017 | 0 | 0.81 deg |
| Decoupled WBC + arm gravity comp | **9/16** | **12/16** | 0.079 | **0.019** | 0.024 | 0 | 0.85 deg |

Per case: scratch_exp/x4/compare_x4.txt.
- **Without gravity comp:** the WBC errors are plain PD sag, sign-consistent: "+" cases go about −0.04 to −0.09 and "−" cases about +0.01 to +0.06.
- **With gravity comp:** all 8 "−" cases are within 0.001 rad. Every residual is on a "+" case (−0.02 to −0.08).
- **The large residuals are self-collisions** (diag_contact.py, measured): R elbow +0.3, L/R shoulder pitch +0.3 and R shoulder roll +0.3 leave
  the hand or thumb against the hip/thigh link (and the shoulder against the torso for roll). So they are an obstructed target, not a control
  error.
- **The same check on SONIC** (scratch_exp/x2/diag_contact_sonic.py): its worst cases have no contact (shoulder roll +0.3: −0.106; elbow
  +0.3: −0.055). Only its shoulder-pitch +0.3 cases touch the thigh. So X2's SONIC offsets are genuine policy offsets.
- **Inferred:** with gravity comp and a collision-free pose, the stiff arms of Decoupled WBC track to about 0.001 rad. SONIC can't be fixed this
  way, because its arm target passes through the policy.

**Slow walking (cmd vx for 10 s, then 0; speed = mean over the last 6 s of the walk):**

| cmd vx (m/s) | measured (m/s) | steps / 6 s | lateral drift (m per m) | yaw drift over 10 s | stop time (<0.03 m/s for 0.5 s) | stop distance | max tilt | falls |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 0.097 | 20 | −0.23 (−0.18 m total) | −10.5 deg | 0.9-0.95 s | 0.02 m | 7.8 deg | 0/3 |
| 0.15 | 0.139 | 20 | −0.19 | −8.7 deg | 1.65 s | 0.02 m | 8.7 deg | 0/3 |
| 0.20 | 0.180 | 20 | −0.17 | −8.4 deg | 1.6 s | 0.003 m | 8.4 deg | 0/3 |
| 0.30 | 0.265 | 19 | −0.10 | −4.6 deg | 1.7 s | 0.03 m | 7.8 deg | 0/3 |
| 0.40 | 0.355 | 19 | −0.10 | −7.9 deg | 1.3 s | 0.07 m | 8.0 deg | 0/3 |

- It **really walks at 0.1-0.2 m/s**: 90-97 % of the commanded speed, with no stepping in place. It steps at about 1.7 Hz at every speed; the
  same cadence is just shorter strides.
- It drifts to the right with a yaw drift of −5 to −10 deg per 10 s. That's open-loop, with no heading correction. It needs the DLIO
  cross-track and heading loop, as SONIC does.
- **Stopping:** the robot is effectively stopped at once (2-7 cm). Most of the 0.9-1.7 s "stop time" is the sway settling under the strict
  0.03 m/s criterion.
- **SONIC walking was NOT run in MuJoCo** (my port has no planner). For comparison, the Isaac SONIC numbers from the notes:
  - cmd 0.2 → 0.084 m/s, and stepping in place below about 0.3 (CONTINUE_HERE gate9; notes_sim nav: 0.145-0.189 commanded → stepping in place);
  - cmd 0.5 → 0.459 m/s (gate10);
  - STOP from 0.3 m/s took 1.2-2.2 s and 0.06-0.20 m (notes_sim S8, N=3).
  - That is a cross-simulator comparison, so it is indicative only.

**Walking sweep: normal, fast, sideways, turn** (res_walk2.json, walk_table.txt; 10 s of command, then 0, then 5 s).
N = 3 seeds per command, which agree to ±0.002 m/s and ±1 deg, so treat it as N ≈ 1. Definitions:
- Speed: mean over the last 6 s of the walk, along the start heading.
- Drift per 3 m: lateral offset ÷ forward distance × 3, uncorrected (yaw drift included).
- Stop time: from the 0 command until the pelvis speed stays below 0.04 m/s for 0.5 s (translation only).
- Tilt: pelvis tilt from vertical, maximum over the run.

| command | measured | drift per 3 m | yaw drift / 10 s | stop time (<0.04) | stop distance | max tilt | falls (of 3) |
|---|---|---|---|---|---|---|---|
| vx 0.1 | 0.097 m/s | −0.60 m | −10.5 deg | 0.85 s | 0.02 m | 7.8 deg | 0 |
| vx 0.2 | 0.180 | −0.41 | −8.4 deg | 1.5 s | 0.003 | 8.3 deg | 0 |
| vx 0.3 | 0.265 | −0.18 | −4.6 deg | 1.65 s | 0.03 | 7.7 deg | 0 |
| vx 0.5 | 0.449 | −0.32 | −7.2 deg | 1.3 s | 0.10 | 8.7 deg | 0 |
| vx 0.8 | 0.743 | −0.12 | −6.0 deg | 2.3 s | 0.22 | 11.1 deg | 0 |
| vx 1.0 | 0.942 | −0.08 | −3.9 deg | 3.2 s | 0.30 | 11.0 deg | 0 |
| vy +0.3 (left) | vy 0.191 (vx −0.015) | n/a | +18.4 deg | 1.0 s | 0.01 | 8.0 deg | 0 |
| vy −0.3 (right) | vy −0.205 (vx −0.056) | n/a | −34.7 deg | 1.0 s | 0.01 | 8.2 deg | 0 |
| wz +0.5 rad/s | +0.467 rad/s (drift <0.02 m/s) | n/a | (+265 deg turned) | 0.45 s | 0.02 | 8.2 deg | 0 |
| wz −0.5 rad/s | −0.505 rad/s | n/a | (−279 deg turned) | 0.9 s | 0.005 | 8.1 deg | 0 |

- Stable at every command: 0 falls in 30 runs, tilt ≤11 deg.
- **Forward speed:** 90-97 % of the command from 0.1 to 1.0 m/s, so the lag is a constant 3-10 %.
- **Drift:** always to the right. The worst is at slow speed (0.6 m per 3 m at 0.1, mostly from yaw drift); 0.08-0.32 m per 3 m at 0.5-1.0.
  It needs heading/cross-track closure (DLIO).
- **Sideways:** about 64-68 % of the command, with an uncommanded yaw of +18 / −35 deg per 10 s. vy is measured in the start frame, so the yaw
  biases it.
- **Turn:** tracks 0.47-0.50 rad/s.
- **Stop distance** grows with speed: 0.3 m from 1.0 m/s.

**SONIC next to it:** SONIC walking can't come from my X2 port, because walking needs planner_sonic.onnx and the planner's motion generation,
which I did not port. The numbers below are **Isaac** SONIC numbers from the notes, a different simulator:

| command | SONIC (Isaac) | source | Decoupled WBC (MuJoCo) |
|---|---|---|---|
| vx 0.15-0.2 | steps in place; 0.002-0.06 m/s in nav runs, 0.084 m/s in sonic_gate9 | notes_sim 78/86/312, CONTINUE_HERE 18 | 0.139-0.180 m/s |
| vx 0.3 (Move) | about 0.33-0.35 m/s after a 0.6 s ramp | notes_sim 245 | 0.265 m/s |
| vx 0.5 | 0.459 m/s, stop 0.135 m | CONTINUE_HERE 18 (gate10) | 0.449 m/s, stop 0.10 m |
| stop from 0.3 m/s | 1.2-2.2 s, 0.06-0.20 m (N=3); HOLD release 1.7-2.7 s | notes_sim 334 | 1.65 s, 0.03 m |
| lateral drift | 0.24-0.46 m per 2.15 m leg (≈0.33-0.64 m per 3 m) | plan_review / notes_sim S10 | 0.08-0.60 m per 3 m |
| vx 0.8 / 1.0, vy, wz | no measurement in the notes | | see table above |

**Base-height command (standing; steady pelvis z over the last 2 s of 6 s per step; one sequential run, N=1 per value):**

| height_cmd | 0.74 | 0.70 | 0.65 | 0.60 | 0.55 | 0.70 (back up) | 0.74 | 0.78 |
|---|---|---|---|---|---|---|---|---|
| pelvis z (m) | 0.747 | 0.697 | 0.631 | 0.570 | 0.526 | 0.695 | 0.747 | 0.761 |
| error (m) | +0.007 | −0.003 | −0.019 | −0.030 | −0.024 | −0.005 | +0.007 | −0.019 |
| max tilt in the step | 0.7 deg | 1.0 deg | 3.6 deg | 9.6 deg | 14.9 deg | 12.4 deg | 2.5 deg | 3.3 deg |

- It tracks within 3 cm over 0.55-0.78 m. The 90 % rise or fall time is 0.2-0.7 s. 0 falls.
- Tilt grows as it crouches: 10-15 deg peaks at 0.55-0.60 m, transient.

**Verdict vs the X4 go threshold** ("arm ≤0.02 rad, walks at ≤0.15 m/s with no stepping in place"):
- **Walking: PASS** (0.097 m/s at a 0.1 command, 0.139 at 0.15).
- **Arm: PARTIAL.** 9/16 within 0.02 with gravity comp (5/16 without). All misses are collision-obstructed "+" cases or +0.1 cases at
  −0.021 to −0.023. Without gravity comp it is worse than SONIC on count (5 vs 7), though with a smaller worst case.
- Against SONIC, WBC + gravity comp is better on every aggregate (9 vs 7 within 0.02, mean 0.019 vs 0.031-0.041, max 0.079 vs 0.10-0.12).
  Its remaining errors are explainable (gravity, contact) and fixable, where SONIC's are policy offsets.
- **Caveats:** sim only, and both are ports. The real-robot arm sag depends on the real gains and payload. Gravity comp needs a good mass
  model on hardware.

Reproduce (SUMO_PY as above, cwd scratch_exp/x4):
- `nice -n 10 $SUMO_PY -I wbc_mj.py --test arm [--gravity-comp] --out res_arm.json`
- `--test walk --out res_walk.json` (slow sweep)
- `--test walk --speeds 0.1,0.2,0.3,0.5,0.8,1.0 --cmds 0:0.3:0,0:-0.3:0,0:0:0.5,0:0:-0.5 --out res_walk2.json` (full sweep, about 6 min)
- `--test height --out res_height.json`
- Contacts: `$SUMO_PY -I diag_contact.py`
- About 1-3 min each on CPU.

## X5: stop-guard offline replay. NOT POSSIBLE with the recorded data (analysis of the logged decisions only)

Full detail: scratch_exp/x5/x5_results.json. Reproduce: `nice -n 10 /usr/bin/python3 -I /var/lib/sim-cache/work/scratch_exp/x5/x5_offline.py`.

**What is missing:**
- No depth frames and no lidar clouds were saved anywhere under humanoid_arc_data/pipeline_test.
- The MCAPs hold only /g1/state, /g1/cmd, /g1/events and /g1/transitions.
- So neither guard can be re-run.

**Measured from the logged 0.5 s traces vs sim ground truth:**
- The data: 22 runs, 41 scenarios (only s2 and s3 have traces), 46.3 m walked, all in one scene (house3-001208, no furniture).
- Camera-costmap guard: **62 stops, 36-49 false** (78-106 per 100 m, depending on the margin; the stop zone is ≤0.40 m ahead in the fitted profile).
- 0.5 s sampling makes that a lower bound.
- The false-stop cells are near-floor (z_max ≤0.15 m). 15 of 27 are the same body-frame cell, [0.375, −0.325].

**Not measurable:**
- **Lidar-only guard:** 0 samples while upright and walking. The 382 non-null lidar_d samples are all from fallen or stationary robots.
- **0.3 m box:** no test exists. The only intruder is a 0.45×0.45×0.9 m box (s6/s4), with no trace, and the costmap fused lidar points in, so the two
  guards were never isolated.

**Needed for a real X5:**
- Recorded guard-camera depth with intrinsics and extrinsics, Livox clouds, and DLIO or ground-truth pose, time-synced.
- ≥100 m of upright walking in more than one scene.
- Placed 0.3 m (and 0.15 m) boxes.
- Lidar kept out of the camera costmap.
- Ground truth that includes door leaves and intruders.
