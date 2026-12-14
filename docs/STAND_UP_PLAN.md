# Standing up and sitting down: what exists, what is unknown, a test plan (2026-12-10)

Nothing here has been run. No robot was touched. Status tags: READ = read in code/docs this session, UNVERIFIED = a guess, NOT FOUND = searched, absent.

## 1. What exists

**SONIC (what walks the robot now)**
* The planner modes we use: slow walk, walk, run, idle, crawling (hand / elbow), squat (IDEL_SQUAT, mode 4), kneel (mode 6). READ (planner code, notes_sim.md).
* Squat in Isaac, N=1: pelvis 0.55 m for 5 s with a steady 14-15 deg forward lean, stood up again, no fall (notes_sim.md "SONIC squat test").
* Stand up from the floor or from a chair as a planner mode: NOT FOUND (README, docs, deploy sources).
* The README shows "Getting Up" only as a TELEOP demo (a person's motion is tracked by the whole-body policy). That is motion tracking of a human reference, not something we can ask for by name. We have no tool here that feeds SONIC a reference motion.
* Our own notes say "SONIC cannot get up after a fall" (docs/onboard.md line ~223); the source of that statement is not recorded here.

**The vendor's high-level controller (Unitree locomotion service, RPC service `sport`)** READ in two places that DISAGREE in part (checked by the Opus review, 2026-12-10):
* C++ SDK `include/unitree/robot/g1/loco/g1_loco_client.hpp` lines 184-194: 0 ZeroTorque, 1 Damp, 2 Squat, 3 Sit, 4 StandUp, 500 Start (walking). No 702 or 706 there.
* Python SDK `external_dependencies/unitree_sdk2_python/unitree_sdk2py/g1/loco/g1_loco_client.py` lines 76-93: Start = 200 (not 500), Squat2StandUp = 706, Lie2StandUp = 702, Sit = 3, StandUp2Squat = 706 (the SAME id as Squat2StandUp: what 706 does depends on the robot's current state). docs/robot-inventory.md line 75 repeats the Python list.
* So which ids this robot's firmware accepts is UNVERIFIED; S0 below must read them before anything is commanded. What each does exactly on the G1 is UNVERIFIED (names only).
* The vendor controller and SONIC cannot both drive the legs: SONIC publishes `rt/lowcmd` in "debug mode" (vendor motion service released through the MotionSwitcher), the FSM ids above only work while the vendor service runs. READ (low-level examples loop `ReleaseMode()` before publishing). So a vendor stand-up is a hand-over: SONIC off -> vendor service on -> stand-up -> vendor off -> SONIC start again. SONIC's own deploy does the first step itself at start-up (`g1_deploy_onnx_ref.cpp` lines ~2316-2323: a `CheckMode` / `ReleaseMode` loop with 5 s sleeps, so the vendor service is switched off). The reverse step (giving control back to the vendor service after SONIC stops) is not in any script we have: UNVERIFIED how, on this robot.
* Remote shortcuts quoted second-hand (xr wiki): L2+B damping, L2+UP locked standing, R1+X regular mode. UNVERIFIED on this firmware.

**Chair:** nothing for sit-to-stand from a chair in the vendor FSM list or SONIC planner. Sit (3) is probably sitting down on the floor (UNVERIFIED). A chair stand-up is a research task (contact with the seat, arms on knees or the seat, a reference motion), not a command.

## 2. What I recommend

1. **Do not build chair stand-up for Friday.** Nothing to build on.
2. **Ground / squat recovery through the vendor commands is the realistic route**, as an OPERATOR action (typed confirmation, you at the robot), never started by a model or by navigation: SONIC stopped -> vendor `Squat2StandUp (706)` or `Lie2StandUp (702)` -> SONIC started again with the normal start procedure. Sit down: vendor `Sit (3)` / `StandUp2Squat (706)`.
3. Safety rules that must hold afterwards, in the runtime: while the robot is not standing in SONIC (sitting, squatting, lying, vendor service active) the runtime refuses every walk/arm/nav command and says why; after a stand-up it needs a fresh arm + release + hold (same as after the push guard stops).
4. The push guard and the obstacle guard do not cover these motions. A person near the robot during them is outside the safety layer: keep people out of 2 m.

## 3. Test plan (each step needs your OK first; you at the robot, the vendor remote in hand with its damping combination known; HARD, flat floor (not a mat or carpet: the vendor get-up is destabilised by soft ground), 2 m clear all round; nothing else connected to the robot)

* **S0 read-only (no motion):** with the vendor service running, ask `GetFsmId`, `GetFsmMode`, `GetStandHeight` and note the numbers while the robot stands, squats (by remote), sits (by remote if you do it). Records which ids the firmware reports. Reads only.
* **S1 hand-over check:** does the project's SONIC start/stop leave the vendor service in a state where a vendor command works afterwards, and the other way round? Tested with the robot ON ITS STAND (feet off the ground), command `Damp` only. Result decides whether S2 is possible with our software or only with the remote.
* **S2 squat -> stand (706) on the floor, nothing else:** robot in a squat by hand/remote on a mat, `Squat2StandUp`. Log tilt, joint torque, time; abort criteria: tilt > 25 deg, any joint temperature or error flag, you press damping. Three runs.
* **S3 stand -> sit (3) -> stand (4):** same conditions, three runs.
* **S4 lying -> stand (702):** robot placed on its back on a mat by two people, `Lie2StandUp`. Three runs. Hands and head clear; the Dex3 hands are the likely collision points (UNVERIFIED).
* **S5 after each stand-up:** SONIC start procedure, walk 2 m, stop. Only then is the stand-up "working" for us.
* **Not planned:** chair, any stand-up under SONIC itself, any stand-up started by navigation or a typed model command.

## 4. Software to write (after your OK, each with a Sonnet review)

* `deploy/scripts/vendor_posture.py`: one posture command per run (`sit`, `squat`, `stand_from_squat`, `stand_from_floor`), refuses unless SONIC is stopped, asks for a typed word, prints the FSM id before and after, logs. Not imported by the runtime.
* Runtime: a posture check that blocks motion commands unless standing (from the IMU and pelvis height) plus a status line.
* Isaac: the vendor controller is not in the simulator, so S2-S4 cannot be rehearsed there; a SONIC-only squat/kneel and tracking test is possible but does not test the vendor commands.

## 5. Your answers (2026-12-10) and what follows
* Stand-up from the FLOOR is needed (yes); recovery after a fall maybe; and the motions from standing too (read as: sit down / squat from standing, and stand up again; if you meant something else, say so).
* So S2 (squat -> stand), S3 (stand -> sit -> stand) and S4 (lying -> stand) are all in scope, in that order. There is no vendor "lie down" command in either SDK (only Lie2StandUp): getting the robot onto the floor for S4 is done by hand with two people (or damping from a sit), never by a command.
* `deploy/scripts/vendor_posture.py` is written (dry run by default, `--go` plus a typed word to send, refuses while the SONIC deploy runs, prints the FSM id before and after, needs `--from-fsm <id that `read` showed>` and refuses if the robot reports another id or the state read fails, `read` only reads; it prints, it does not log to a file). It has NOT been run on the robot and the Python SDK has no getter methods, so `read` calls the getter APIs directly (UNVERIFIED that the firmware answers). First use: `read` with the robot standing, you present.
* Still missing: the runtime posture check (refuse motion unless standing under SONIC) and the way back from the vendor service to SONIC (the SONIC deploy releases the vendor mode itself at start-up, so after a vendor stand-up the normal SONIC start should work; UNVERIFIED).

## 6. Opus review and recommendation (2026-12-10; sources: the distributor's G1 user manual (MYBOTSHOP), arXiv 2502.12152, local code; nothing run)
* **Stand-up from the floor: use the vendor's own remote procedure, not SONIC and not `vendor_posture.py`.** Robot FACE UP on hard flat floor, power on, wait ~1 min (zero torque), L2+B (damping), L2+X (lie-to-stand). V1.0.2 firmware uses other combinations (L1+A, L1+UP, ...): which set applies must be found on the robot first (T0/T1).
* **Dex3 hands: the manual says to avoid starting from lying or squatting with dexterous hands (risk of damage), and the vendor get-up props the robot on its hands.** The earlier "likely collision points" wording understated this.
* **Hand-over vendor -> SONIC with nobody holding is NOT safe as the deploy is written (READ `g1_deploy_onnx_ref.cpp` ~2317-2330, 2799-2830):** it loops `ReleaseMode` with 5 s sleeps, then ramps the joints over 3 s to standing angles with no balance. What the motors do in that gap is UNVERIFIED; an unsupported robot probably falls. NVIDIA's procedure uses a gantry. Plan for a rope or a hand on the shoulder handle for the switch (about 10-20 s), unless today's test T2 shows otherwise.
* **SONIC alone from the floor by tomorrow: no** (no get-up clip in the deploy examples, start-up assumes standing or hanging, nothing to rehearse in Isaac by then). The Bones-SEED dataset (gated) may hold get-up motions: unknown until its metadata is read.
* **Tests today (gantry + remote in hand, hard floor):** T0 no motion (firmware, remote, Dex3 read-only); T1 hanging (which combination set works); T2 the hand-over (rope slack, log the sag at release; stop at tilt > 15 deg or the rope taking weight; 3 runs); T3 the way back from SONIC to the vendor (does L2+B / L2+X answer after `O`, or a power cycle ~1 min?); T4 lie-to-stand with the Dex3 fitted (watch the hands, arm temperature, 3 runs); T5 full rehearsal from the bag, two clean runs in a row. Drop for Friday: squat-to-stand, sit, every `vendor_posture.py --go`.
* **Start pose to handle: face up, legs straight, arms down, placed by two people with the robot powered off.** Not face down (the vendor packing pose), not on its side, not folded.
* **Corrections to this plan:** "sit (3) is sitting on the floor" is probably wrong (seated mode is a chair sit with a person behind it, no balance); "after a vendor stand-up the normal SONIC start should work" was over-claimed; the Python SDK client uses service name `loco` while the C++ one uses `sport` (so `vendor_posture.py read` may time out; UNVERIFIED); `vendor_posture.py` has no Damp step before 702/706, no orientation check and only checks SONIC on its own machine. `docs/robot-inventory.md` l.74-75 cite the Python files but list `sport` and Start 500.
* **Fallback if the stand-up fails on the day:** L2+B, reposition face up, ONE retry (arm motors heat), then a hang start from the gantry or the chair boot. Never a SONIC stand-up attempt.

## 7. Opus research: our own get-up policy (2026-12-10; WEB sources are public repos/papers, not checked by us)
* **Ready-made weights: none found.** HumanUP (arXiv 2502.12152, github RunpeiDong/humanup, Apache-2.0, Isaac Gym) and HoST (arXiv 2502.08378, github InternRobotics/HoST, MIT, Isaac Gym, g1_23dof) are 23-joint G1 projects: code, no released checkpoints, no deployment code. HumanUP real robot: 78.3 % from lying on the back (vendor get-up 41.7 % in the same tests); HoST 20/20 on four terrains. A policy trained only on a simplified collision mesh failed 0/5 on the real robot. No public recipe covers a 29-DoF G1 with Dex3 hands. One sim-only evaluation of "fall, get up, hand over, walk" had 6 of 250 full successes: the hand-over is the hard part.
* **Isaac Gym probably does not run on the 5090** (old CUDA): the plan is to port the HoST recipe to Isaac Lab (3.0.0 at /home/connor/IsaacLab; G1 asset under humanoid_arc_data/assets_60/G1_29dof; training setup humanoid_arc_bme/envs/g1_lower_body; 5090 measured 179k env-steps/s walking).
* **Local asset problem:** Isaac Lab's stock `G1_29DOF_CFG` has arm/waist actuators of 300 Nm / stiffness 3000-5000 and self-collisions off: unusable for get-up. Needs DC-motor models with the URDF limits (arms ~25 Nm, wrist pitch/yaw 5 Nm), SONIC's kp/kd, self-collisions on.
* **Estimate: about 2 weeks** for a policy possibly usable on the robot (2-3 days env, 0.5-1 GPU-day per training iteration, sim-to-sim check, real tests with a gantry: ~20-50 real attempts). NOT tomorrow, not safely within a week.
* **Limp gap, corrected (READ g1_deploy_onnx_ref.cpp 2318-2331, 2799-2830):** the 5 s sleep happens only while a vendor mode is active; after release the 3 s INIT ramp and the wait for the start message are stiff PD at the default pose with no balance (not limp). If our own get-up process had already released the vendor service while the robot LIES on the floor, SONIC would skip the loop and the sleep. A custom process must never publish rt/lowcmd at the same time as the deploy.
* **Cheapest real fix for the gap (1-3 days, about 30-60 lines of C++, needs a Sonnet review and gantry tests):** publish a PD hold at the measured joint angles the moment `ReleaseMode()` returns, shorten the ramp, start the policy automatically. Gap then ~tens of ms plus a short stiff stand (UNVERIFIED: what the motors do at the instant of release).
* **Tomorrow, best first:** (a) hanging-frame start (gantry or portable stand; the start NVIDIA documents and this project uses), unhook after SONIC balances; (b) vendor remote get-up as its own segment, then damping, then the SONIC segment from (a); NOT plausible: vendor get-up then an unsupported hand-over to SONIC; powering up "standing" (motors have no torque at power-on).

## 8. Lying-start test in Isaac (2026-12-10) and the demo-day procedure

Measured (simulation, real SONIC deploy, N=1 each, robot on its back): hold-in-place command and reference playback of the squat clip both leave the robot on the floor
(pelvis 0.08-0.10 m, tilt 61-80 deg, 25-30 s). The standing control plays the squat correctly. SONIC cannot stand the robot up from lying; there is no get-up skill in it.
Details: experiments.md lie1-lie2; scripts/isaac/lie_sim.py, ref_sim.py. Front/side lying and the vendor get-up were not tested.

Demo-day procedure (recommended, nothing here is new code on the robot):
1. Robot comes out of the bag. Stand it up with the vendor remote get-up (floor, hard surface, clear 2 m around), as its own segment.
2. Check it stands still in the vendor mode, then start SONIC the usual way (the deploy releases the vendor mode itself and ramps to its default pose in 3 s).
3. Hold the robot (hands under the arms or hanging frame if allowed) during the hand-over, release when SONIC reports Init Done and the start key is sent.
4. Run the normal pre-flight, then the demo.
Risk: the hand-over from vendor to SONIC is untested on the robot; someone must be ready to hold it.
