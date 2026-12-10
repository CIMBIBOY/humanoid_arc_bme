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

## 3. Test plan (each step needs your OK first; you at the robot, the vendor remote in hand with its damping combination known; a mat or soft floor, 2 m clear all round; nothing else connected to the robot)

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
