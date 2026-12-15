# Runner (agent 3) status

## 00:45
Started. Read STAND_UP_PLAN.md, vendor_posture.py, ROBOT_MERGE_WEDNESDAY.md, runtime/io/unitree.py (the repo's DDS adapter), the SONIC deploy's
start-up (`g1_deploy_onnx_ref.cpp` INIT ramp, damping command kp 0 kd 8, MotionSwitcher release loop) and `policy_parameters.hpp` (default pose, kp/kd).
Nothing on the robot is touched. Writing `getup_runner.py` next. No policy layout from agent 1 and no PROTOCOL.md from agent 2 yet.

## 01:07
* getup_runner.py written (check / record / dry-run / replay / run / summary; --ramp-only, --no-handover, --sonic-gate-file).
* layout_standup_g1.yaml from agent 1's training code (no layout doc or ONNX from agent 1 yet; ONNX file name guessed).
* 79 pytest tests pass (venvs/bme_test312; system python3 skips the ONNX test). One real bug found by a test and fixed: the
  freeze state applied the 30 deg tilt limit to a robot that never stood (would have damped a lying freeze at once).
* README.md (safety summary for review, proposed repo place), ROBOT_TEST_PLAN.md written.
* Agent 2: no PROTOCOL.md yet; their start-gate patch (SONIC_START_GATE_FILE) is supported by --sonic-gate-file.
* Sonnet review running.

## 01:12
* REDESIGN after agent 2's Isaac measurement (a PD hold at the default pose with SONIC's gains lets a free G1 fall in ~1.4 s):
  no stiff hold of a standing robot anywhere. After done the policy keeps balancing until SONIC's first rt/lowcmd. Standing +
  operator stop -> POLICY_HOLD (policy keeps balancing, next stop damps); standing + other fault -> damping. Freeze only for
  the lying --ramp-only stage.
* Sonnet review 1 done (it found the same hold problem as a blocker, plus: log save in the loop could trip the overrun check,
  exception burst could fight SONIC, no SIGTERM/SIGHUP, silent key-reader death, exit code 3 not real, 'q' stopped sending at
  once). All fixed, tests added. 92 tests pass.
* Sonnet re-review of the redesigned state machine running.

## 01:17
* Sonnet re-review of the redesign: 2 blockers (remote B read while held -> a standing robot was damped one tick after the
  first press; --seconds damped a standing robot) and 7 should-fix items (signal-handler deadlock risk, lost terminal raising
  in the loop, double stop from SIGHUP + reader death, exception path stopped sending after 20 ms, SIGTERM in damping, gate
  file left over, weak tests). All fixed, tests added; 102 pass; mutation check: the B test fails on the old behaviour.
* Agent 1's policy/README.md interface matches layout_standup_g1.yaml in every value; their MuJoCo FK gives 0.757 m at the
  default pose, same as the runner's FK. ONNX not exported yet. Agent 2: no PROTOCOL.md yet.

## 01:26
* Agent 2's PROTOCOL.md (01:23) adopted: gate check (tilt <= 5 deg, gyro <= 0.25, all |dq| <= 0.25, height, legs within 0.15
  rad of SONIC's pose, 0.5 s) -> stop publishing -> touch gate -> SONIC's first rt/lowcmd within 0.1 s, else the policy takes
  back over. --sonic-log (wait for the deploy's 'loaded' line), --status-file (JSON for an orchestrator). FK scale: agent 2's
  FK is calibrated to 0.788 m at the default pose, mine (and agent 1's MuJoCo) give 0.757 m; protocol 0.72 -> 0.69 here.
* README and ROBOT_TEST_PLAN S4 rewritten to the protocol. 108 tests pass. Sonnet review of the gate part running.
* Still missing: agent 1's ONNX (policy/onnx empty) -> 'check' with the real model not done yet.

## 01:29 - handing back
* Gate review (Sonnet #3): 2 blockers (run refused while the needed gated deploy runs; faults in the gate window made a
  second writer) + 4 should-fix (silence up to ~0.14 s, failed touch -> damping, blind touch without log, old 'loaded'
  line). All fixed with tests. 110 tests pass (system python3: 109 + 1 skipped).
* Not done: 'check' and a replay with the real policy (agent 1's ONNX not exported at 01:30). Next step for whoever runs
  next: getup_runner.py check --layout layout_standup_g1.yaml, then replay a lying trace through it.

## 04:20 - aligned with agent 2's final PROTOCOL.md (coordinator request)
- Done and gate are now one check, PROTOCOL section 2 (= handover_common.FinishedCheck): tilt <= 3 deg, gyro <= 0.25 rad/s,
  low-passed joint speed <= 0.3 (legs + waist) / 0.6 (arms) rad/s, FK height >= 0.70 m, leg error <= 0.15 rad, 0.5 s.
  Removed the old done terms (feet level, height rate, 1 s hold). Prints which values block it; status file has them.
- No damping of an upright robot by the runner: upright + stop or fault -> the policy keeps balancing (POLICY_HOLD), later
  stops only noted; if the policy cannot run (stale lowstate, bad output, exception) -> freeze, policy resumes when
  lowstate returns; damping only on 'd' / L2+B or once down (tilt > 60 deg or height < 0.4 m for 0.5 s). Ctrl-C and
  SIGTERM no longer damp. Lying / half-risen robots are still damped on any stop.
- `run` (except --ramp-only) refuses a policy marked provisional in its meta file and, optionally, any file not matching
  `policy_sha256` in the layout. Measured: `check` with the r2 export prints REFUSED; inference median 0.02 ms, p99 0.03 ms
  on the workstation.
- Layout: action_ema 0.4 (agent 1 changed it); a test now compares EMA/clip/history with robot_params.py.
- ROBOT_TEST_PLAN.md: blocker box (S3+ cannot start with the r2 export; what clears a policy), S4 requires the patched
  deploy with checked env vars (/proc/<pid>/environ, strings) or the gantry-held fallback, no 'O'/damping while upright.
- Tests: 132 pass (venv), 129 + 3 skipped (system python3). Sonnet re-review of the changed safety parts next.

## 04:30 - Sonnet re-review of the alignment, findings fixed
- No unsafe action found. Fixed: transient faults on an upright robot no longer end the hand-over (only noted; get-up
  timeout 60 s per PROTOCOL); one bad policy output no longer freezes an upright robot for good (resumes after 3 good
  outputs); a fall after done is now fault 'down', exit 2; refusal hardened (missing/odd meta refuses, policy_sha256 is
  required for run); crouched-upright counts as upright; nothing sent in the gate window on a time limit or loop exception;
  'down' needs fresh samples. Documented: the two automatic-damping exceptions (2 s no lowstate, 2 s loop failure) and that
  Ctrl-C cannot end a hold of an upright robot.
- Checked: the patched deploy polls the gate every 2 ms (patch source), so the 80 ms silence limit fits.
- Tests: 141 pass (venv), 135 + 6 skipped (system python3), incl. a cross-check against handover_common.FinishedCheck.
- `check` with the current ONNX: robot use REFUSED (provisional r2).

## 09:45 - Opus review follow-up (coordinator request, deadline 11:00)
- Scripted get-up ported onto this runner: getup_scripted.py (ScriptedRunner subclass; player_core imported from
  ../scripted, not copied), layout_scripted_g1.yaml (pins getup_v8.npz sha256 d37309ee...; floor tilt limit 100 deg).
  All runner safety behaviour applies; the review's single-fault list (stale 0.16 s, frozen tick, dq spike, two keys,
  tilt 35 deg once, plan tilt, NaN quaternion, SIGTERM) is a test: none damps an upright robot.
- Base runner: joint-speed fault needs 2 ticks; non-finite IMU = fault (was tilt 0); main() hooks for the subclass.
- sonic_start.py: ZMQ start sender (IDLE 20 Hz, start at the gate 10 Hz for 1 s, never stop), env check of the deploy
  via /proc/<pid>/environ; gate waits for a connected ZMQ peer; tests incl. a real ZMQ SUB as the fake deploy, and byte
  equality with the repo's groot_controller builders.
- Start order enforced: runner first (refuses if a deploy runs), waits for loaded line + env + ZMQ peer before 'getup'.
- ROBOT_TEST_PLAN.md: Opus GO/NO-GO adopted (S0-S2 GO; S3 frame only, S3a then S3b; S4 NO-GO until an Isaac run with
  this runner code; S5 NO-GO), wrist end-stop decision, S4 steps in the new order.
- Sonnet review of the port: no blocker; fixed the ZMQ send race, cancel-on-any-stop, plan clock frozen in a hold,
  env re-check after getup, relative gate path, hash and load from one read.
- Tests: 176 pass (venv); 169 + 7 skipped (system python3).
- MuJoCo closed loop (sim_closed_loop.py, guarded 2 cores/2 GB, scripted agent's simulator, randomised conditions,
  seed 100): getup_scripted.py with v8 on THIS runner 3/3 stood (done 24.5 s, finished check good, tilt 1.2-1.6 deg,
  height 0.755-0.757 m, no faults or notes). Plot logs_sim/rc_v8_t0.png (viewed): the plan leans back to 90.5 deg at
  12.5 s, so the floor tilt limit is 110 deg (100 left 9 deg). Torque clamp hits 910-1068 per run.

## 10:30 - aligned with the fail-closed deploy patch v3 (coordinator request)
- Gate needs the deploy's new log lines config + gated standing-start mode + loaded (a 'loaded' without them, a stock or
  ungated mode line = refused), and the LAST line of <gate>.status = pose-ok at the touch. Runner refuses to start if
  <gate>.status exists. /proc environ still checked.
- Exit 2 before the gate: wait stops with "fix the variables"; while standing, the gate is not touched, the get-up keeps
  balancing. Exit 3 after the gate: log + status read every tick in the window, the get-up takes back over at once (test
  with a fake deploy refusing right after the touch: back within 40 ms, own gains, gate never again).
- Fake deploy process test for wait_for_deploy (good start, and exit 2).
- Sonnet re-review: no blocker; fixed take-back order (own command first, held-back fault next tick), deploy pid alive
  at the touch, non-empty --sonic-log refused, regex, hint. Tests: 193 pass (venv); 186 + 7 skipped (system python3).
- Scripted agent: no runner change requested (scripted/STATUS.md, last entry 09:58).

## 11:30 - v9 and the retry under the runner (coordinator request)
- Layout pins v9 (8000e3d2..., = scripted/traj/getup_v9.npz; there is no getup.npz alias in the repo); v8 hash kept in a comment and in the docs.
- Floor tilt limit: 135 deg on floor rows up to the end of the retry window while a retry is left, 110 otherwise.
  Reason: Isaac failed pushes lie curled at 113-128 deg from row ~545 and must reach the retry (rows 734-784); passes
  peak 86-91. Tests: 125 deg before the window no fault, 140 deg fault, no retry in the plan or retries used -> 110,
  after the window -> 110, and a curled robot reaches the player's retry under the runner.
- Tests: 200 pass (venv). Sonnet review and a MuJoCo closed loop of v9 under the runner are running.

## 11:30 - review fixes for the retry floor limit

Review fixes (11:30): the 135 deg limit is given only while the plan can still retry (row <= retry_row+50, retries left, plan not frozen) OR right after a retry fired (latched until the robot first comes below 110 deg, so the LAST retry is not damped on the tick it fires), AND only when the pelvis x axis z > retry_fwd_z - 0.2 (lying curled on the back, as the retry needs). A robot rolled onto its front gets 110 at once. MuJoCo v9 under the runner (seed 7, N=5, 70 s): 4/5 stood (done 24.52 s); trial 4 was restarted by the player and ended with the player's own abort at 47 s (tilt 88 > 49 in phase rise), damped lying at 118 deg, gyro 0.001 rad/s - no runner floor fault.
Tests: venv 203 pass; system python3 196 pass + 7 skipped.

## Isaac run_v9 diagnosis (k5, k8 damped at row 543)
From the runner logs scripted/isaac/run_v9_runner_k5.npz, _k8.npz: the 135 deg limit was correctly withheld because the orientation condition was false (pelvis x-axis z -0.93 at the damping tick). Row 543 <= 784, 0 retries used, plan not frozen: those three were true. The layout was right too: handover_runner.py loads runner/layout_scripted_g1.yaml. Both failures (torso +2.8 kg, PD 0.94-0.96) rolled sideways during the push (y-axis z up to +0.99 at 9.5-12 s after the start, rows ~375-500), then over onto the front (x-axis z -0.90 at 13.0 s), with gyro up to 4.6 rad/s. The 8 passes peaked at 87-91 deg tilt. The player's retry needs x-axis z > 0.0; after damping both lay still with x-axis z -0.52/-0.47, so no retry would have fired. These are the scripted README's "rolled past flat" kind (like rand_v9 1:6), not the curled fall-back that the 135 limit is for. No code change; a regression test with the two logged quaternions was added (205 venv / 198+7 system).
