# Hand-over agent STATUS (SONIC takes over a standing robot)

## 01:10 2026-12-11
- MEASURED (Isaac, real stock deploy, no root hold after the deploy's first command, default standing angles, start at Init Done):
  0/5 survive (hf_def_a N=2, hf_stock_default N=3). Knees collapse 0.67 -> ~1.6 rad within 0.6 s, the robot falls 1.7-2.7 s after
  the deploy's first command, i.e. BEFORE Init Done (3 s). Cause (code): the INIT ramp target is recomputed from the CURRENT measured
  angle each tick, so the stiffness is ratio*kp (~0 at the start).
- MEASURED (hf_smoke): a plain joint PD hold at the default angles with SONIC's gains and a free root also falls (1.4 s): SONIC's
  gains cannot hold a standing G1 statically (ankle kp 28.5 N m/rad per ankle vs gravity ~240 N m/rad). So the WAIT_FOR_CONTROL
  stiff hold cannot hold a free robot either; the policy must start within about 1 s of losing support.
- Patch (copy only): sonic_standing_start.patch: SONIC_STANDING_START_RAMP_S (ramp from angles captured once, full gains) and
  SONIC_START_GATE_FILE (load models first, send nothing until a file is touched). Sonnet review done, its should-fix items applied.
  Build of the copy is queued behind the Kit job.
- Running: stock variants knee/lean/vel (N=5 each) and "held until Init Done" (N=5).
- Next: build + test patch (free_start_sim with deploy copy), harness handover_sim.py smoke, PROTOCOL.md.

## 01:45
- Stock deploy, root held (rigid pin) until Init Done, start at Init Done: 4/4 valid survive (hf_stock_pin_initdone; trial 0 invalid, slow sim).
- Patched copy built (deploy_copy/gear_sonic_deploy/target/release). Patch includes the Sonnet review fixes (capture validation, ramp >= 0.5 s, gate
  progress/timeout/future-mtime). Patched, free from the first command, ramp 0.5 s, start at first command: default 3/3 valid survive
  (max tilt 5.6-6.5 deg); 2 invalid trials (sim timing artifacts: slow first trial, catch-up sprint after load; script fixed to reset pacing).
- PROTOCOL.md drafted. handover_sim.py + getup_teleport.py written, not yet run. Running: patched knee/lean/vel N=5.

## 01:50 (real clock; the two headings above were written at about 00:50 and 01:25)
- HEIGHT SCALE RECONCILED with the runner/policy agents. My FK was calibrated to 0.788 m AT SONIC's default angles. That was wrong:
  0.788 is SONIC's own stance, measured with nearly straight knees (final q of the patched runs: knees about 0.17 rad).
  Now calibrated to 0.792 m with all joints zero, which gives 0.757 m at the default angles, the same as the runner and MuJoCo.
  Protocol height threshold is now 0.70 m.
  CONSEQUENCE: every free_start run before 01:45 placed the robot 3.1 cm too high (pinned, feet in the air), so it dropped ~3 cm
  at release. That is harsher than intended. Reruns are queued (hf2_*) with the correct height.
- Second Sonnet review of the patch: no blockers. Fixes applied: stat-error log rate, timeout parsing, _Exit, ns future-mtime,
  10 ms mtime slack, comments. The patch is now 84 added lines (over the 30-60 target, because of the review's safety checks).
  The copy is rebuilt in the queue.
- getup_onnx.py: plug-in for agent 1's policy (README interface). handover_sim.py: --pose back|front, the policy's lying angles.
  Waiting for policy/onnx/standup.onnx.
- I lowered my Kit jobs to 6 cores so other agents' jobs fit the 8-core guard budget.

## 02:02
- hf3 (correct height): patched deploy, free from the deploy's first command: 5/5 valid survive. Stock rerun died (OOM at 12 GB, see 02:55); requeued.
- Harness plumbing with agent 1's early checkpoint (r1 iteration 100, logs/rsl_rl/r1/policy.onnx, via onnxruntime): runs without errors.
  The policy moves the robot (it sat up to 20 deg once) but does not stand, as expected for iteration 100. FAIL getup_timeout.
- hs_teleport 0/3 came from my finished-check joint-speed limit (raw jitter); fixed (low-pass). Rerun hs_teleport2 is queued,
  then hf4 (deploy stop = 'O' damping on a standing robot, to measure it).
- Waiting for policy/onnx/standup.onnx for the real lying -> stand -> SONIC runs (back and front, N>=5).

## 02:20
- Harness works end to end with the teleport stand-in: 7/9 PASS. Both FAILs are trial 0, CPU-starved; the harness now has a 150 s warm-up.
- Damping ('O' = deploy stop) on a standing robot, sim: the robot falls like a plank, floor at 1.1-1.25 s (hf4). PROTOCOL section 4 updated.
- Queued: stock rerun at the correct height, then limit sweeps (knees +0.2/0.3/0.4 rad, lean 6/9 deg, joint speed 0.6/1.0 rad/s).
- policy/onnx/standup.onnx still missing; agent 1's r1 at iteration ~400 reaches standing height only sometimes.
- 02:25 two stock-deploy runs (hf3_stock_default, _b) were killed by SIGTERM from outside after 130-210 s; both had the ORIGINAL deploy path (GR00T-WholeBodyControl/gear_sonic_deploy) on their command line. CORRECTED 02:55: it was the OOM killer at my own 12 GB MemoryMax (journal), not anyone else; the path does not matter.

## 03:00
- BLOCKER: memory. Kit + deploy needs about 14 GB. Kit RSS measured at 12.1-13.8 GB (cgroup + ps, 20 s samples). The policy
  training su_r2 reserves 20 of the 32 GB guard budget (it uses ~10). That leaves 12 GB for me, and since 02:38 six of my
  jobs were OOM-killed at that limit. I asked in standup_overnight/GUARD_SHARING_NOTE.md for 16-17 GB reservations.
  Budget not raised.
- Patched-deploy limit sweep (valid trials):
  - knees +0.2 / +0.3 / +0.4 rad: 3/3, 3/3, 3/3 survive (pelvis down to 0.674 m).
  - lean 6 deg: 0/3 (falls at 1.0 s); lean 3 deg: 4/4 (hf2). Lean 4.5 deg and joint speed x3/x5 were lost to OOM.

## 03:20
- The policy ONNX arrived at 03:13 (r2 iteration 693; its meta says PROVISIONAL: it stands in Isaac and fails in MuJoCo).
  queue10 is running the full lying -> get-up -> hand-over -> SONIC idle harness with it: back and front, 2 x 3 trials each,
  12 GB per chunk, each chunk retried up to 3 times if it is OOM-killed. getup_onnx.py reads ACTION_EMA 0.4 from robot_params.
- Sweep (patched deploy, valid trials): joint speed 0.6 rad/s 3/3 survive, 1.0 rad/s 3/3 survive (max tilt 17 deg).
  The lean 4.5 deg point is still missing (OOM, then stopped for the policy run).

## 03:55
- Policy (r2 i693, provisional) in the full harness: back 0/6, front 0/3, so 0/9 PASS. It stands at 1.2 s, then falls
  backward; front never rises. The 0.0-1.2 s part matches the policy agent's Isaac Lab eval closely, so the plumbing is
  right and the policy does not transfer (same as their MuJoCo 0/3). Details: POLICY_HARNESS_RESULTS.md.
- queue12: lean 4.5 deg point (MEM=15, now that r3 uses 15 GB); then an automatic rerun when a new standup.onnx appears.

## 04:10 (final from this agent)
- Lean 4.5 deg: 3/3 survive but swing to 22-28 deg, so the tilt gate is now 3 deg (PROTOCOL + handover_common).
- queue12 is armed: it reruns the policy harness automatically when standup.onnx is replaced (stop:
  pkill -f "^/bin/bash ./queue12[.]sh").

## 10:15 (v3 fail-closed patch, after OPUS_REVIEW)
- sonic_standing_start_v3.patch is built into deploy_copy. It validates all SONIC_* variables at start-up and echoes them,
  exits 2 on a configuration error and 3 on a refused pose, checks the pose at the gate (pose-ok / pose-bad in
  <gate>.status), and never falls back to the stock ramp.
- Sonnet reviews: the 1st found 1 blocker (fixed); the 2nd found no blocker (its should-fix is applied).
- Tests:
  - 5 standalone configuration-error tests: all exit 2.
  - Isaac teleport: 5/5 PASS.
  - r7 stance: refused, exit 3, nothing sent.
  - Scripted v8 at real time: 5/5 PASS; 5 more are running (ho_v8_rt_h2).
- PROTOCOL sections 1, 3, 4, 6 and 7 are updated for v3.
- 10:25: scripted v8 at real time with the v3 deploy: 10/10 PASS (h1 + h2), max tilt 5.5-8.3 deg, no fall. The ho_xf1 k1 fall
  (at 0.73x real time) did not recur. No jobs of mine are running.
