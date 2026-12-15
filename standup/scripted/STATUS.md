# Scripted get-up (no RL): running status, 2026-12-11

## 04:00
- MuJoCo harness `gsim.py` (model, PD, torque-speed limits copied from policy/mj_sim.py; added per-episode randomisation:
  floor friction 0.3-1.5, torso mass -1..+3 kg, kp/kd x0.8-1.2 per joint, 0-10 ms command delay). 15 s episode = ~0.2 s CPU.
- FOUND: in policy/mj_sim.py the robot geoms have friction 0.8 and MuJoCo uses the MAX of the two geoms, so a floor
  friction below 0.8 had no effect there. gsim.py sets robot and floor to the same value, so 0.3 is really 0.3.
- Sign conventions checked by FK: elbow 0 = forearm at 90 deg (straight arm ~ +1.5); shoulder pitch + = arm backwards;
  waist pitch + = lean forward; ankle pitch - = toes up.
- Hand design (frames/k0..k8.png, looked at):
  - straight sit-up (hip flexion only) fails: the legs lift instead (legs are lighter than the upper body). k0.
  - WORKS: knees up a little, prop on the elbows (shoulder extension, arm kp x3), hip flexion + elbow push -> sitting
    with torso ~28 deg back, propped on the hands. 16/16 randomised conditions reach it (pelvis 0.14 m, tilt 26-31 deg).
  - Fails so far: sitting -> squat on the feet (falls back each time the knees tuck, because the hip pitch limit -2.53 rad
    and waist pitch limit stop the torso from leaning far enough forward). Now optimising this stage with CMA-ES
    (opt_stage.py, stage `squat`, 6 randomised conditions per candidate), queued in the guard (budget full).

## 04:00
- Pipeline built and working end to end (on failing trajectories so far):
  `make_traj.py` (keyframe spec -> 50 Hz npz) -> `player_core.py` (numpy player: start blend, clamps, balancer, abort on
  tilt envelope) -> `evaluate.py` (MuJoCo, randomised, success = task definition) and `sim_runner_test.py` (the ROBOT runner
  code itself, `getup_runner_scripted.py` = subclass of a frozen copy of runner/getup_runner.py, closed loop on MuJoCo).
- Standing hold: COM balancer (balance.py) needed; plain PD falls (0/12). Rise squat->stand with ILC feed-forward +
  balancer: 10/20 .. 19/20 depending on gains/damping model; gain grid queued (sc_balgrid).
- Sitting -> squat is still the blocker (all hand designs fall back: COM stays 4-7 cm behind the tucked feet). Now trying
  a CRAB route (hands behind, pelvis lifted on hands + feet, body moved forward over the feet); CMA-ES run sc_crab1.
- Gains used (multipliers on SONIC kp, kd x sqrt): arms x3 while pushing, waist x4, legs x2 from the tuck on.

## 04:10
- Rise squat -> SONIC default is now solved in isolation: robot placed in the squat, played by the deployed player with a
  quasi-static feed-forward (static_ff.py: hold each planned pose on its feet, store the steady joint sag, add it to the
  targets) + balancer kx10 kv2 ky5 kvy1: 12/12 randomised (dev/rise_player.py), both 1.0 s and 1.5 s per rise segment.
  Without the feed-forward it falls. Balancer gains from the grid (81 sets x 12): kx10 kv2 ky3-5 = 12/12.
- Sitting -> squat: CMA-ES 'push' route (tight tuck, hands behind the buttocks, shoulders extend to push the body over
  the feet, arms swing forward) reaches the squat in 2-3 of 6 randomised conditions; full chain then stands in 1 of them
  (frames/push1_c1.png, frames/v3_c3.png looked at). Not reliable yet.
- Running (queued behind a 6-core hand-over job): sc_full2/sc_full3, CMA-ES on the WHOLE get-up scored through the
  deployed player (sit-up fixed, 4 free push keyframes + timing, fixed rise with feed-forward).
- Full get-up success so far: NOT reached (best: 1/6 randomised conditions).

## 04:45
- Whole get-up (lying -> SONIC default pose -> 3 s hold) now succeeds in MuJoCo, but only in ~25-30 % of randomised
  trials (dev/sens.py, N=20: 5-6/20). Nominal physics with random start joints: 9/12.
- Main failure: the push from sitting needs hand friction. All successes so far had friction >= ~1.1; at 0.3-0.8 the
  hands slide backwards and the robot falls back onto its seat/back (low-energy failure). Heavy torso (+2-3 kg) also fails.
- Fixed on the way: balancer must already run on the last push keyframe (else the robot overshoots onto its knees);
  rise needs the quasi-static feed-forward (static_ff.py).
- Safety review (Sonnet) done; fixes applied to player_core.py / getup_runner_scripted.py (tilt envelope required,
  kp/kd checks, gain ramps, tracking abort, freeze on operator stop, waist +-0.26).
- New finding: the fast arm swing at the end of the push makes the wrist pitch joints spike to 0.9-1.2 x their motor
  speed limit when the hands leave the floor; the robot runner would e-stop (joint_velocity) there. Now penalised in the
  optimiser, which also optimises arm and wrist gains (sc_full2, sc_full3 running).

## 05:20
- FIRST WORKING VERSION: traj/getup_v4.npz (= traj/cand1.npz; source runs/getup_v4_source.json, built with
  RETRY_MAX=2 ARM_ESC=1.333 spec_v4 --ff + envelope.py). MuJoCo with self-collision, 50 randomised trials (seed 0):
  - full spec randomisation (friction 0.3-1.5 etc.): 33/50 = 66 % stand and hold 3 s (25 first try, 8 after 1 retry).
  - same, hand friction >= 1.2 (rubber pads on the hands): 44/50 = 88 %.
  - all 17 failures: 16 used both retries (systematic: low hand friction and/or +1.5-3 kg torso), 1 forward fall.
  Frames: frames/cand1_nominal.png (looked at: sit-up on the elbows/hands, push, crouch, rise, stand).
- Retry: if after the push the robot is back on its seat/back (pelvis x axis pointing up), the whole plan restarts from
  the measured pose; on retries the push rows use arm kp x4 instead of x3 (escalation). Layout timeout raised to 75 s.
- Not 90 % yet. Running: CMA-ES with fresh random conditions every generation and small steps (sc_full2, sc_full3).

## 05:45
- CMA-ES with fresh conditions per generation works: mean of sc_full3 at gen 9 -> traj/getup_v5.npz
  (= traj/c_f3_g9.npz): 41/50 = 82 % full randomisation, 50/50 with hand friction >= 1.2 (seed-0 test set, self-collision
  on, retry x2). sc_full2 gen 11: 37/50 and 45/50. Both runs continue; the final pick will be re-measured on a fresh
  seed with N=100 (the seed-0 set is now also a selection set).
- SONIC gate (runner HandoverCfg: tilt<5 deg (also <3), gyro<0.25, |dq|<0.25, height>=0.70, legs within 0.15 rad of
  default, 0.5 s): opens 0.48 s after the plan ends in 9/9 stood runs (dev/gate_check.py).

## 06:10
- getup_v5 on a FRESH seed (7, not used for selection), N=100, full randomisation: 74/100. By friction: <0.6 11/34,
  0.6-0.9 15/17, 0.9-1.2 23/23, >=1.2 25/26 -> 63/66 (95 %) at friction >= 0.6. Low friction is the failure mode.
  By torso mass: <+1 kg 35/50, +1..2 22/25, >=+2 17/25.
- Robot runner closed loop (sim_runner_test, 20 trials): 17/20 (one fault was the sim host overrun_compute).
- Isaac cross-check attempt killed by the guard (system load > trip during Kit warm-up). No Isaac result.
- sc_full3 gen 24 mean: 46/50 on seed 0 (selection set); fresh-seed N=100 running.

## 06:15
- traj/getup_v6.npz (= traj/getup.npz) is the current pick: sc_full3 gen 24 mean, plan clipped to joint ranges.
  Seed 7 (fresh), N=100: 85/100 full randomisation (friction >= 0.6: 66/66; < 0.6: 19/34), pads 100/100,
  robot runner closed loop 18/20, runner file check passes. Frames frames/getup_v6_nominal.png looked at: lying -> sit
  -> tuck -> crouch -> stand, no visible problem.
- Fixed: plans with knee targets above the joint limit (runner refused v5). make_traj clips now.
- CMA sc_full3 and sc_full2 continue; next evaluation around gen 45.

## 06:35 (final)
- Final pick traj/getup_v6.npz (= traj/getup.npz). Seed 7 N=100: 85/100 full randomisation, 100/100 with hand
  friction >= 1.2, friction >= 0.6: 66/66; runner closed loop 18/20; runner file check passes.
- Later CMA means did not improve (gen 45: 85/100; full2 gen 28: 71/100). CMA stopped.
- Isaac: second attempt also killed by the guard (load1 22-25 > 20 during warm-up). No Isaac result.

## 07:10
- Isaac cross-check ran (after fixing the cause of the earlier kills: an 8 GB cgroup OOM, not the load trip; now
  MEM 15): patched deploy, back, N=5: 0/5 got up; with friction 1.2 on the hands: 0/5. Every trial falls back at
  the push and never stands, so the hand-over is not reached. Plots frames/isaac_v6_*.png. Details in README.md.
- SCRIPTED_README_FOR_ROBOT_DAY.md written (commands for check / replay / dry-run / ramp-only / run, what to watch,
  the mat requirement, the Isaac warning). The replay of a recorded simulated run was tested: exit 0, and a key
  press gives DAMP.
- Robustness: CMA sc_rob1 (half the conditions at low friction, stronger speed penalty) is running; variants with a
  slower arm swing are being measured on seeds 7 and 11.

## 07:45
- New pick traj/getup_v7.npz (= getup.npz) = v6 + wrist pitch bias -1.3 rad while the hands are on the floor
  (found from the Isaac failure: the wrists folded forward under load in Isaac and backward in MuJoCo). MuJoCo:
  seed 7 87/100, fresh seed 11 94/100 (181/200; v6 179/200), friction >= 0.6 143/143, pads 100/100, wrist
  speed > 0.9x limit 0/200 (v6: 3/200), runner closed loop 19/20, file check passes. Frames getup_v7_nominal.png
  looked at (hands palm-down on the floor).
- Isaac with the bias (trial 0): it gets through the push into the crouch for the first time, then falls back
  when the arms swing; a retry fires. Not standing yet. A run with the bias held longer (wb13b) is paused by the
  guard (system load ~27 from another Kit job).
- Did not help: a slower arm swing, low-friction-weighted CMA (see experiments.md sc-8).

## 07:50 (final for this round)
- Pick: traj/getup_v7.npz (= getup.npz). MuJoCo seeds 7+11: 181/200; friction >= 0.6: 143/143; pads 100/100;
  runner closed loop 19/20; no wrist speed exceedance.
- Isaac (real patched SONIC deploy, back): 0/12 stood (v6 10 trials, v7-type 2 trials). With the wrist bias the robot
  reaches the crouch but falls back when the arms swing. The hand-over was never reached. Front start: not supported.
  Stock-deploy fallback: not run (nothing to hand over).
- SCRIPTED_README_FOR_ROBOT_DAY.md is ready. CMA stopped. No jobs of mine are running.

## 08:50 (final)
- Isaac, full get-up from lying: still 0 stood (about 36 trials: 12 harness trials + 24 batch variants). No plan
  variant fixed the sitting-to-crouch transition (pelvis ends ~45-50 deg back, needs ~25 deg forward).
- Isaac, from v7's crouch (teleport, simulator only) through the real harness (patched deploy, gate, 10 s idle):
  4/5 PASS; trial 0 tilted to 30.7 deg after SONIC's start and recovered (counted FAIL). frames/isaac_ho_crouch_v7b*.png.
- MuJoCo regression: v7 unchanged, 181/200 (>= 85 %). No new plan promoted.
- No jobs of mine are running.

## 09:25 (final, extended round): NEW PICK v8
- traj/getup_v8.npz (= getup.npz) = v7 with feet closer under the hips before the push (knees 2.88, ankles -0.6/-0.87
  at the first two tuck keys). Found in Isaac batch b4 (1 of 10 transition variants).
- Isaac, from lying on the back, real harness + patched deploy + gate + 10 s idle, 2 x N=5: stood 10/10; hand-over
  7 PASS, 1 INVALID fell (sim 0.73x real time), 2 deploy crash at start (port 5557 in use). Not randomised.
- MuJoCo: seeds 7+11 184/200 (v7 181); friction >= 0.6 142/143; pads 99/100; wrist speed >0.9x 0/200;
  runner closed loop 20/20; file check and replay pass.
- No jobs of mine are running.

## 09:58 randomised Isaac test of v8
- handover_rand.py (copy of the harness) + run_isaac_rand.sh: real time, gate, patched deploy, 10 s idle, friction
  0.4-1.2, torso -1..+3 kg, PD x0.8-1.2, random yaw/pitch/roll and joints +-0.15, private deploy debug port.
- 15/20 stood + hand-over PASS. 5/20 push failed (torso +0.8..+2.7 kg with PD x0.89-0.94), retry missed (x-axis z 0.29
  vs 0.3), aborted lying -> damping. 0 timing-invalid, 0 deploy crashes.
- Forced aborts: push -> lies low (safe); rise at 0.42 m -> drops into a squat at <= 1.1 m/s, then tips over; near
  standing not measured (that trial had already failed the push).
- No jobs of mine are running.

## 10:50 robot-side runner in Isaac
- handover_runner.py + run_isaac_runner.sh: runner/getup_scripted.py (unchanged) drives lowcmd in Isaac with its own
  gate, finished check, take-back and ZMQ start sender; v8, patched deploy v3, randomised, real time.
- run_v8b: 8/10 PASS; 2 push failures damped by the runner's floor tilt limit (110 deg) before any retry.

## 11:24 (final) v9 promoted
- v9 = v8 + retry_fwd_z 0.0 (player_core reads it; v8 unchanged). MuJoCo 184/200 (= v8). Isaac: 4/5 of v8's failed
  conditions rescued by one retry; fresh 20: 18/20. getup.npz = v9, sha256 8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c.
- Runner (layout pins v8; floor tilt limit 110 deg damps before the retry) must be updated for v9's retry to matter.
- Abort at 20 s: sits down, falls onto the back within 1.2 s, pelvis <= 0.9 m/s.
- No jobs of mine are running.
