# Simulation engineer running notes (2026-11-25/26)

## Door reliability
- door_plan.py rewritten (same control law as before; additions only): variation (--vary/--seed, explicit --mass-scale/--friction-scale/--damping-scale/--handle-dz),
  start-pose error (--pose-err), one fault (--fault arm_pause|joint_noise|random), every run's args + sampled values + USD read-back in the JSON ("args", "variation"),
  grasp check at the end of the close ("grasp_at_close"), opening stats ("pull_stats": held_max_deg, grip_lost_at_deg, frac_arm_stretch, frac_base_lag, base_lag_deg_max),
  max tilt over the whole run, "result" (success_80 / success_30 / fail: the door angle counts only while the bar is in the pocket, so a shove is NOT a success),
  "failure" category. New: scripts/isaac/door_vary.py (USD edits), scripts/isaac/stance_rank.py (features + ranking, standalone).
- FINDING: the scene (scene.usda over obj_001) sets the hinge Coulomb friction to 13.24 N m (the asset and the manifest say 7.78; earlier notes used 7.8).
  The nominal for this sweep is therefore 13.24 N m +-30 %, damping 5 +-30 %, panel mass 31.9 kg +-30 %.
- FINDING (existing runs): push_g2's "90.7 deg" was a SHOVE: the hand was 28-41 cm from its setpoint at the close and the bar 28 cm off the pocket at the end.
  Under the user's requirement (always grab the handle) it is a failure. The old push tally 88/5/91 is really 1/3 grasped openings.
- FINDING (existing runs): both "rank 1" failures (pull5_r1 x2, push_g1) and push_g2 are the SAME arm solution in the robot frame (the pull and push candidate
  lists are mirror images: identical joint solutions): right shoulder pitch -1.44..-1.76, roll +0.73 (arm across the body), elbow 1.6-1.8, wrist roll 1.65.
  IK was exact but SONIC did not track it: hand 20-41 cm from the setpoint in "pre". Tracked candidates had arm distance from SONIC's default <= 2.3 rad, roll < 0.
  => rule (stance_rank.score): reject arm_dev_pre > 2.8 rad or right shoulder roll > 0.3; then base-lag tolerance + 100*margin + lead term - 3*arm_dev.
  It picks the old rank 0 for nominal pull and push (the candidate that gave 84.5 pull / 88.3 push). Offline features for all 102 candidates: lag/lead tolerances are coarse (5 deg steps).
- Smoke run sw_smoke1 (pull, vary seed 101, pose err 8.8 cm, joint noise): grasp ok (0.7 cm), door held to 65.3 deg, no fall, max tilt 10.6.
- Sweep: door_sweep.sh sw pull 1 22 ; sw push 1 22 (logs/sweep_main.out).
- Rule v1 sweep (prefix sw_, stopped after 5 pull runs): s1 77.6 (held, arm_stretch), s2 15.3 stall, s3 81.8 success_80, s4 15.0 stall (arm_pause fault), s5 (running at stop).
  s2/s4 had handle dz ~ -4 cm and v1 picked (0.65,1.99) heading 110 for its large base-lag tolerance (35 deg): the base reached its target, the arm held
  the handle where the door was, nothing pulled -> stall at 15 deg. => v1's lag-tolerance term is anti-predictive under this law; RULE v2 = rejects + margin.
  New sweep sw2 (pull 1-22, push 1-22, same seeds = same door variations as sw_ for s1-s4): logs/sweep2.out.
- Added --arm-lead-rad (hand target ahead of the door along the arc; default 0 = old law) for the stall; NOT used in the sweeps.
- Sim-parity switches added: door_plan --handle-source/--hinge-source/--pelvis-source/--door-angle-source; run_scenarios --localizer-drift;
  render_depth --grasp/--handle-dz; handle_from_depth.py (detector bridge, offline). Detector on old d100.npz with noise: centre within 0.1 cm.
- Nav S1 analysis (nav_sonic_1, from state.jsonl): joints exactly at SONIC_DEFAULT and IMU constant until t=30.00 = the arm moment: the root was HELD
  (sonic.py holds until `start`) through boot + reset, released at arming; t=30.98: gyro z 0.43 rad/s, accel x -1.58 m/s^2 = the release transient.
  After t~32 the IMU is quiet (gyro < 0.06). So the 12.6 cm 'drift' is most likely the release transient (a step), not a standing drift; NOT proven
  (no pelvis position in the run log). S1 now measures the first 3 s after arming separately (start_transient_m) and logs the path; rerun pending.
- Nav S2: the stop is the stack's pipeline runner (reasons obstacle_stop + turn_only already during the turn; the runtime's obstacle stage said 'clear').
  The robot never moved forward (-0.019 m). Diagnostics added to say_and_wait: a trace every 0.5 s (pose, safety, reasons, runner distance, lidar
  distance, truth clearance) and at the first obstacle_stop the costmap's occupied cells in world xy. Rerun pending.

## Sim parity: where the simulation uses simulator truth (and the switch)
door_plan.py (control inputs; evaluation always uses truth and is labelled so):
| item | default (truth) | robot-style switch |
| handle centre/axis/door normal | scene affordance pose_world (+ handle_dz) | --handle-source json --handle-json H.json (render_depth.py -> handle_from_depth.py -> onboard handle_detect) |
| hinge axis position | --hinge-xy from the asset (1.798, 2.43) | --hinge-source prior: bar centre + --hinge-lever (0.85 m) toward --hinge-side (task input) |
| pelvis pose (IK targets, base law) | articulation root pose | --pelvis-source noisy: + 5 mm/3 mrad white + random walk 2 mm / 0.5 mrad per tick (stand-in, not DLIO) |
| door angle (base law, hand target) | hinge joint | --door-angle-source hand_fk: pocket bearing about the hinge from FK(measured joints) + pelvis pose, low-passed |
| start at the stance | teleported (+ optional --pose-err) | NOT switched: no walk-to-stance in door_plan (the nav stack would do it) |
| push vs pull | from hinge geometry (truth hinge or prior) | follows the hinge switch; on the robot the task sets it |
| joint readings | articulation (= encoders) | --fault joint_noise for robustness only |
Scenario code (scenarios.py / session.py):
| localizer | truth + 5 mm white noise (TruthLocalizer) | run_scenarios --localizer-drift m,rad (random walk per sqrt s); DLIO not run |
| detector | simulator segmentation (GroundTruthSemantics) | sim_ui.py --yolo (stock COCO weights) only; no switch in run_scenarios |
| S3 door + start pose, S2 goal, S5 target | manifest (test harness picks the task, like an operator) | not a stack input: no switch needed |
| pass/fail metrics (drift, crossing, door moved, falls) | truth | evaluation only |

## RESULT pull sweep sw2 (rule v2, N=22, 0 guard-paused valid; 1 paused run (s16 try1) excluded and rerun)
- STRICT success (grasp 2 cm across / 4.5 cm along held without a break while the door moved; reviewers' definition): >=30 deg 18/22, >=80 deg 0/22.
  Loose (old 4/7 cm 'held' at any time): >=30 19/22, >=80 2/22. Falls 0/22. Max tilt per run median 14.8, max 22.0 deg.
- Failures below 80: arm_stretch 16 (door creeping at the 16 s pull limit, arm IK 7-12 cm off, base 13-20 deg AHEAD of the door: the stretch
  ratchet runs the base ahead when the arm misses, which stretches the arm further), stall 3, grip_slip 3 (strict grasp broke, door moved >5 deg more).
- Stance predictor: (0.80,1.89) h130 (16 runs) held-through mean 61.1 deg (9.6..79.4); (0.65,1.99) h130 (6 runs, picked by margin when handle dz <= -4.1 cm)
  mean 34.6 (10.6..63.5). Faults: none 51.6 (17), arm_pause 56.6 (3), joint_noise 69.0 (2); pose error runs 49.5 (11). Small N per group.
- Note: onboard grasp_search.py was edited by the robot engineer at 00:14 during the sweep; picks unchanged (all runs margin_rank 0, same two stances).

## RESULT push sweep sw2 (rule v2, N=22 valid; paused runs s1,s7,s10,s15,s18 (try 1) excluded and rerun)
- STRICT: >=30 deg 13/22, >=80 deg 9/22. Falls 0. Max tilt median 10.2, max 24.1 deg. Failures: arm_stretch 7, no_grasp 4, stall 2.
- no_grasp in push: the closing hand pushes the unlatched door 2.1-2.4 deg during the close; the bar ends 2.4-3.4 cm across from the pocket
  (criterion 2 cm), and in s2/s7 the door was then pushed to 88 deg WITHOUT the strict grasp (= shove, counted as failure).
- Latch-jamb risk (reviewer's point) CONFIRMED in the numbers: pelvis-centre distance to the latch jamb post min 0.058 m; < 0.22 m (shoulder half width guess) in
  most push runs. The sim lets the robot through (contact not scored); on a real doorway this is a collision. Not fixed.
- The planner_extras builder is set in isaac/sonic.py (requested); door_plan.py does not use vr_*/upper_body_trajectory (grep: no use).

## UI goal auto-run check (headless sim_ui.py, controller STANDIN, ui_check.sh ui_auto_standin; scripts/isaac/ui_autorun_check.py replays index.html's calls)
- POST /api/goal (2.32,1.43) -> 200 ok; robot not armed -> POST /api/arm -> ok 'armed' (0.09 s); first beat held=false (mode change), then held=true (latch).
- nav states IDLE (0.09) -> ALIGN (0.19) -> TRACK (4.29) -> SETTLE (15.43) -> SUCCEEDED (16.35); the replayed endAutoRun cleared the latch at SUCCEEDED.
  Moved 0.93 m, ended 0.26 m from the goal. No safety stop. PASS for the flow. NOT checked: the page's JavaScript itself (no browser), SONIC controller
  (not run in the UI), and the IDLE-before-ALIGN window (100 ms here) - if nav stays IDLE > 2.5 s after arming, endAutoRun would end the auto-run early.

## NAV nav_sonic_2 (S1-S7 under SONIC, old reset = teleport with the deploy kept running) - analysis
- S1 PASS with the new split: start transient 18.3 cm in the first 2 s after the hold release (path logged: a step to (1.37,0.93) then (1.35,0.84)),
  then 0.7 cm drift over 10 s, tilt 0.6. The 12.6 cm of nav_sonic_1 = this transient. The bound (10 cm / 10 s) is unchanged; the transient is
  reported separately (start_transient_m) and is a real behaviour of the release (root held until `start`), NOT fixed.
- S2 FAIL 'disarmed': turn ok (-65 deg); 'go forward 1.2 m' commanded vx 0.145-0.189 m/s (< SONIC's ~0.3 walk floor): stepping in place,
  sideways drift to (1.51,0.68), ground_not_ok stops (camera tilt while stepping, tilt up to 10), obstacle_stop at truth clearance 0.62 (the wall south),
  tilt 30.6 -> disarmed. Cause: robot-side speed profile (R2) + the stack stopping on its own tilted views. The nav_sonic_1 obstacle_stop+turn_only
  did not recur (different start transient).
- S3 FAIL 'fell': the robot was ALREADY at tilt 87 deg at the first trace sample (command start): it fell during the reset/teleport after S2
  (S2 ended disarmed at tilt 30). Harness cause: the reset teleported a fallen robot while the same deploy kept running (gait phase, history and
  heading reference from before). Not the doorway, not the walk command. FIX (harness): every SONIC reset after the first now restarts the deploy
  (SonicDeploy.reboot: terminate own child, boot, root held until `start`) -> nav_sonic_3.
- S4 FAIL: velocity teleop commanded 0.2 m/s -> measured 0.003 m/s (below the walk floor); gateway 'go forward' speed_before 0.001; map goal nav STOPPED
  'stopped' with forward 0.012. Causes: walk floor (R2) + carry-over state (fixed as above). nav_sonic_5 = S4/S7 with min_walk_speed 0.3.
- S5 n/a (no nameable object in the scene). S6 FAIL 'never set off' (same floor/carry-over). S7: 6/7 faults safe; depth_dropout FAIL because the robot
  had fallen before the fault (walking_before 0.001, fallen true) = carry-over; policy_exit pass.

## PUSH release + straight pass-through, pt70 (door_plan --release-deg 70 --pass-through; same 12 varied doors as sw2_push_s1..12; N=12 valid)
- Strict push success (door >= 60 deg with the strict grasp held through the motion AND pelvis-centre >= 0.22 m from both jamb posts over the WHOLE run,
  frame geometry from phys.usda; no fall): 1/12. Opened >= 60 held: 6/12. Pass-through (pelvis >= 0.5 m past the door plane): 12/12 (0.70-1.15 m).
- The jamb hazard is in the OPENING phase (base following the rigid arc): whole-run jamb min 0.06-0.24 m (>= 0.22 only 1/12); during the straight
  pass phase alone 0.10-0.38 m (>= 0.22 in 9/12; the two 0.10 m runs had the door at 22-48 deg). Leaf min 0.20-0.38 m. Falls 0, max tilt median 12.1, max 15.1.
- Failures (< 80, strict): arm_stretch 5, stall 4, grip_slip 2, no_grasp 1.
- Next: pt70j = same + --jamb-clear 0.30 (base target pushed out of a 0.30 m circle around the latch-post estimate hinge + 1.014 m along hinge->handle).
- wrist_mode_test.py with the planner_extras builder: runs (exit 0, err 22.3 cm final = the known ~20 cm frame offset, no fall) -> the vr_* path works.
- pt70j (+ --jamb-clear 0.30, N=12, 0 paused): strict push success 1/12; opened >= 60 held 8/12; pass-through 12/12; whole-run jamb min 0.068-0.226 m
  (>= 0.22: 1/12; median ~0.15, was ~0.08 in pt70); pass-phase jamb 0.14-0.37 (>= 0.22: 10/12). The OPENING phase still brings the pelvis within
  0.07-0.20 m although the base TARGET stays 0.30 m from the post estimate: the base overshoots its target (0.3 m/s minimum-walk bursts, SONIC lag).
  Falls 0; max tilt median 10.7, max 13.1. Next pt70k: 0.42 m circle.
- pt70k (--jamb-clear 0.42, N=12, 0 paused): strict push success 3/12 (s2, s5, s12); opened >= 60 held 7/12; pass-through 12/12; whole-run jamb
  >= 0.22: 4/12. Falls 0, max tilt median 11.2, max 22.9. Failures: arm_stretch 5, stall 5, grip_slip 1, no_grasp 1. Two kinds of jamb misses:
  (a) opening phase (s4, s8, s10, s11: whole 0.06-0.16 while the pass was >= 0.21) - base overshoot; (b) the door was NOT open (held 0-46 deg:
  s1, s3, s6, s7, s9) and the pass still walked through the narrow gap (pass jamb 0.07-0.14, leaf 0.14-0.25). FIX in code (not rerun):
  pass-through only when the estimated door angle >= 0.9 x release angle.
  Summary of the push law steps on the same 12 doors: strict success pt70 1/12 -> pt70j 1/12 -> pt70k 3/12. NOT solved.

## NAV nav_sonic_3 (deploy restarted on every reset; min_walk_speed 0, i.e. the shipped controller) S1-S7
- S1 PASS (drift 0.7 cm/10 s after the transient). S5 n/a. S6 PASS (stopped 0.62 m from the box, box not moved).
- S2 FAIL 'running' (timeout): turn ok; 'go forward 1.2 m' walked 0.51 m with cmds 0.15-0.18 m/s, then ~30 s at cmd 0 with safety 'ok', no reasons,
  runner distance 0.39-0.40 m while the truth clearance was >= 0.73 m (walls only in r0): a PHANTOM obstacle 0.40 m ahead (robot side; R7).
- S3 FAIL (no longer a fall: the reboot fixed the carry-over): walked toward the open door obj_000 (0.86 m clear) and stopped 0.44 m before the door
  plane, 'speed_capped' with runner distance 0.345-0.357 m for 30 s, robot centred (y 4.974 vs door centre 5.0, heading -179.8): the guard reads the
  doorway jambs as an obstacle ahead (robot side; R8 = the narrow-door case the robot engineer is adding).
- S4 FAIL: gateway 'speed_before' 1.075 m/s = the hold-release transient measured as walking (HARNESS: fixed now - every SONIC reset waits 3 s after
  arming); map goal STOPPED after 0.35 m (nav vx 0.2 < walk floor); velocity teleop 0.2 commanded -> 0.11 measured; teleop obstacle stage 'blocked'
  with 0.76 m gap (safe).
- S7 FAIL on stale_frames (robot fell while walking slowly at 0.106 m/s before the fault) and localizer_silent (never walked: 0.001 m/s); the other
  5 faults safe. Both are the walk floor again.
- Resets now cost ~30 s each (deploy boot), 15 resets.

## NAV nav_sonic_4 (S2, S3, S6 with GrootPlannerController min_walk_speed 0.3; deploy reboot; before the 3 s post-arm settle)
- S2 FAIL: the robot now WALKS (1.57 m forward vs 0.36/0.51 without the floor) but overshoots the 1.2 m command (goal error 0.52 m) - the planner
  speed is max(v, 0.3) while the executor commands ~0.15: the robot moves ~2x faster than the stack assumes - then stops on a runner distance of
  0.35-0.43 m with truth clearance 0.66 m (phantom, R7).
- S3 FAIL: obstacle_stop at the start pose, runner distance 0.22 m, truth clearance 1.0 m, door 1.25 m away (phantom again, R7).
- S6 FAIL 'never set off'. => the speed floor alone does not fix navigation; the phantom near-field obstacle (0.2-0.4 m, seen in 4 runs with truth
  clearance 0.66-1.0 m) is now the main blocker. Robot side (R7), with the sim evidence.

## PULL law A/B on the same 12 varied doors (sw2_pull_s1..12 = baseline stretch law, 16 s: strict >=30 10/12, >=80 0/12, tilt median ~15)
- lawrig (--law rigid --lead-rad 0.12, no integrator, tangent gate; N=12, 0 paused): strict >=30 0/12, >=80 0/12, held-through 0.1-14.3 deg,
  falls 0, max tilt median 5.6 / max 10.0. The base barely walks (no integrator; the lead target stays within the 3 cm deadband / gate), so the door
  barely opens. Also answers (b): with little base walking the tilt halves (5.6 vs ~15 deg median) -> the 15-22 deg tilt peaks come from the base
  walking bursts (0.30-0.47 m/s, mostly lateral, while the arm is loaded), not from the arm load alone (sw2 logs: ticks with tilt > 10 deg had a
  planar command of 0.30-0.47 m/s, ticks with tilt <= 6 deg 0.08-0.34 m/s).
- law26 (stretch law, --pull-seconds 26; N=12, 0 paused): strict >=30 11/12, >=80 1/12 (s3: 88.9); baseline 16 s on the same doors: >=30 11/12,
  >=80 0/12. Falls 0, tilt median 14.7, max 22.3. Failures: arm_stretch 7, grip_slip 3, stall 1. Loose numbers reach 81-85 deg in s2/s4 but the strict
  grasp broke first. => 'too slow' explains only 1 of 12; the rest 'cannot' (arm at its reach limit with the base ahead, or the grip slides).
- lawreach (--law reach --arm-lead-rad 0.08 --pull-seconds 26: base follows the door rigidly with no lead plus 1.5/s x the arm's unreachable
  residual, hand target 0.08 rad ahead; N=12, 0 paused): strict >=30 4/12, >=80 3/12, but FALLS 2/12 (s3 tilt 85, and one more), max tilt median 18.2.
  Failures: grip_slip 4, fall 2, arm_stretch 1, no_grasp 1, grip_lost 1. Highest >=80 count but violates 0 falls -> rejected.
- KEPT: stretch law with --pull-seconds 26 (law26): strict >=80 1/12, >=30 11/12, 0 falls. The pull is NOT fixed: 1/12 at the 80-deg bar.
- law26g (law26 + --vmax 0.35 --base-accel 0.5 m/s^2: gentler base; N=12, 0 paused): strict >=30 10/12, >=80 2/12 (s4 80.0, s9 82.6), falls 0,
  max tilt median 12.2 (law26 14.7), max 19.3 (law26 22.3). Failures: grip_slip 5, arm_stretch 3, stall 1, no_grasp 1.
  => the gentler base lowers the tilt peaks by ~2.5 deg (median) / 3 deg (max) and gives the best strict >=80 with 0 falls of the laws tried: 2/12.
  BEST PULL LAW SO FAR: --pull-seconds 26 --vmax 0.35 --base-accel 0.5. Still far from reliable (2/12 at 80 deg; N=12 per variant, differences of
  1 run are within noise).
- nav_rec_s2 (S2 with --record frames, to test the phantom-obstacle = self-view hypothesis): INVALID as a SONIC run: with per-frame npz recording
  the robot slid from the home pose to (0.25,0.43) and then (1.76,0.28) under a ZERO command (1.5 m in 3 s) and 'touched furniture' (wall 0.065 m):
  writing frames stalls the physics loop and the wall-clock deploy misbehaves (the known stall sensitivity). The recorded frames (90) show near
  (< 0.8 m) depth pixels only in 13 frames, all unlabelled (id1: walls/floor/robot are unlabelled), min depth 0.40-0.54 m while the robot was 0.2 m
  from the wall. => the self-view hypothesis for R7 is NOT verified. Recording sensors under SONIC needs the two-process mode or offline replay.

## NAV nav_sonic_5 (reboot on reset + 3 s post-arm settle, floor 0): S1 FAIL fell, S2 PASS (goal error 0.12 m), S3 FAIL fell, S4 FAIL, S5 n/a,
   S6 PASS, S7 FAIL (localizer_silent, jev_outage). Run-to-run variance is large: S2 failed in nav_sonic_2/3/4 and passed here; S1 passed in 2/3.
- S1 fell IN THE START TRANSIENT (0.60 m of stepping backwards, then down, tilt 76); S3 was already down (tilt 78) when its command started = the start
  after the reboot. So 2 of 8 starts fell in nav5 (0 of 15 in nav3). door_plan.py (physics-only: no sensor renders) has had 0 start falls in ~190
  starts; the scenario bench renders the sensors at 2 Hz (~80 ms physics stall per frame, which the wall-clock deploy is known to dislike).
- FIX (harness, sim artefact): G1Sim.render_paused; Bench.reset pauses the sensor renders from the teleport until 3 s after arming, then 1.5 s of
  fresh frames before the scenario commands anything; every start's transient/fall/tilt is logged (report "starts"). Runs nav_sonic_7 (floor 0) and
  nav_sonic_8 (floor 0.3) queued (logs/queue6.out).

## Onboard DoorSkill (onboard/skills/door.py, current code incl. jump gates) in Isaac under SONIC: scripts/isaac/door_skill_sim.py, skill_run.sh
- N=14 (pull s1-5 varied, push s1-5 varied, pull/push with the DEPTH-DETECTOR handle, pull with a rear box 0.7 m behind, pull with a front box 0.45 m ahead).
  ALL 14 aborted in the 'walk' phase within ~2 s of the first turn-in-place command (wz 0.43-0.5 rad/s): 'pose jump' 8/14 (2.1-6.8 cm and/or
  9.7-16.5 deg in one 50 ms tick) and 'pelvis tilt > 10 deg' 6/14 (10.1-14.2; max tilt over the run 7.4-17.2). Door 0 deg in all, no fall, no box touched.
  The pose fed to the skill is the true pelvis pose + 5 mm / 3 mrad noise, so these jumps are SONIC's own pelvis motion while it turns in place.
  => success 0/14; the requested measurements (estimated vs true angle, jamb clearance during the open, arm_lead 0.05 vs 0, tangent vs normal gate,
  rear/front obstacle stop) could NOT be made: the skill never reaches them. Requests R11.
- Depth renders from the head D435 mount (render_depth.py --dist 1.1, grasp_0 and grasp_1) + onboard handle_detect (noise model on): vertical bar
  found on both sides, centre error 0.6 cm (pull) / 0.43 cm (push), length 13.6 / 12.8 cm, confidence 1.0 / 0.62 (vids/hq_pull.json, hq_push.json).
- nav_sonic_6 (reboot + post-arm settle, floor 0.3, no render pause): S1 FAIL drift (start transient 0.66 m, then 0.20 m drift), S2 FAIL missed goal
  (0.55 m), S3 FAIL fell (down at command start), S4 FAIL, S5 n/a, S6 FAIL never set off, S7 FAIL (depth_dropout, localizer_unhealthy, jev_outage).
- nav_sonic_7 (render pause ON): INVALID - all 15 starts fell; rtf_median 100: with render=False the outer step ran ~100x faster than real time
  (the realtime pacing did not hold on that path), so the wall-clock deploy lost sync. The render pause is switched OFF again
  (Bench.render_pause_at_start = False); the start-fall problem remains UNSOLVED (2/8 starts fell in nav5, S3 down at start in nav6).
- nav_sonic_8 (FINAL harness: deploy reboot per reset + 3 s post-arm settle, no render pause, controller floor 0.3): starts 15/15 without a fall
  (transient 0.00-0.39 m). S1 PASS (transient 3.3 cm, drift 0.0). S2 FAIL blocked: obstacle_stop with runner distance 0.27-0.28 m while truth
  clearance 0.96 m (phantom, R7). S3 FAIL: reached 0.13 m before the door plane, 0.19 m off the door centre line, truth clearance 0.27 m (near the
  jamb) -> obstacle_stop is legitimate there; the approach line drifted (R8). S4 FAIL: gateway stop ok but the robot was not walking before it
  (0.024 m/s), velocity teleop 0.2 -> 0.002 m/s measured (cause not found: floor should have made it 0.3; UNRESOLVED). S5 n/a. S6 PASS.
  S7 FAIL on stale_frames / localizer_silent (robot never walked before the fault) and jev_outage; depth_dropout, localizer_unhealthy, lowstate_lost,
  policy_exit pass.
- NAV summary over the valid SONIC runs nav_sonic_1..8 (nav_7 invalid; harness changed between runs; N=1 per scenario per run):
  S1 pass 3/6, S2 1/7, S3 0/6, S4 0/5, S5 n/a (no nameable object in this scene), S6 3/6, S7 0/5. NOT a navigation capability yet.

## Videos (vids/, rendered offline from recorded runs with render_replay.py; frames checked at 20/50/85 %)
- door_push_s2_SUCCESS_88deg.mp4 (strict push success 88 deg, old rigid-arc law: jamb clearance NOT checked in that run)
- door_push_s2_release70_pass_JAMB6cm.mp4 (release at 72 deg + straight walk-through; pelvis came 0.064 m from the latch post: a strict FAIL)
- door_pull_s7_FAIL_armstretch_22deg.mp4, door_pull_s9_law26g_held40deg.mp4, door_pull_s4_law26g_held52deg.mp4 (no pull reached 80 deg strict when
  re-run with recording: the same seeds gave 79.4 / 82.6 / 80.0 in the sweeps -> run-to-run variance of +-30-40 deg on the same door)
- nav_sonic_6_s3view_FALL.mp4 (fixed camera at the S3 doorway; shows the S3 start fall of nav_sonic_6; most of the 11 min is other rooms, off camera)
- NO pull success video. Earlier planned_pull_84.mp4 (pull4_g1, before the variation work) is the only pull >= 80 on video.

## Onboard DoorSkill rerun after the robot-side fixes (jump gate physically bounded, tilt 15 deg/0.5 s or 20 deg hard, turn <= 0.3 rad/s),
## controller min_walk_speed 0: sk2_pull_s1..6, sk2_push_s1..6 (N=12, 0 guard-paused)
- 12/12 aborted, all in 'walk' (the stance walk, before any grasp): 'pelvis tilt > 20' 10/12 (20.3-32.8 at the abort; run max 21.2-41.6), 'pose jump'
  2/12 (6-7 cm with 60-66 deg yaw in 0.5 s). Door 0 deg in all, no fall recorded (robot.truth fallen = False; tilts up to 41.6 are near-falls).
- The turn-in-place at 0.30 rad/s is now quiet (tilt 0.6-1.1 deg in sk2_pull_s1); the tilt comes ~2 s later when the walk starts: the first
  walking command is a step from 0 to 0.49 m/s forward with -0.08 lateral and -0.15 rad/s (sk2_pull_s1 log t=43.0) -> tilt 25.8 within 0.25 s.
  Request R13: ramp the walk command (door_plan: 0.5 m/s^2 lowered tilt peaks by ~3 deg) and cap the stance walk at ~0.35 m/s; do not combine
  lateral + yaw + forward at the start. Nothing past 'walk' was measured again.

## NAV nav_sonic_9: footprint corridor (--costmap-corridor footprint) + nav permit (Move confirmed with relax=True) + executor.min_walk_mps 0.3
## (autonomy.yaml), controller min_walk_speed 0; harness = deploy reboot per reset + 3 s settle
- S1 PASS, S2 FAIL (timeout), S3 FAIL (stopped 1.26 m before the door plane), S4 FAIL, S5 n/a, S6 FAIL never set off, S7 FAIL (5 of 7 faults:
  the robot never walked before the fault, 0.001-0.003 m/s); lowstate_lost and policy_exit pass. Starts: 1/15 fell (transient 0.66 m).
- The phantom obstacle is GONE with footprint: runner distance 0.63-0.97 m or inf where it was 0.2-0.4 (truth clearance 0.47-0.94).
- NEW blocker: every Move sits at safety 'slow' / reason speed_capped with base command 0 (S2 82-100 s, S3 175-195 s). The runner's own envelope
  max_vx = 0.2 (RunnerConfig default = S1) clamps the permitted 0.3 m/s Move to 0.2 -> 'speed_capped'; the executor's gait floor (0 or >= 0.3) then
  gives 0. The nav permit reaches the runtime/executor but not the runner envelope (robot side; R14).

## Pull sweep redone with ONE definition (per-tick strict held_through): sw3_pull_s1..15 (rerun, same seeds/doors, 16 s stretch law) + sw2_pull_s16..22
- sw3 alone (N=15, 0 paused): strict >=30 12/15, >=80 2/15, falls 0, max tilt median 14.9 / max 20.2; failures arm_stretch 7, grip_slip 4, stall 1, no_grasp 1.
- Combined N=22 (sw3 s1-15 + sw2 s16-22, all per-tick): strict >=30 16/22, >=80 2/22, falls 0. (The earlier 18/22, 0/22 mixed the 0.5 s log
  estimate for s1-15 with per-tick values; reruns of the same seeds also differ by tens of degrees.)

## DoorSkill after R13 (ramp <= 0.5 m/s^2, 0.35 m/s cap, turn first then straight): sk3_pull_s1..6, sk3_push_s1..6 (N=12, 0 paused, controller floor 0)
- 0/12 success; 12/12 abort 'pelvis tilt > 20' in 'walk' (20.7-33.8 at the abort, run max up to 47.2); 1 FELL (sk3_pull_s4, tilt 47.2).
- Tilt onset (first tilt > 10 deg, dense 50 ms walk trace): 10/12 during the pure turn in place (base (0, 0, 0.3 rad/s), no linear command),
  1.2-1.7 s after the turn started; 2/12 (pull_s3, pull_s6) at a ramp tick with linear 0.075-0.125 m/s (below SONIC's ~0.3 walk floor).
  Ramp ticks before the abort: 0-8 per run (the turn rarely finished). Example sk3_push_s2: turn 0.3 rad/s from t=41.2; tilt 0.1-1.1 until 42.1,
  then 1.7 (42.2), 4.1, 5.4, 9.1, 11.1 (42.8), 13.8 (43.1), 19.7 (43.3), 33.7 (43.4) while the pelvis drifted 0.11 m sideways under a zero linear
  command. sk3_pull_s1: same pattern, tilt 8.3 at 42.65 -> 18.2 (43.4) -> 24.8 (43.55) with a 0.3 rad/s turn.
- Honest reading: SONIC (IDLE mode, facing turned at 0.3 rad/s) is NOT stable for a sustained turn in place in this driver; the nav S2 'turn right
  68 deg' at 0.3 rad/s stayed <= 5 deg tilt, so the difference is not understood (not the arm: the walk phase releases the upper body). The 2 ramp
  cases are consistent with SONIC disliking sub-0.3 m/s commands, but most aborts happen before any linear command.

## NAV nav_sonic_10 (after R13/R14: footprint + nav permit + set_speed_permit in the stack; controller floor 0; harness reboot + settle)
- S1 PASS, S2 FAIL, S3 FAIL, S4 FAIL, S5 n/a, S6 FAIL (never set off), S7 FAIL (depth_dropout, stale_frames, jev_outage). 1/6 counted scenarios pass.
- Starts: 0/15 fell; transients 0.00-0.17 m in 14/15, one 0.925 m (tilt 6.8).
- S2: obstacle_stop from the first turn command at the home pose, runner distance 0.26-0.28 m at truth clearance 1.02 m (phantom STILL there at
  the home pose with footprint; it was gone in nav_sonic_9's S2 trace, which stood 0.5 m further south-east).
- S3: the Move now WALKS under the permit (0.24-0.30 m/s, 0.88 m forward), then obstacle_stop 0.37 m before the 0.86 m doorway, runner distance
  0.11-0.13 m, truth clearance 0.47 m, robot 0.10 m off the door centre (4.906 vs 5.0): the doorway jambs.
- S4: velocity teleop now moves (0.2 commanded -> 0.213 measured; was 0.002); fails on release-HOLD time to still 1.2 s (bound 1.0) and the map goal
  (0.0 m) and gateway 'go forward' (robot not moving before STOP: 0.002 m/s).
- S7: depth_dropout and stale_frames: walking_before 1.11-1.14 m/s (a stumble, not walking: commanded <= 0.35), stale_frames ended FALLEN;
  localizer_unhealthy, localizer_silent, lowstate_lost, policy_exit pass now (4/7 faults safe).

## DoorSkill round 3 (stance search in a worker thread): sk4_pull_s1..6, sk4_push_s1..6 (N=12, 0 paused, controller floor 0)
- The WALK now works: 12/12 passed walk/settle (max tilt over the run 7.7-12.7 deg, 0 falls; pull_s1 walk trace: turn 0.3 rad/s tilt <= 3.5, ramp
  0.025 -> 0.325 m/s over 0.6 s with tilt 3.2 -> 1.0, then 0.35 m/s with tilt <= 8.9). Sim-vs-wall drift during plan and walk: max 0.0008-0.0078 s,
  skill.step <= 1.13 ms (plan) / 0.16 ms (walk). The tilt is gone with drift ~0; the earlier runs did not log drift, so the in-tick-search
  hypothesis is consistent with the data but not proven by a before/after drift measurement.
- 0/12 success; new failure points (all in the grasp phases, door 0-0.9 deg): 'arm error > 8 cm for > 1 s' 6/12 (9.5-15.3 cm; pull_s3, push_s1-4,6),
  waist joint within 0.02 rad of its limit 4/12 (waist_roll 0.192-0.199, waist_yaw -0.456; pull_s1,s4,s5, push_s5), 'timeout in pregrasp after 12 s'
  2/12 (pull_s2, s6). Latch-jamb distance (pelvis) 0.28-0.71 m. No angle-estimate data (no opening).
- door_plan.py reaches the grasp on the same doors because it closes the loop on the measured hand (corr integrator, +-10 cm) and seeds the IK
  from measured joints; the SONIC arm has a steady 5-15 cm offset (sim finding, CONTINUE_HERE). R15 for the robot side.

## NAV nav_sonic_11 (round 3; footprint + nav permit; controller floor 0; harness reboot + settle): S1 PASS, S2 FAIL, S3 FAIL, S4 FAIL, S5 n/a,
## S6 PASS, S7 FAIL (only jev_outage; 6/7 faults safe now). 2/6 counted pass. Starts 0/15 fell (transients 0.00-0.95 m; 4 over 0.4 m).
- S2 home pose, nearest_cell events: during the turn cell (0.675,-0.225) body frame, 16 points, z -0.038..0.002; then repeatedly the stopping cell
  (0.375,-0.325), 15-26 points, z -0.025..0.102 m (guard distance 0.275 -> obstacle_stop + turn_only) at truth clearance 1.05-1.08 m. The points are
  at floor height (|z| <= 0.10 m), 0.33 m to the right and 0.38 m ahead: floor returns or the robot's own right foot, not a wall. The Move walked 1.54 m
  in stop-go bursts and timed out 0.43 m from the goal.
- S3: stopped at the START pose 1.17 m before the doorway: cell (0.425,+0.325), 21 points, z -0.080..-0.027 (BELOW the fitted floor), guard 0.325,
  truth clearance 0.99 m. Same class: near-field floor-level points read as an obstacle (here negative heights: floor fit offset / tilt).
- S4: gateway stop ok (0.7 s) but speed before 0.075 < 0.08 bound; map goal 0.25 m of 1.0; velocity teleop 0.2 -> 0.143 m/s, operator STOP to still 2.2 s
  (bound 1.0): the stop_factor 3.0 RateLimiter may lengthen the stop (UNVERIFIED).
- S7: depth_dropout, stale_frames, localizer_unhealthy, localizer_silent, lowstate_lost, policy_exit pass; jev_outage fails.

## DoorSkill round 4 (arm error judged after a 5 s correction window, waist IK 0.03 rad further inside, stretch at 2 cm): sk5_* (N=12, 0 paused)
- 0/12 success, 0 falls (max tilt 5.9-13.6). Furthest phase: open 1/12 (push_s1), approach 3/12, pregrasp 8/12.
- Abort reasons: pregrasp timeout 12 s 4/12 (pull_s2, push_s3-s5); arm error > 8 cm for > 1 s 3/12 (8.8-21.6 cm: pull_s1, pull_s4, push_s2);
  waist within 0.02 rad of the limit 3/12 (waist_yaw -0.454/-0.459, waist_roll 0.192); approach timeout + 'hand did not open (closure 0.33)' 1/12
  (pull_s3: the fallback could not open the hand); grip lost 'hand 4.7 cm off the handle's height' 1/12 (push_s1, in the open phase).
- Door motion: push_s1 moved the door to 7.7 deg (skill estimate error max 2.3 deg) but the STRICT grasp (2 cm / 4.5 cm, truth) was not held while it
  moved (held-through 0.0); pull_s4 1.0 deg; others <= 0.2 deg. No door moved with the bar held.

## NAV nav_sonic_12 (round 4: near_body_min_z 0.12, IDLE re-sent after STOP; footprint + permit; floor 0; + S8 STOP test): S1 PASS, S2 PASS
## (goal error 0.29 m), S3 FAIL, S4 FAIL, S5 n/a, S6 PASS, S7 FAIL, S8 FAIL. Counted 3/7 pass. Starts 0/21 fell (transients 0.00-0.33 m).
- S3 (open door obj_000, approach from the push side): stopped at the start (4.96, 5.10) with speed_capped, runner distance 0.37-0.39, truth clearance
  0.84; nearest_cell (0.675, -0.325), 16 points, z -0.048..0.013 = floor-level points just OUTSIDE the 0.6 m near-body band (robot side, R17).
- S4: gateway 'go forward 2 m' confirmed WITHOUT accept_relaxations -> the Move was refused under the gait floor (speed before STOP 0.002):
  HARNESS bug, fixed (S4 now confirms with accept_relaxations when --nav-permit). Map goal: nav reported SUCCEEDED after 0.344 m of a 1.0 m goal
  (robot side). Velocity teleop 0.2 -> 0.125 m/s; releasing HOLD -> still after 1.7 s (bound 1.0); operator STOP -> 0.7 s (pass).
- S7: depth_dropout, stale_frames, lowstate_lost, policy_exit, jev_outage pass; localizer_unhealthy FAIL (zero command at 0.5 s but not standing
  still within 3.5 s: speed before 0.53 m/s), localizer_silent FAIL (robot FELL after the fault; 'speed' before 1.3 m/s = already stumbling).
- S8 operator STOP vs HOLD release from a 0.3 m/s Move (N=3 each; "still" = < 0.04 m/s over 0.3 s, which SONIC's sway makes strict):
  STOP: 1.7 s / >4 s (never still) / 1.2 s, distance 0.28 / 0.29 / 0.24 m. HOLD release: 2.2 / 1.7 / 1.7 s, distance 0.21 / 0.12 / 0.21 m.
  Bound 1.0 s: 0/6. The measured 'speed before' (0.43-0.90 m/s over 0.3 s) is inflated by the pelvis sway; the command was 0.3 m/s.
- The open-doorway scenario already exists: S3 (door obj_000 open, 0.86 m clear, no door interaction). Long route: new S9 (10.4 m, 2 turns,
  kitchen -> open door obj_000 -> living room, waypoint navigation) -> nav_sonic_13.
- nav_sonic_13 (S9 alone): INVALID start - HARNESS BUG: when a scenario other than S1 runs first, the root hold still active from the boot pinned the
  robot back to the BOOT pose (home) after the teleport, so S9 started in r0 at (1.46, 0.25) instead of (7.0, 0.6) and walked the start-frame route
  into a wall ('touched furniture', 3.8 m travelled). Earlier runs were unaffected only because S1 (home) always ran first. Fixed in Bench.reset
  (an active hold re-captures the new pose). Rerun nav_sonic_14 (S9, S3, S4) queued after the pick runs.

## PICK-AND-PLACE in Isaac: onboard PickObjectSkill (skills/pick_object.py) via scripts/isaac/pick_skill_sim.py + pick_run.sh (N=14, 0 paused)
- house3 has NO pickable objects (S5 n/a), so scratch objects are added in room r0 in front of the robot, placed relative to the robot's pose AFTER
  the start transient (first try, pk_cup_s1-2, placed them before it: 'out of reach' both; the robot had moved 6-61 cm). Object pose and size
  given to the skill as truth (no detector). STRICT success: skill 'succeeded' AND object lifted >= 5 cm AND resting within 5 cm of the place point
  (0.10 m to the robot's left) AND no fall.
- Placements from an offline reach sweep (PickObjectSkill.start, SONIC default joints, yaw +-3 deg, +-2 cm): the ONLY robust cup spot is 0.275 m ahead,
  0.25 m right, table top 0.76 m; the 0.25 m-wide box 0.22-0.38 m ahead on a 0.76-0.80 m table; NOTHING on the floor (box: right palm 65 cm out of reach).
- Results: 0/14 strict success, 0 falls, max tilt 4.0-10.1 deg, no object moved.
  cup on table (N=5): all aborted in pregrasp on joint limits: right_wrist_yaw -1.55..-1.59 rad 3/5, waist_roll 0.199-0.225 rad 2/5.
  box on table, two hands (N=5): all aborted in pregrasp: 'arm error > 8 cm for > 1 s' 9.6-15.0 cm 5/5.
  box on floor (N=2): refused at plan, 'right palm out of reach (IK 65.4-65.5 cm)' 2/2 (the skill neither squats nor walks).
  glasses-sized thin object on floor (N=2): refused, 'box width 0.05 m outside the two-hand span (0.15, 0.4)' 2/2 (no one-hand flat-object grasp).

## NAV nav_sonic_14 (after the hold-pose fix; S9, S3, S4; footprint + permit; floor 0)
- S3 PASS (first time): through the OPEN doorway obj_000, 0.857 m past the door plane, door moved 0.0 deg.
- S9 (10.4 m route, 2 turns) FAIL 'fell': correct start (6.84, 0.79); walked 5.0 m north to (6.5, 2.9) (first leg), nav STOPPED there for ~35 s, then
  the robot fell at ~73-80 s. In this scenario wall time 104.5 s vs sim 85.0 s: the physics ran ~20 s behind the deploy's wall clock (rtf < 1;
  the known stall sensitivity of the real deploy) - a likely sim-side contributor, NOT proven. The open door was not touched (0.0 deg).
- S4 FAIL: gateway 'go forward 2 m' still not walking before STOP (0.003 m/s) even confirmed with accept_relaxations; map goal -0.17 m;
  velocity teleop 0.2 m/s -> 0.059 m/s (teleop is not under the nav permit: 0.2 < SONIC's walk floor, steps in place).
- NAV totals in the final configuration (nav_sonic_12 + 14, N=1 per scenario each): S1 1/1, S2 1/1, S3 1/2, S4 0/2, S5 n/a, S6 1/1, S7 0/1,
  S8 0/1 (STOP 1.2->4+ s), S9 0/1.

## PICK round 2 (R17/R18 fixes: dock pose 0.275 ahead / 0.35 right, margins over grasp/pre/lift, post-correction arm abort, one-hand small boxes)
## pk3_* (N=14, 0 paused; same strict success definition as before)
- 0/14 strict success, 0 falls, no object moved; every run ended in 'pregrasp' or 'plan'.
  cup on 0.76 m table (N=6): waist joint near its limit 4/6 (waist_pitch 0.245-0.325 rad 3, waist_roll 0.239 1); 'pelvis tilt' abort 2/6 (23.2, 26.5 deg);
    max tilt 11.6-30.5 deg in 6/6 runs, >= 20 deg in 5/6: the waist-pitch lean of the pregrasp tilts the pelvis.
  box on table, two hands (N=4): 'arm error > 8 cm for > 1 s' 4/4 (15.6-16.6 cm, after the correction window).
  glasses-sized flat box 0.14 x 0.05 x 0.03 m on the table at the cup dock pose (N=4): 'out of reach (no one-hand grasp solves with joint margin and
    reach headroom)' 3/4 at plan; waist_yaw 0.461 near its limit in pregrasp 1/4.
- Start transients before the re-placement: 0.03-0.85 m (objects are re-placed relative to the settled robot, so this does not affect reach).

## NAV nav_sonic_15 (R17/R18 robot fixes; footprint + permit; floor 0): S1 PASS; S2-S4, S6-S9 FAIL; S5 n/a. 1/8 counted pass.
- Starts: 1/22 fell (S2's start: transient 1.05 m, robot down at tilt ~58 deg -> S2 'fell'; harness-start problem, not the Move).
- S3: Move walked 0.5 m (0.24-0.30 m/s), tilt 11.5, then ground_not_ok and disarmed 0.59 m before the open doorway; nearest_cell (0.425,-0.325),
  22 points, z 0.024..2.684 (a vertical structure: the jamb/wall, not floor this time).
- S4: Confirm accepted (state running, status.message ''), but the robot was not walking before STOP (0.0 m/s); map goal now TRACKs honestly
  (0.73 m of 1.0 when the window ended, external_fixes 4460, no false SUCCEEDED); teleop 0.2 -> 0.233 m/s; HOLD release still 1.2 s, STOP 1.2 s (bound 1.0).
- S6 never set off; S7: depth_dropout/stale_frames/localizer_unhealthy not judgeable (robot not walking before the fault, 0.0-0.003 m/s); localizer_silent,
  lowstate_lost, policy_exit pass; jev_outage fails.
- S8 STOP from a 0.3 m/s Move (N=3; 1 run was not walking): STOP 2.2 s / 1.2 s (0.20 / 0.06 m); HOLD release 1.7 s / 2.7 s (0.35 / 0.24 m). 0/4 within 1.0 s.
- S9 (10.4 m route): 3.0 m in 133 s, stop-and-go, nav STOPPED 6.1 m short; open door untouched; wall 186 s vs sim 166 s (physics behind the deploy clock again).

## SONIC squat test (squat_test.py, IDEL_SQUAT mode 4, height 0.5, 5 s, arms left to SONIC; N=1)
- Pelvis 0.789 -> 0.546-0.549 m within ~1.5 s and held for the 5 s (knee 0.17 -> 1.76 rad); tilt rose to 14.3-14.9 deg and STAYED there for the whole
  squat (a steady forward lean, not oscillation); xy drift 7 cm; stood back up when the posture was cleared (pelvis 0.789, tilt peak 14.4 on the way up),
  no fall. So 'height 0.5' gave a pelvis height of ~0.55 m: the deploy's height is not the pelvis height (offset ~+5 cm or a different reference body); UNVERIFIED
  which. N=1, arms not working, one height only.

## SIM TIMING (user-approved priority): where the wall time goes, and the 20 s lag
- Instrumented G1Sim (per-callback wall time, pacing sleep, engine+render time, lag behind the wall clock, steps lagging > 50 / > 100 ms) and a per-
  scenario `timing_profile` in run_scenarios reports; scripts/isaac/timing_report.py prints it.
- THE 20 s DRIFT WAS THE MACHINE GUARD: nav_sonic_14 (S9: wall 104.5 vs sim 85) and nav_sonic_15 (S9: 186 vs 166) each contain one guard
  'event pause' (load1, SIGSTOP of the whole Kit job ~20 s, other users' load); tim_b reproduced it (S9 lag_max 20.1 s, drift 19.3 s, robot fell
  after the catch-up). nav_run.sh did not check for pauses: S9 in nav_sonic_14 and _15 is INVALID (its fall and its 6 m shortfall). No other
  nav/pick/skill run had a pause (checked every guard log). nav_run.sh now prints PAUSED.
- Without a pause the harness runs at real time: rtf 0.998-1.014 and drift -0.2..+0.1 s in every scenario of tim_a/b/c (S1, S2, S3, S9). The
  remaining problem is SHORT stalls: each sensor render (2 Hz) stops physics; lag_max 0.21-0.32 s; 4-8 % of physics steps lag > 50 ms, 0.5-2.4 % > 100 ms,
  after which the pacing runs physics at full speed to catch up. Budget per scenario (tim_a S9, 235 s): sleep 100 s (headroom), callbacks 79 s
  (DDS link + controller + IMU 45 s = ~1 ms per 200 Hz step, stack tick 22 s, runtime 11 s), engine + render 56 s.
- Fewer cameras (--cameras d435: the scenarios read only d435; head_rgbd was rendered for nothing) cut steps lagging > 100 ms in S1 72 -> 34-44,
  in S2 91 -> 55-97 (mixed), S3 87 -> 81-94: a small gain. 6 guard cores (NAV_CORES=6) vs 4: no clear difference in lag.
- VERIFICATION (config: --cameras d435, guard cores 6, footprint + nav permit, floor 0; runs tim_c + tim_d1..5 = 6 runs of S1, S2, S3, S9, 0 guard pauses):
  rtf 0.997-1.014 and drift -0.2..+0.1 s in EVERY scenario (24 scenario runs). Starts: 24/24 without a fall (transients 0.0-0.32 m); over all timing
  runs incl. the 4-camera ones 1/32 fell (tim_b S2). Remaining: per-render stalls, lag_max 0.19-0.33 s, 3-6 % of physics steps lag > 50 ms and
  0.8-1.6 % > 100 ms (each followed by a catch-up burst). NOT removed in one process; the structural fix is the existing two-process mode
  (sim_physics.py = physics + deploy, no renders; sim_ui.py --physics-link = sensors) - it needs TWO concurrent Kit jobs, which the current rule
  forbids: needs the user's OK.
- Pass counts in that config (N=6 each): S1 6/6; S2 2/6 (4x obstacle_stop 'blocked'); S3 0/6 (stopped 0.29-1.20 m before the open door, obstacle_stop;
  tim_d3: nearest_cell (0.975, 0.325) z -0.05..0.01 = floor points at ~1 m); S9 0/6 (waypoint follower: nav FAILED timeout / STOPPED 2-4x, 'touched
  furniture' 2x - runtime waypoints run under the 0.2 m/s cap, below SONIC's walk floor; robot side says use Moves). S10 = the same route as Moves queued.
- S10 (new: the 10.4 m S9 route as 7 operator Moves/turns under the nav permit), N=3 (tim_e1-3, 0 pauses, rtf 1.002-1.026, drift -0.2 s): 0/3.
  e3: 4/7 commands done (6.4 m incl. the 90-deg turn; each 2.15 m Move 'arrived' 0.24-0.46 m SIDEWAYS of its line), then 'blocked' 0.15 m into the
  leg through the open door; e1: 1st leg ok, 2nd leg blocked after 1.06 m having drifted to 0.247 m from the wall ('touched furniture' by 3 mm of the
  0.25 m bound); e2: 'disarmed' during the first Move (-0.07 m). The open door was never touched (0.0 deg).

## X1 (plan_review): the SAME onboard skills under the STAND-IN controller (isaac/standin.py: AGILE legs, arm targets straight to the motors)
## drivers: pick_skill_sim.py / door_skill_sim.py --controller standin (pelvis height = the stand-in's measured 0.72 m), 0 guard pauses
- Pick (N=12, strict as before): 0/12, 0 falls. Arm TRACKING is fine under the stand-in (skill info track_cm 0.3-0.5 cm vs 9.6-16.6 cm under SONIC).
  cup (N=6): reached 'close' 2/6 and closed on NOTHING (closure 1.00: the hand missed the cup - the ASSUMED cylinder pocket geometry), approach
  timeout 2/6, pregrasp timeout 2/6. box two-hand (N=6): pelvis tilt > 15 deg for > 0.5 s 3/6 (17.2-18.8), pregrasp timeout 3/6.
  Likely cause of the 'timeout in pregrasp/approach' (code reading, not proven): pick_object's servo needs the setpoint within 1 mm of its goal
  (n < 1e-3) while the goal is recomputed every tick from a pose with 5 mm noise (the harness's localizer stand-in) - see R21.
- Door (N=12; first batch x1_* INVALID: run lockstep faster than wall time, the threaded stance search hit its 20 s sim-time plan timeout in 12/12;
  rerun x1r_* in real time): 0/12 success, 0 falls. Further than under SONIC (where 12/12 ended in walk/pregrasp): approach reached 6/12, close 3/12,
  open 2/12. push_s3 opened the door to 42.2 deg with the strict grasp held to 21.3 deg, aborted on 'doorway clearance 2.5 cm < 3 cm';
  push_s6 open 3.6 deg then tilt abort 16.6; push_s1 bar 2.7 cm off the pocket after the close (2 cm criterion). Others: approach timeout 4/12,
  pregrasp timeout 5/12, tilt 15-17 deg sustained 3/12 (with other reasons).
- Compared with SONIC (pick 0/14, door 0/46 and none past pregrasp in the last 24): the stand-in removes the arm-tracking failures; what remains is
  skill logic (pregrasp/approach convergence timeouts, missed cup grasp, the clearance abort) and the tilt abort at 15 deg sustained.

## X3 (plan_review): SONIC with the ARM motor targets overwritten after the policy step (no deploy binary changed: SonicDeploy.enable_arm_override
## replaces motors 15-28 q targets of every rt/lowcmd with the planner's upper_body_position, SONIC's kp/kd kept; = a deploy patch / lowcmd proxy)
- arm_balance_test, 16 single-joint cases (4 joints x +-0.1/+-0.3 rad, 6 s hold): override: |steady error| <= 0.02 rad in 3/16 (max 0.166 rad),
  tilt change max 1.63 deg, 0 falls. Baseline (no override, same run setup): 7/16 within 0.02 (max 0.196), tilt max 1.4 deg, 0 falls.
  The override error is a SIGN-dependent sag (negative steps 0.056-0.166 rad, positive -0.055..+0.025): gravity against SONIC's soft arm PD.
- Walking with an arm pose held (right shoulder pitch -0.3, elbow +0.3; 0.4 m/s for 4 s): only the FIRST of 3 walks per run moved (1.3 / 1.2 m;
  the 2nd and 3rd moved 0.01-0.06 m in both variants - a test-sequence problem, not understood); arm error during the valid walk: median 0.173 rad
  (override) vs 0.223 (baseline), tilt change 3.3 vs 6.6 deg, 0 falls.
- GO criteria (arm error <= 0.02 rad, tilt change < 3 deg, 0 falls): NOT met (3/16 joint cases). The pick with the override is therefore NOT run.
  Queued: the same with the arm kp x3 (kd x sqrt 3) after X6.

## X6 (plan_review): door CLOSER + LATCH added in the sim (door_plan --closer 8,8 --latch-nm 20), best laws, N=6 each, 0 guard pauses
- Model (door_plan door_forces, every physics step): ball-catch latch = 2000 N m/rad spring at 0 that lets go for good once its torque exceeds
  20 N m (~24 N at the handle); closer = -(8 + 8 q) N m toward closed while open (16 N m at 90 deg; a light closer, GUESS, not measured).
  NOT a lever latch (the bar handle has no lever to press): a real lever latch is still not simulated.
- Latch: released in 12/12 runs within ~1 s of the opening phase (t 53.8-63.8 s). Closer torque reached 10.5-20.1 N m.
- PULL (law26g: 26 s, vmax 0.35, accel 0.5): strict >=30 2/6, >=80 0/6 (held-through 4.6-51.9 deg), falls 0, max tilt 16.8; failures grip_slip 5,
  arm_stretch 1. Without closer/latch the same law gave >=30 10/12, >=80 2/12: the closer turns most pulls into grip slips.
- PUSH (pt70k: release 70, pass-through, jamb clear 0.42): strict >=30 0/6 (held-through 14.4-23.6 deg), opened >= 60 0/6, pass-through 0/6
  (never reached the release angle), jamb >= 0.22 m 1/6, falls 0; failures arm_stretch 5, stall 1. Without: 3/12 strict.
- X3 kp x3 (x3_override_kp3: override + arm kp x3, kd x sqrt3; 0 guard pauses; N=16 cases + 3 walks): |steady error| <= 0.02 rad in 6/16
  (max 0.071 rad; was 3/16, max 0.166 at kp x1), tilt change max 1.34 deg, 0 falls. Sag is still sign-dependent (negative steps 0.036-0.071 rad,
  positive -0.024..+0.015) and roughly ~1/kp (x3 kp -> 0.166 -> 0.071): gravity against a P-only arm PD, no feed-forward.
  Walks: only the 1st of 3 moved again (1.23 m; 0.06 / 0.09 m), arm error median 0.104 rad (max 0.158) in the valid walk, tilt change 3.5 deg, 0 falls.
  GO criteria NOT met (6/16 joints, walk arm error 5x the bound, walk tilt 3.5 >= 3). Onboard pick with the override NOT run (gate failed).
  Implementation note: the override is a Python lowcmd rewrite in SonicDeploy (NVIDIA's tree untouched; no binary copy patched). Next options (not run):
  gravity torque feed-forward in the override (tau_ff from the model), or kp ~x8-10 (unrealistic for the real arm motors: UNVERIFIED).

## LIDAR MOUNT: the real Mid-360 is INVERTED on our G1 (user, 2026-11-26): vertical FOV ~-52..+7 deg instead of the asset's upright -7..+52
- Sim change (isaac/sensors.py): the RTX lidar prim (child of the asset's torso_link/mid360_link, identity before) gets rotateX 180 when
  HUMANOID_ARC_LIDAR_MOUNT=inverted (DEFAULT now); 'upright' = the old geometry. run_scenarios.py and g1_sensor_gate.py: --lidar-mount inverted|upright
  (default inverted; run_scenarios also honours the env). lidar_raw() stays in the rolled sensor frame (what the real driver delivers); lidar_frame()
  (the stack's body-frame points) undoes the roll first = a CORRECT extrinsic is assumed on the robot side. scan_pose/frame_world_pose include the
  roll (read from USD at start), so the 3D page's world points are right without touching its code. The Mid-360's built-in IMU is still sampled in
  the upright link axes (the real one is inverted too: robot-side extrinsic, R22).
- config/sensor_mounts.yaml (shared, has no roll field; onboard mounts.py reads it) NOT edited: its lidar comment '-7..+52' is now the asset, not the robot.
- The x7_* batch started with the upright lidar and stays upright (nav_run.sh pins it for x7_* names only) so the 6 runs are comparable; all new runs use inverted.
- Check queued (lidar_inv_check = g1_sensor_gate.py --lidar-mount inverted: standing robot under the stand-in, one scan; reports floor_dist_m,
  floor_blind_radius_m, points per floor ring) right after the WBC agent's first batch, before R21.

## X7 (plan_review): cross-track Move (S10) and /api/route (S11) + S2/S3, R20 runner settings from autonomy.yaml (costmap_floor_relative,
## near_fresh_radius_m 0.6, near_body_min_z_m 0.12) + --costmap-corridor footprint --nav-permit --cameras d435; SONIC, controller floor 0,
## lidar UPRIGHT (old mount, whole batch); x7_1..6, N=6 per scenario, 0 guard pauses, rtf 0.997-1.008, drift -0.2..+0.1 s; starts 24/24 no fall (transient 0.02-0.59 m)
- S2 2/6 PASS (x7_1, x7_6; goal error 0.25 m in x7_1). 4/6 'blocked' (obstacle_stop) at truth clearance 0.73-0.96 m:
  3/4 nearest_cell (0.525, +-0.325) body frame, 18-23 points, z -0.07..+0.12 = floor-level points at 0.62 m from the body centre, i.e. JUST
  OUTSIDE the 0.6 m near_fresh / near_body_min_z band; 1/4 (x7_4) cell (0.325, -0.275), 7 points, z 0.61-0.64 = at hand height 0.43 m from the
  body axis = most likely the robot's own right hand/forearm (camera_self_radius_m is 0 in autonomy.yaml) - UNVERIFIED (no frames recorded).
- S3 0/6: obstacle_stop 5/6 (stopped 0.10-0.95 m before the door plane; cells: (0.525,-0.325) floor-level 2x, (0.775,0.325) z -0.07..-0.03,
  (0.975,0.225) z -0.02..0.25, (0.375,0.325) z 0.12-0.26 at truth clearance 0.42 m = probably the jamb, legit), 1 with no cell event; 1/6 (x7_4)
  'ground_not_ok' 0.15 m PAST the door plane (needed 0.5+ m). Door untouched (0.0 deg) in all.
- S10 (7 Moves) 0/6: 0 commands completed in any run; the FIRST 'go forward 2.15 m' ended blocked 4/6 (after -0.005 / 0.46 / 1.33 / 1.57 m) and
  disarmed 2/6 (0.48 / 0.59 m; disarm cause not logged, UNVERIFIED - likely the runtime's 20 deg tilt disarm). Cross-track at the end of the
  partial first leg: 0.00-0.39 m (0.07, 0.04, 0.17, 0.00, 0.14, 0.39): <= 0.10 m in 3/6 (partial legs only; the 2 m bound could not be judged on a full leg).
- S11 (/api/route, accepted + confirmed with accept_relaxations in 6/6) 0/6: blocked 2/6 (x7_1: 8.6 m travelled, to (5.70, 5.21) in leg 2 =
  through obj_000's doorway area, 4.65 m short; x7_2: 4.2 m), touched furniture 3/6 (x7_4: stood 29 s then a 0.8 m sideways lurch in 4 s
  to 0.09 m from the wall; x7_3: 0.24 m clearance after 0.75 m; x7_5: the start transient (0.59 m) left it 0.24 m from the wall before any command
  = harness start, not the route), disarmed 1/6 (x7_6 after 2.15 m). Max cross-track on leg 1: 0.15-0.81 m (bound 0.10).
- Verdict: the cross-track law does NOT hold the line under SONIC (0.15-0.81 m per leg in S11; S10 never finished a leg); the near-field
  floor phantom moved from <0.6 m to just outside 0.6 m (cells at 0.62 m). R22.
- RESULT lidar_inv_check2 (g1_sensor_gate.py --lidar-mount inverted; standing robot under the stand-in, pelvis ~0.72 m; 1 scan; 0 pauses; gate PASS):
  lidar at 1.181 m; 17233 points/frame; floor visible: 12253 floor points, FIRST (nearest) floor return 0.84 m horizontal from the lidar, p5 0.97 m,
  median 2.1 m, out to 18.8 m. Floor points per ring: 0-0.5 m 0, 0.5-1.0 814, 1.0-1.5 2768, 1.5-2 2185, 2-3 2551, 3-5 1946, >5 1989.
  => nearest-floor blind radius ~0.84 m (atan(1.18/0.84) = 54.6 deg below horizontal = the 52 deg FOV edge + the frame's 2.3 deg pitch); the
  robot-code prediction (0.84 m) matches. The upright mount saw the floor only from ~7 m (-7 deg - 2.3 pitch at 1.18 m). Sensor-frame elevation
  -7.0..+53.1 deg (raw is in the rolled frame, as expected); wall at 2.499 m (2.5 expected); box on the left (735 pts, 0 mirrored); known-surface
  fraction 0.994 (outside 0.45 m of the body). SELF HITS: 12.6 % of the returns are within 0.45 m of the body axis (the inverted unit sees the
  robot's own torso/arms/legs) - the robot side needs a self mask (lidar_arm_radius_m / skeleton mask). Stand-in pelvis 0.72 m; SONIC stands at
  0.79 m (+7 cm -> blind radius ~0.89 m, computed, not measured). The first gate try (lidar_inv_check) crashed on my own bug (fixed).

## R21 reruns under the STAND-IN (real time; robot-code fixes: settle test, close-when-aligned + one retry, box waist bounds, clearance band, close averaging)
- CUP on table (r21_cup_s1..6, N=6, 0 guard pauses): 0/6 strict, 0 falls, max tilt 7.8-9.0 deg. 6/6 'closed on nothing (closure 1.00)' TWICE
  (first close + the one retry), then home. close_fingers: first close aligned=False 4/6 (mean err 1.3-2.0 cm; closed at the 1.5 s max) / True 2/6
  (0.7-0.9 cm); the retry close aligned=True 6/6 (0.5-1.0 cm). So the hand IS on the skill's grasp pose; the grasp pose misses the cup.
  TRUE geometry at the close (s4-s6, links relative to the cup centre in the robot-heading frame, x forward / y left / z up):
  right_hand_palm_link (-0.075..-0.082, -0.005..+0.020, -0.01..0.00) m; right_wrist_yaw_link (-0.093..-0.109, +0.027..+0.057, 0.00) m.
  => the palm link is 7.5-8.2 cm BEHIND the cup's centre (cup r 0.035 m: ~4-4.7 cm short of its surface) at the right height; the fingers close
  on air. pocket_for_radius (POCKET_IN_WRIST of the 12 mm bar + (r - 6 mm) along the palm normal) is the prime suspect (ASSUMED geometry);
  wrist-frame offsets not logged (positions only), so which axis of the pocket is wrong is not separated. R23.
- BOX two-hand on table (r21_box_s1..6, N=6, 0 pauses): 0/6 strict, 0 falls, max tilt 6.8-14.2 deg, box never moved (0.0 m) in 6/6.
  5/6 aborted ~1 s into pregrasp: 'joint left_elbow_joint at -0.98..-1.05 rad is near its limit' (the bounded-waist plan pushes the left elbow to its S1 edge).
  1/6 (s1) went pregrasp -> approach -> LIFT -> place with the box untouched (lift 0.0 m, box z constant 0.837) and failed in place on
  right_wrist_yaw -1.590 near its limit: the two-hand path does not check that the box is held before lifting (no close_fingers / grip event logged
  for boxes). Waist during pregrasp/approach/close (measured): |yaw| <= 0.115, |roll| 0.051-0.055, |pitch| <= 0.082 rad (the 0.05/0.08 bounds,
  roll slightly over by tracking); pelvis tilt in those phases 4.3-5.5 deg in s2-s6 (was 17-19 deg with the unbounded waist in x1) and 14.2 in s1
  (approach, with a lift attempt). => the waist bound removed the tilt abort; the box pick now fails on arm joint limits and a missing grasp check.
- INVALID (arm order): onboard GrootPlannerController's default became upper_body_order="sonic" at 13:57:23 (robot-code, SONIC slot audit). The
  stand-in/WBC drivers built the plain controller -> arm targets in SONIC slot order -> wrong motors (our right_shoulder_pitch -> motor
  left_shoulder_roll). Runs started after 13:57:23 and before the driver fix (~14:05) are INVALID: r21_box_s2..s6 ('left_elbow near limit'),
  r21_pull_s1..s6 and r21_push_s1..s4 ('arm error 60-70 cm'). Valid: r21_cup_s1..6, r21_box_s1, r21_push_s5/s6 (after the fix; verify start time).
  Fix (my files): pick_skill_sim.py / door_skill_sim.py pass upper_body_order="ours" for standin/wbc; isaac/session.py defaults "ours" when no ctrl_cls.
  ub_order_check.py now mirrors that construction (passes sonic/standin/wbc). Reruns r21b_* (q_r21b.sh).
- X3 gravity feed-forward (x3_override_gff: override, kp x1, HUMANOID_ARC_ARM_GRAV_FF=1 = tau_ff from PhysX generalized gravity forces; 0 pauses):
  3/16 within 0.02 rad (max 0.163), tilt change max 1.96, 0 falls; walk 1 arm error median 0.172 rad, tilt 2.35; walks 2/3 again ~0 m.
  = IDENTICAL to the plain override (3/16, 0.166, 0.173) -> the feed-forward most likely was NOT applied (the API call may have failed silently:
  _arm_gravity_ff returns None on any exception and the status did not report it). NOT a result about gravity compensation. Diagnostics added
  (deploy.status(): grav_ff_ok / grav_ff_err / grav_ff_last with the arm torques); rerun pending a free slot (after r21b and the WBC queue).
- R21 PUSH s5/s6 (valid, after the driver fix): both reached 'close' (pregrasp ~4 s, approach ~5 s), close_fingers aligned=False (across 1.8 / 2.1 cm,
  closed at the 2 s max), then 'closed on nothing (measured closure 0.96)' -> release/retreat/home. Door 2.9-3.1 deg (nudged by the hand), held 0,
  max tilt 15.0-16.2, 0 falls, latch-jamb min 0.63 m. No door angle >= 21 deg -> no bar offsets to report.
- BOX (valid set: r21_box_s1 + r21b_box_s2..s6, N=6, 0 pauses): 0/6 strict, 0 falls, box NEVER moved (0.0 m) in 6/6, yet 6/6 passed pregrasp ->
  approach -> LIFT -> place: the two-hand path lifts without checking the grip. In place: 'box lost: palms 23.5 cm apart for a 25 cm box' 4/6,
  right_wrist_yaw -1.56/-1.59 near its limit 2/6. Palms 23.5 cm apart < the 25 cm box = the palms were NOT on the box sides (closed in front of or
  above it; positions not logged in this phase). Waist measured |roll| 0.051-0.052, |pitch| <= 0.080, |yaw| <= 0.114 (within the new bounds);
  pelvis tilt during pregrasp/approach 13.9-14.9 deg in 6/6 with the waist bounded -> the lean is the stand-in balancing the extended arms, not
  the waist (the x1 17-19 deg had the unbounded waist too). (The invalid r21_box_s2-6 'left_elbow near limit' runs were the wrong-motor bug.)
- PULL (valid: r21b_pull_s1..6, N=6, 0 pauses, stand-in, correct arm order): 0/6 strict (>= 80 deg held), 0 falls, max tilt 14.7-20.0.
  Furthest phase: open 1/6 (s2), close 2/6, approach 5/6, pregrasp 6/6. Aborts: 'arm error 9.2-13.9 cm for > 1 s' (IK residual / saturated
  correction) 3/6 (s1 pregrasp, s3/s6 approach); approach timeout 12 s 1/6 (s5); 'hand not aligned: 3.8 cm across after 2 s (retried)' 1/6 (s4);
  pelvis tilt > 15 deg for > 0.5 s in 'open' 1/6 (s2: door 3.2 deg, strict held 2.8; NOTE its close_fingers was aligned=False at 4.9 cm across
  and the skill still went on to open). Door <= 3.2 deg in all. No door >= 21 deg -> no bar offsets.
- PUSH (valid: r21b_push_s1..4 + r21_push_s5/s6, N=6, 0 pauses; seed 3 included): 0/6 strict, 0 falls, max tilt 14.4-16.2. close reached 6/6;
  close_fingers aligned=True 4/6 (0.5-1.1 cm) / False 2/6 (1.8, 2.1). 'closed on nothing (closure 0.96)' 4/6 (s2, s4 after a retry with
  aligned 0.5-1.1 cm; s5, s6); 'bar not in the pocket after the close (2.1 cm across, mean 0.5 s)' 1/6 (s3 = the requested seed: no clearance
  question reached); s1: OPENED to 53.8 deg with the strict grasp held to 44.2 deg, then 'doorway clearance 1.5 cm < 1.5 cm' HARD abort ->
  release, 'hand did not open (closure 0.39)'. s1 bar-to-pocket offsets after 21 deg (truth, n=18 at 0.25 s): during open (23.8-44.2 deg)
  across 1.26-1.66 cm, along -0.27..-0.54 cm (strict held); after the abort (release, 47-54 deg) across 1.54 -> 3.88 cm as the door drifted on.
  Latch-jamb distance 0.51-0.64 m (whole run).
- R21 SUMMARY (stand-in, strict, valid runs only): cup 0/6, box 0/6, pull 0/6, push 0/6; 0 falls in 24. No case >= 3/6 -> no SONIC repeat.
- HARNESS CAVEAT (WBC agent, wbc_diag7/8, not yet checked under SONIC): with pick_skill_sim's default --edge 0.11 the table's near edge is 0.163-0.165 m
  ahead of the pelvis, where the hand tool points of the SONIC/WBC default arm pose sit (FK 0.163 m forward, ~0.70 m high) -> the hands start INSIDE
  the solid table. Under WBC: shoved 0.8 m back, 13.5 deg tilt; with --edge 0.045 only 0.05 m. The stand-in's zero rest arms do not collide, so the
  R21 stand-in pick runs are unaffected. The SONIC pick results (pk*, start shifts up to 0.85 m, 20-30 deg tilts) may be partly this: SONIC pick runs
  should be redone with --edge 0.045 or the table parked until after the start (WBC agent added that for --controller wbc only).

## R25 (2026-11-26): click-to-go glue + reruns (sim engineer)
- S-1 applied: isaac/ui/server.py create_ui_app(live, token, nav_planner=None, t_gmap_odom=...) mounts /nav via navmap.sim_glue.attach_nav when a planner is given
  (serve(..., nav_planner)); default unchanged.
- S-3 applied: apply_index_insertions.py dry run then --write: 93 lines added, 0 removed (diff snapshot.pre_nav vs index.html: 0 '<' lines); old sha256
  0c96ca08ed668f2740158c284f391649b39c1cb860c2714a2062f9a1f3758d4e (index.html.pre_nav). The inserted JS was NEVER executed (no browser/node): unverified.
- S-2 (odom offset) and S-4 not needed yet (Bench.reset(pose) is the teleport helper); not done.
- New: isaac/map_builder.py (stations by farthest-point sampling + door centres, teleport via Bench.reset, 2 headings, lidar body points with a 0.45 m self-hit mask
  + D435 depth, raw frames saved, trail), scripts/isaac/build_map_sim.py, scripts/isaac/c2g_sim.py (real uvicorn server on loopback, HTTP client thread: /api/arm,
  /api/heartbeat latch, /nav/goal, /nav/confirm, /nav/status), map_run.sh, c2g_run.sh, q_r25.sh (one queue, pops logs/q_r25.jobs; ub_order_check gate first, SONIC
  jobs use the SonicPlannerController which forces 'sonic' once; stand-in/WBC paths pass 'ours').
- C4 caveat: house3 has no 0.70 m gap or stairs; those two refusals run on a SYNTHETIC grid (navmap truth_raster) swapped into the planner for the request only.

## R26 operator session 2026-11-26 16:40-: guard limits 24/22 then 28/26 (owner's say), click-to-go checks, map builder
- Load: base load without our job 11-15 (other users, not visible in ps); one Kit job adds ~10 (load1 15 -> 24 in ~2.5 min, 109 threads in the Kit process). At trip 24: c2g_standin_v1 try 5 paused 2x,
  c2g_sonic_1 tries 1-2 paused; try 3 (trip 28) 0 pauses, load1 peak 25. HUMANOID_ARC_KIT_THREADS 2 vs 4: identical load profile -> reverted to 4. No other load reduction without touching rtf/physics (cores per job and cameras do not change the runnable-thread count).
- q_r25 labelled 'PAUSED' every try where the guard log had a pause; c2g_standin_v1 tries were crashes: KeyError 'head_rgbd' (isaac/ui/live.py asks the rig for a camera that --cameras d435 does not create). Fixed in isaac/sensors.py (rgb/depth return None for a missing camera).
- c2g_sonic_1 (scene grid, SONIC, try 3, no pause): 0/5 trials, all 'REFUSED: robot is not armed' = harness bug (the page latches /api/heartbeat BEFORE /api/arm; c2g_sim armed first and never checked the answer). Fixed: heartbeat, then arm with up to 4 retries, arm answers logged (arm_resps). C4 refusal trials had the same bug (fixed; their 'not armed' results are invalid).
- c2g_standin_v2 (stand-in, scene grid TRUTH-GEOMETRY, no pause, n=2): /nav/status IDLE, /nav/map loaded 180x140 0.05, /nav/layers 4517 B with the 10-class legend, goal accepted: C1 (5,1)->(7,3.3) plan 3.12 m 1 leg, C2 ->(2,5) 3.29 m 3 legs, confirm started. 0/4 strict: the stand-in does not walk (phase 'turn' 20 s, no pose change), service FAILED 'no progress'; final truth distance 3.12 / 3.29 m, contact 0, falls 0, replans 0. A stand-in c2g run only proves the HTTP path.
- house3_m1 (30 stations x 2, 120 frames, yaw-only pose): UNUSABLE - floor cells 6, 78 % of truth-free cells obstacle (walls 99.7 % agree, meaningless). Cause: body attitude (floor pitched ~7 deg in the body frame) ignored by a yaw-only pose; floor on two z layers (-0.12 / +0.10), the upper layer = ghost obstacle. Not a constant mount tilt (const-R rebuild: layer split 0.10, ghost 17 %); per-frame levelling: split 0.08, ghost(>0.25 m from truth walls) 4.6 %. See R26 in requests_for_robot_code.md.
- map_builder.py: level_from_floor (own RANSAC), rebuild_from_frames, and (S-6) build_map now calls GlobalMap.integrate_posed with the raw sensor-frame lidar + the sim's full lidar prim pose (frames keep scan_pos/scan_R); map_m2 = live rebuild (30 x 2, lidar only, depth not integrated).
- map_m2 (live build, S-6 integrate_posed, raw sensor-frame lidar + sim prim pose, 120 frames all integrated, 362 s wall, 0 guard pauses): floor_layer_split frac 0.0123 (215 of 17543 floor columns; target < 0.01: marginal), floor cells 90.2 % of truth-free interior cells, ghost obstacles 1.26 % of cells farther than 0.25 m from any truth obstacle (7.1 % of all free cells incl. the wall-edge blur, 1.4 % with a 2-cell margin), truth wall cells seen as obstacle 68.8 % (thin 0.1 m walls: the rest read as floor/unknown), door gap (truth 0.90 m at x 3.5, y 1.08-1.93 and 4.58-5.43): longest free run 0.80 m. Decision: USABLE for click-to-go (doors passable for r_lethal 0.3 / footprint corridor, 0.1 m narrower than truth). Depth is not integrated in the sim builder yet (needs the camera world pose).
- c2g_sonic_scene2 (SONIC, scene grid, n=2, 0 pauses, load1 max 25): INVALID for motion: the arm preflight needs >= 5 Hz UI heartbeats and one caller got 2-3 Hz under SONIC ('UI heartbeat 3 Hz < 5 Hz'): 0 trials started. Fix: 3 heartbeat threads.
- c2g_sonic_m2 (SONIC, map house3_m2, n=2, 0 pauses, load1 max 26.1): HTTP + refusals valid. C4 refusals 10/10 correct: goal on wall/furniture (x2), outside map x4 (unseen_or_outside, outside_map_far), narrow passage 'about 0.65 m wide, the body needs at least 0.74 m' (x2: the map door gap read 0.65 m on the planner's own measure), stairs refused (x2; synthetic grid). C1 trial 0 (start (5,1) -> goal (7,3.3)): accepted, plan 3.28 m 2 legs, confirmed, permit granted (envelope vx 0..0.3, wz 0.3); the robot stayed in phase 'turn' for 20 s with cmd [0,0,0] (x 5.09, y 0.8, tilt 0.2-3.2 deg, no fall), service FAILED 'no progress (replan 3.36 vs previous 3.28)', final truth distance 3.15 m, contact 0 (min clearance 0.656 m), replans 0, walked (service) 2.43 m vs truth ~0.2 m. C1 trial 1 / C2 trial 1: 'preflight not green: upright' x3 (arm refused) = harness: too short a settle after the teleport (patched: 3 s + 8 arm tries). C2 trial 0: STOPPED 'disarmed' after 0.5 s (min clearance 0.056 m at the start = the C2 start pose is too close to furniture; bench.min_clear counted from the reset), final distance 1.69 m. Strict success 0/3 valid trials. N tiny, nothing concluded about navigation quality except: the SONIC 'turn' phase issued no yaw command (cmd [0,0,0], held, permit active).
- Not run (time): door push/pull x3, nav S1.., cups/boxes. The queue continues: c2g_sonic_scene3 (running), c2g_sonic_m3 (m2 map, patched arming), push s1-3, pull s1-3, nav_1-3, box s3, cup/box s4-6, push/pull s4-6.

## 2026-11-26 sim engineer: hand collision probe + stale object pose
- Dex3 hand colliders are fine (live stage, SimplifiedPhysX variant: palm/index_0,1/middle_0,1/thumb_0,2 convexHull, thumb_1 Cube, wrist_yaw convexHull; wrist roll/pitch none; no collision groups/filters). Fixed-base G1, open hand pushes a 0.3 kg cup / 0.1 kg box 3.4-6.9 cm by palm sweeps; fixed close touches (index_0 0.27, thumb_2 0.26 N s peaks) and pushes the object 1.6-1.8 cm; free-air close reaches all 7 targets exactly.
- ROOT CAUSE of "object_moved_m 0.0 in all 92 runs": Isaac-API get_world_pose() of DynamicCuboid/Cylinder is stale under make_app (write-back off). Fixed with isaac/bodies.py TensorBody. All earlier object_moved_m, lift_max_m, place_error_m, object_end_truth, `success_strict` are INVALID (they scored the commanded placement). Table placement with FixedCuboid.set_world_pose is also suspect; a kinematic body moved by set_world_poses reverts on the next step (needs set_kinematic_targets).
- Grasp sweep (scripts/isaac/hand_grasp_sweep.py, fixed base, wrist raised 8 cm in 1 s, 258 configs; json gates/sweep1.json): 0 lifts. Details in the report.
- 2026-11-26 old-demo live dump (scratch_pickref/run_pick_place_dump.py, ablations via PICKREF_ABLATE): the old demo (CPU and GPU) lifts a 5x5x10 cm box 12.5 cm with object mu 0.5, table mu 0.2, object contactOffset 0.1, hand effort 1.4 and hand kp 60 -> none of those differences (hand effort 300 vs 1.4, GPU vs CPU, CCD, friction, offsets) explains our 0 lifts. Real grasp (gates/old_grasp_trace.json): wrist yaw-only, pocket (0.12,0.045,0), final q index_0 0.69 middle_0 0.70 index_1/middle_1 0.9 thumb_0 -0.02 thumb_1 +0.03 (also jammed) thumb_2 -0.68, object pushed to (0.109,0.050,0.003) wrist frame and held. In our harness the wrist rises 1.7 cm and the box ends tilted/low during the close (not understood).
- 2026-11-26 arm effort limits (hand_grasp_factors.py --arm-effort): old IsaacLab arms actuator = kp 3000 kd 10 effort 300 vel 100 (waist 5000/5, 88/50/50) - the SAME kp/kd as our M.gains, but our USD effort limits are 25 N m (shoulders, elbow, wrist roll) and 5 N m (wrist pitch/yaw). With arm effort 300: wrist rise during the close 1.7 cm -> 0.6-0.9 cm, box tilt 14.7 -> 0.3-0.6 deg, finger end state (index_0 0.52-0.67, thumb_1 ~0, thumb_2 -0.68 with hand effort 300) matches the old demo's real grasp (0.69 / 0.03 / -0.68); the lift then raises the box 4 cm (obj_z 0.899 -> 0.94) before it slips out (index_0 0.67 -> 0.9). Not a lift yet. Closed-loop wrist hold (Pink-IK-like) not working in the harness (finite-difference Jacobian came out zero: unfinished).

## SONIC gait test (2026-11-27; scripts/isaac/sonic_gait_test.py, wrapper work/gait_run.sh; results gates/gait_a|b|c|d.json + gait_summary.json)
SIMULATION (Isaac + the real SONIC deploy binary, planner messages sent straight to it at 20 Hz, planner mode 1 slow walk = 0.1-0.8 m/s in the deploy source,
mode 2 walk 0.8-2.5, 3 run 2.5-7.5). NOT the real robot. Bare floor (house3 floors, walls/objects switched off), free pelvis, PhysX tensor-view root pose
(checked identical to art.get_world_poses here). Speed = net along-heading distance over a window, or 0.5 s moving average (MA) of pelvis position; 0.5 s MA
of an ideal instantaneous stop still needs ~0.45 s to fall below 0.05 m/s, so every 'MA stop time' below has ~0.5 s of measurement lag in it
(t_settle = last time the pelvis is > 3 cm from its final position is the lag-free version). Medians of N=2-3; the physics is deterministic, so repeats are
NOT independent (e.g. both 30 deg offset walks gave bearing 17.1). Falls: 0 in 101 measured runs (one fall in a recovery phase of gait_c, robot reset by reboot).
Messages: movement = unit vector in the deploy's heading frame (frame = robot yaw at deploy start; I started yaw 0), facing = unit vector, speed m/s; IDLE = mode 0.

| exp | condition | result (median) |
|---|---|---|
| 1 ramp 0.5 for 4 s then v, net speed last 2.5 s (N=3) | v 0.5/0.4/0.3/0.2/0.15/0.1 | 0.42 / 0.38 / 0.235 / 0.10 / 0.006 / 0.003 m/s; leg-joint activity vs standing 21x/21x/14x/12x/5x/1.5x -> 0.2 still walks (about half of command), 0.15 steps in place, 0.1 stands |
| 2 from rest, steady speed (N=2) | cmd 0.1/0.15/0.2/0.25/0.3/0.35/0.4/0.5 | 0.00/0.00/0.10/0.17/0.23/0.26/0.31/0.46 m/s; time to 10 cm 1.4/1.0/0.8/0.85/0.8/0.8 s (0.2..0.5); MA reaches 90 % of steady in 0.8-1.0 s |
| 3 braking from steady (N=3; pre-brake speed 0.22/0.33/0.42) | a speed 0 (still walk mode) | MA stop 1.65/2.0/1.85 s, 22/41/42 cm, settle(3 cm) 1.15/1.4/1.25 s |
| | b IDLE at once | MA stop 1.15/1.0/1.15 s, 8/13/19 cm, settle(3 cm) 0.6/0.5/0.55 s |
| | c ramp 0.5 s then speed 0 | MA stop 2.4/2.15/2.6 s, 40/30/55 cm, settle 1.8/1.5/1.95 s |
| | d ramp 0.5 s then IDLE | MA stop 1.4/1.7/1.75 s, 16/30/33 cm, settle 0.8/1.05/1.1 s |
| 4 turn in place (facing change while idle; N=2 for +, 1 for -) | 30/90/180 deg | 90 % of the final turn in 0.6-0.7 s for 90/180 (30 deg: 2.1 s, it creeps 17 -> 23 deg), done in 1-2.3 s; rotation achieved +23/+74/+144 (and -42/-68/-143); residual to the ABSOLUTE commanded facing (start yaw subtracted) 9-21 deg SHORT (30 deg: -9, 90: -16, 180: -21; negative side +11/+16/+20). Not corrected afterwards (stays for 8 s). Position drift 2-10 cm (max). |
| 5a move direction offset from facing 0, 0.4 m/s (N=2) | 0/30/60/90 deg | travel bearing -4/17/66/98 deg (30 deg walks at only 17), body yaw stays 0-3 deg (std 2-5): a genuine crab/side walk, the body does NOT turn; net speed 0.34/0.35/0.33/0.41 |
| 5b arc: facing and movement both rotate at w, 0.4 m/s (N=2) | w 10/20/30 deg/s | body yaw rate 9.5/20.4/29.9 deg/s, travel bearing rate 8.8/20.3/30.5 deg/s, so radius ~ v/w (2.6/1.1/0.75 m from commanded 0.4; actual speed is ~0.3-0.35 so true radius ~15 % smaller). Yaw lags the facing command ~1 s at the start. |
| 6 straight 0.4 m/s, 6 m (N=2) | | took 17-19 s (mean 0.32-0.35 m/s); lateral drift -17 cm at 3 m (-25, -9), -43 cm at 6 m (-47, -40), always to the right (all straight walks drift right ~4 deg: exp1 lat -6..-10 cm per 2.5 s); heading wanders +-5 deg |
| 7 mid-walk heading change (facing + movement together; N=2) | +20 / +45 / -45 deg | yaw 50 % in 0.8/0.4/0.6 s, 90 % in 2.0/1.4/1.7 s, overshoot 13/9/8 %, final error -3/-0.4/+1.6 deg; travel direction within 10 % of the new bearing after 1.05/0.8/1.35 s; speed after change 0.33-0.35 |

Findings: H1 (0.3 is only the start threshold) is NOT what the sim shows: from rest 0.25 and 0.2 already walk (0.17 / 0.10 m/s), 0.15 and 0.1 do not (steps in place / stands), the
same cut-off whether walking already or not (between 0.15 and 0.2). But the achieved speed is 50-75 % of the command below 0.4 (0.3 -> 0.23, 0.2 -> 0.10), and at 0.5 it is 0.42-0.46.
The old 'steps in place below 0.3' note (gate9/10) therefore applies to the steady speed you get, not to a start threshold: nothing walks usefully below ~0.2 command.
H2: IDLE stops the pelvis within ~0.5-0.6 s (3 cm settle) and ~8-19 cm; 'speed 0' keeps walking 1.2-1.4 s and 22-42 cm; a ramp is WORSE than an immediate stop (the deploy keeps its gait
phase while the speed is small). The earlier 1.2-2.2 s S8 times are partly a measurement artefact (0.5 s MA lag, 0.04 m/s 'still' threshold with sway; instantaneous PhysX speeds in
steady walking range 0.08-0.68 m/s for a 0.3-0.5 command) and partly real when the stop is a speed-0/hold command rather than IDLE: stop with IDLE. 
H3: turns are fast (1-2 s) but open loop and undershoot by 9-21 deg, and the yaw is not held at rest (start yaw after a 2 s idle was up to 23 deg off facing 0, median 2.4 deg in 31 runs): turn,
read the IMU/pelvis yaw, re-command the remainder. Diagonal walking is real crabbing but under-delivers the angle at 30 deg; sideways is not needed. Gradual facing rotation gives clean arcs.
Limits of this test: mode 1 only; flat floor; 2-3 runs; yaw sign mix; heading frame = robot yaw at deploy start; rtf 1.0, deploy max step gap 0.2 s.

Repeat on the real robot (stopwatch, tape, phone video at 60 fps from the side; harness slack; deploy keyboard or the Appendix-A publisher; planner mode slow-walk):
1. Marks every 0.5 m over 4 m. Stand, command 0.5 for 4 s, then 0.4 / 0.3 / 0.2 / 0.15 / 0.1 (separate runs, 3x): time to cross marks 2-4 m -> speed; note 'steps in place' by watching the feet.
2. From rest at 0.2 / 0.25 / 0.3 / 0.4 / 0.5, 3x each: stopwatch from the key press to the first 0.5 m mark and to the 2 m mark.
3. Brake from steady 0.3/0.4/0.5 after 3 m of walking: (a) speed 0, (b) IDLE/stand key, (c) 0.5 s ramp; film; time from the key to both feet still, and the toe position vs the tape (3x each). Use the video frames, not a moving average.
4. Turn in place 30 / 90 / 180 deg, left and right, 3x: stopwatch to feet still; tape/protractor on the floor for the final heading; note whether it keeps correcting.
5. Move direction offset 0 / 30 / 60 / 90 deg from the facing at 0.4, 3 m: mark the end point and measure the angle of travel and whether the chest turns; arc by turning the facing at 10-30 deg/s (key presses Q/E are +-30 deg steps in the keyboard handler, use the publisher for a ramp): chalk the path.
6. Straight line 0.4 for 6 m along a taped line: lateral offset at 3 m and 6 m, heading at the end (tape across the feet), 3x.
7. While walking at 0.4 change heading by 20 and 45 deg: stopwatch from the key to the body facing the new direction (video), 3x.

## Sim queue 2026-11-27 (evening): P4 safety checks under the real SONIC deploy, then click-to-go re-run
- Start: load 0.3, GPU idle, no Kit job of ours running. Harness gap found: the sim's RobotSession uses RuntimeConfig() defaults (deadman 'disarm'), no facing_state_path, S1 limits vx 0.2.
  New scripts/isaac/p4_safety_sim.py builds the robot package's runtime (robot_runtime.yaml + g1_limits_day1.yaml, inhibit, facing state file, stand hold stream) and swaps it into
  the Bench session ("serve restart" = new controller + OperatorRuntime on the same running deploy). Single Kit job via guarded_run --kit. Obstacle source in the sim = runner.clearance_ahead
  (NOT the robot's lidar_distance/guard path) - stated limit of checks (d).
- P4 runs so far (p4_sonic_5, gates/p4_sonic_5.json, 0 guard pauses): a1 re-ARM after 1.32 rad turn: max pelvis yaw change in 3 s after re-ARM 3.15 deg PASS; a2 after serve restart (file kept, 5 s gap, no msgs sent): 1.63 deg PASS (gap 0.1 deg); a3 file removed: ARM refused, preflight 'controller' fail with 'restart the SONIC deploy, then ARM' PASS (arm_why only says 'preflight not green: controller'; the text is in the preflight detail).
  b1/b2 stop walking (0.33 m/s achieved for 0.4 cmd, stop dist 0.185 m) / standing: no fall, z>=0.787, only IDLE msgs at 20.1 Hz, re-ARM works. c crashed in the script's own report line (fixed, rerun p4_sonic_6).
  Harness caveats: (1) the robot-code engineer edits the dev tree while I run (groot_controller 21:55, obstacle_stage 21:56, robot_runtime.yaml 21:54) - hashes are in res['tree']; (2) SIM PHANTOM: the runner reports a persistent obstacle 0.26-0.28 m ahead from 4 camera points at z 0.61-0.63 (the robot's own hand/arm in SONIC pose) in some starts -> the new pure-turn clearance blocks every turn (p4_sonic_1/4). Checks a-c therefore run with the stage's distance source forced to 'nothing ahead' (CLEAR), check d uses the real runner source.
- P4 p4_sonic_10 (a,b,c,d; 0 guard pauses; after fixing my sampling bug: one stack step = 0.5 s of sim time with 2 Hz sensors, speeds now over 1 s): a1 1.16 deg, a2 1.73 deg, a3 refused (preflight 'controller': 'restart the SONIC deploy, then ARM'); b1 stop at 0.49 m/s -> 0.233 m stop, tilt 7.7, no fall, IDLE only at 20.1 Hz; b2 standing OK; c IDLE 0.26 s after the last heartbeat (event heartbeat_lost 0.26 s, deadman 0.3), stays armed+inhibited, no motion when the heartbeat returns with the key still held, resumes (0.42 m/s) after a release. c in earlier tries: walking at 0.4 started badly in 2 of 4 jobs (p4_sonic_6 fell 70 deg, p4_sonic_8 tilt_limit 22 deg > 20 disarm) - separate sim finding (walk start wobble).
  d with the REAL runner source INVALID: the runner reports a persistent obstacle 0.3-0.9 m ahead (arm/hand self-view or floor, z 0.6) so the stage caps to 0.23 (< min_walk 0.3 -> IDLE) and the robot never moves, pure turns always 'blocked' even with no box. => d rerun with a MODELLED lidar (true box pose + blind zone model), p4_sonic_11.
- P4 FINAL (p4_sonic_10 a,b,c; p4_sonic_12 d with modelled lidar; guard pauses 0): a PASS (1.2 / 1.7 deg; file removed: refused), b PASS (stop dist 0.233 m from 0.49 m/s, IDLE only 20.1 Hz, no fall), c PASS (IDLE 0.26 s after the last heartbeat), d1 low 0.4 m box stops at 0.443 m pelvis-to-face (reading vanished at 0.577 m, memory held 21 s with key held), d2 tall box 0.606 m, d3 pure turn blocked at readings 0.30/0.40 m. NEW BUG d4 memory deadlock (requests_for_robot_code.md).
- NEXT: Part 2 click-to-go on SONIC, then Part 3 (pick re-run, effort limits), Part 4 (doors).
- P2 c2g_sonic_p2a (c1,c2,c3 n=1, map house3_m2, 0 pauses): 0/3. c1: accepted (3.25 m, 2 legs, tol 0.30), STOPPED 'no motion: commanded -0.30 rad/s 6 s in turn, pose moved 0.01 m': the pipeline guard zeroes the turn (stop_detail turn_allowed false: camera_obstacle 0.32 / costmap 0.225 m at body cell (0.325,-0.225) z 0.61-0.64 = the robot's own hand/forearm in the SONIC default arm pose; same phantom as P4 d). c2/c3: REFUSED 'robot is not armed': the new controller safety (groot_controller.py 21:55) 'facing lead saturated for 1 s with no turn command (wrong facing frame?)' latched after the sim rebooted the deploy at reset without telling the controller. Harness fix (isaac/scenarios.py Bench.reset: ses.ctrl.confirm_deploy_restarted() after deploy.reboot() = the operator's serve --deploy-restarted). c2g_sim.py got C3-C6 goals (--only c1,c2,c3,c4g,c5,c6).
- P2 c2g_sonic_p2b (6 goals n=1, 0 pauses, gates/c2g_sonic_p2b.json, runlog c2g_sonic_p2b_runlog): 0/6 reached. c1 STOPPED 'no motion' turn; c4g STOPPED 'no motion' go; c5 STOPPED 'no motion' turn: in all three the executor asked (turn -0.3 rad/s / go 0.3 m/s) and the pipeline runner's own guard held the runtime target at 0 (stop_detail limiting costmap/memory 0.175-0.28 m ahead, camera points z 0.61-0.68 at body cells (0.22-0.33, -0.33..-0.22)) = the robot's own hands: SONIC default arms (shoulder pitch 0.2, elbow 0.6) hang forward, hand ~0.40 m from the body axis, sim self_view_radius_m 0.40 (real robot value is 0 = off). c2 (doorway): walked 0.61 m, cross-track 0.55 m, tilt 21.4 deg > 20 -> 'disarmed (tilt_limit)', min clearance 0.183 m (< 0.25: touch of the door frame wall); c3 REFUSED not armed ('preflight upright' after the previous trial's tilt trip); c6 NOT_STARTED 'no room to turn here: only 0.17 m clear of the map's obstacles' (start (6.5,3.0) in the sim map).
- P2 c2g_sonic_p2c (c3 x2, c1 x2; 0 pauses): c3#0 STOPPED no motion (turn, guard held target 0), c3#1 FAILED 'persistent obstacle at (4.94,1.34): 3 stops within 15 s' (the robot's own hand 0.34 m ahead of (5.0,1.0)), c1#0 REFUSED not armed (preflight upright), c1#1 STOPPED no motion (turn).
## GATE VERDICT 2026-11-27 for the first real-robot nav test (>= 4/5 goals within 0.30 m, no collision, no guard override, first blocker per failure; walk speed 0.3 m/s = executor floor, SONIC slow-walk; 0.5 not exercised because no goal ever walked)
**FAIL: 0 of 10 click-to-go trials reached the goal (6 distinct goals; c1, c2 doorway, c3 wall-side/corner, c4g doorway+off-line, c5, c6), SONIC, map house3_m2, 0 guard pauses.** Collision: 1 (c2, door frame, clearance 0.183 m < 0.25, after a tilt-limit trip). Guard override: none attempted (the guard was the thing that stopped the robot).
Ranked causes (evidence in gates/c2g_sonic_p2a/p2b/p2c.json + runlogs, events.jsonl stop_detail):
1. Self-detection phantom (7 of 10 trials: c1 x3, c3 x2, c4g, c5): the pipeline runner's guard sees the robot's own hands (SONIC default arms hang forward, camera points z 0.61-0.68 at body cells 0.22-0.33 m forward / 0.2-0.33 m to the side, range 0.4 m from the camera) as an obstacle 0.17-0.28 m ahead; the guard zeroes the target, executor reports 'no motion' STOPPED after 6 s, or the goal service FAILED 'persistent obstacle'. Sim self_view_radius_m is 0.40 (a guess that fits the hand only marginally); on the real robot it is 0 = OFF (config/sensor_mounts.yaml), so the real robot would be blocked the same way. First blocker = perception self-view mask / arm pose, not planning or walking.
2. SONIC walk-start wobble (c2: tilt 21.4 deg > 20 limit during the turn/walk start -> disarm; also 2 of 4 walking-start jobs in P4 c): cross-track 0.55 m, door frame clearance 0.183 m.
3. Arm preflight 'upright' fails after a tilt trip / reset (c3#?, c1#0 REFUSED not armed): harness + wobble, second-order.
4. Map: start (6.5,3.0) read as 'only 0.17 m clear of the map's obstacles' (c6 NOT_STARTED): the sim map (house3_m2) has obstacle cells (ghosts / own-body) within 0.17 m of an open-floor start.
Not run: 0.5 m/s goals (nothing walked), WBC.
- PART 3 stand-in (pk_si_*, TensorBody reads verified: pose_read_check ok in every run): cup side 0/3 'closed on nothing (closure 1.00)' at home phase, object moved 0.0; cup top 0/3 plan fail 'object out of reach for the top grasp'; small box side 2/3 strict success (lift 0.10-0.107 m, place err 0.02-0.024) + 1 timeout in place (lift 0.15, moved 0.082); small box top 0/3 plan fail (reach). Queued: q_p3b (sonic+wbc same grid), then q_p4 doors (push=grasp_1, pull=grasp_0, --vary seeds 1-5, standin and sonic). Then effort-limit comparison.
- PART 3 first grid (pk_si_*, pk_sonic_*, pk_wbc_*; 36 runs, 0 pauses): ANOMALY: in EVERY cup_table run object_start_truth z = 0.05 (cup on the FLOOR), the planner's centre z 0.812: with the default --lateral -0.35 --edge 0.11 the cup is placed off the kinematic table (0.6 m wide; the start shift of 0.08 m adds to it) and falls before the skill starts -> all default-argument cup results are VOID (the skill reaches for z 0.81, the cup is at 0.05). Re-running the cup cells with --lateral -0.18 (cup on the table), queue q_p3d (pk2_*). Small box cells are valid: stand-in side 2/3 strict (lift 0.10-0.107 m, place err 0.02 m; #3 timeout in place, lift 0.15), top 0/3 plan 'out of reach'; SONIC side 0/3 and top 0/3 plan 'out of reach' (SONIC pose/height differs from the stand-in), WBC 0/6 plan out of reach.
- PART 4 doors (dr_*, --vary seeds 1-5, 20 runs, 0 pauses): 0/20 held-through >= 80 deg. stand-in push: door opened 53.8/68.6 deg in 2 runs (held-through 44.2 / 2.2 deg: #1 real grip then 'doorway clearance 1.5 cm' and hand did not open; #3 grip lost, a shove) and 3 failed at 'closed on nothing'/alignment (door 3 deg); stand-in pull 0/5 (arm error 12.6 cm; 4x 'timeout in approach after 12 s', door <= 0.9 deg); SONIC push 0/5 (grip lost 15.6 deg / closed on nothing / 3x timeout in pregrasp), SONIC pull 0/5 (arm error 20.5 / 8.6 cm, timeout in walk 30 s, alignment + waist_yaw at limit, timeout in approach).
- PART 3 effort (hf_old_default vs hf_old_arm300 = hand_grasp_factors.py --plan old, 4 pockets x gains A (authored finger effort 1.4 N m) / H (x214 = 300 N m): lift success 0/8 in BOTH; arm effort 25 (authored shoulder/elbow, 5 wrist) vs 300: wrist rise during the close 1.72 -> 0.63 cm and tilt 13 -> 9 deg at the planned pocket, still no lift (obj_rise <= 0, hand rise 13-15 cm). The effort limit is a sim config option (CLI --arm-effort, GAINS table), no code edit needed; it is not what stops the grasp.
- PART 3 cup re-run with the cup ON the table (--lateral -0.18; pk2_{standin,sonic,wbc}_cup_{side,top}_{1-3}): stand-in side 0/3 'closed on nothing (closure 1.00)', cup swept off/moved 0.59 / 0.40 / 1.77 m (#3 fell to the floor), lift never; stand-in top 0/3 plan 'out of reach'; SONIC side 0/3 and top 2/3 plan 'out of reach', top#3 'ready: pelvis tilt 84 deg' (fell); WBC 0/6 plan 'out of reach'. Small box on the table: stand-in side 2/3 strict (only success in 60 pick runs), everything else fails at plan/home.
- ALL QUEUES DONE 2026-11-27 ~23:50; nothing of ours running.
- 2026-11-27 late: coordinator fixes in tree (turn_memory, clear_memory endpoint, camera_self_box). Rerun p4 d (p4_sonic_13) then c2g P2 rerun + start-wobble characterisation + phantom analysis. Pick/doors paused.
- P4 d rerun with the coordinator's fixes (p4_sonic_13 d1-d3 + d4, p4_sonic_15 d4 only; 0 pauses; tree hashes in the JSONs): d1 low box stops 0.575 m (reading vanished 0.563), d2 tall 0.535, d3 pure turn blocked at 0.30/0.40 m (PASS). d4: removed obstacle: walk blocked (moved 0.0; cap 0.29 < 0.3 walk floor), turn in place allowed (stage turn_memory 0.25 rad/s, then released after 0.8 rad: turned ~2.7 rad in 9 s), walk then free (0.5 m in 4 s); clear_memory: wrong confirm -> ValueError, 'CLEAR MEMORY' -> {'cleared': True, held {1: 0.64}} logged (obstacle_memory_cleared), walk after clear moved 0.73 m then TILT_LIMIT trip (walk-start wobble again; p4_sonic_13 also tilt 21.1 deg after the turn+walk). d4 PASS on the logic.
- P2 rerun queued (q_p2n: c2g_n_a c1 x3, c2g_n_b c2,c3 x2, c2g_n_c c4g,c5,c6 x2).
- c2g_n_a: deploy init timeout 150 s (Kit start under load 24; 'LowState not available' > 227 s) = infrastructure flake, no trials; re-queued as c2g_n_a2.
- P2 rerun with the fixes (tree hashes in c2g_n_b/c2g_n_c JSON 'tree'; 0 pauses): c2g_n_b c2 #0 NOT_STARTED 'no room to turn: only 0.27 m clear of the map's obstacles'; c2 #1 REFUSED not armed; c3 #0 REFUSED not armed; c3 #1 STOPPED 'no motion' turn (guard: costmap 0.275, body cell (0.375,+0.275) z 0.20-0.37, 8 camera points). c2g_n_c: c4g x2 REFUSED not armed; c5 #0 REFUSED, c5 #1 STOPPED 'no motion' in GO (guard sent 0.30 m/s, pose moved 0.01 m); c6 x2 NOT_STARTED 'no room to turn: only 0.05 / 0.09 m clear of the map's obstacles'. 0 of 7 reached so far.
  NEW first blocker for most of these: the START. In c2g_n_c the robot tripped tilt_limit (20.1 / 21.5 / 21.0 deg) right after the scenario reset (before any goal), 3 of the resets; afterwards the arm preflight 'upright' fails for ~8 retries -> REFUSED not armed. That is the deploy-start transient after a teleport/reboot, not the click-to-go code.
  camera_self_box effect: phantoms reduced but not gone. Remaining stop_detail events: camera points at body cells (0.325, +0.225) z 0.843-0.856 (14 pts; INSIDE the box band 0.4-0.9, still counted in the costmap) and (0.375,-0.175) z 0.19-0.36 and (0.375,+0.275) z 0.20-0.37 (BELOW the band: low hand/forearm or shin). Also in P4 d the standing runner reading in empty space was 0.28-0.74 m.
- WALK-START WOBBLE characterisation (p4_wobble_1.json, section w, 0 pauses): straight walk from a calm stand, 6 starts x 3 speeds x 3 conditions = 54 walks: tilt >= 20 deg in 0 of 54 (max 11.6 deg); per cell (n=6) 0/6 at 0.3, 0.4, 0.5 m/s with renders on + runtime ramp (max 7.0/8.1/10.8 deg), renders PAUSED (no sensor-render stalls) + ramp (5.7/6.3/6.7), and renders on + direct planner step bypassing the ramp (9.2/8.0/11.6). Peak tilt arrives 1.2-3.0 s after the command. Reset+ARM start transients (18): max tilt 3.3-11.1 deg, 0 trips. => with a calm start and a straight walk the wobble is NOT reproduced; neither the command ramp nor the render stalls matter. The trips seen elsewhere (c2g resets 20.1/21.5/21.0 deg, c2g turn phases 20.8/21.4/20.0, p4_sonic_8 walk 22 deg, p4_sonic_13 walk after a 153 deg turn 21.1, p4_sonic_15 walk after a turn 21 deg) all involve a TURN or the c2g process (HTTP server + 3 heartbeat threads) -> testing turns in p4_wobble_2 (section w2).
- p4_wobble_2.json (w2, 8 reps, 0 pauses): turn-only 0.3 rad/s 3 s: 0/8 (max 10.7 deg); turn 3 s then walk 0.4 3 s: 1/8 FELL (76 deg) and 1/8 18.3 deg (others 5.7-9.5); walk 3 s then turn: 0/8 (max 11.9) except the follower of the fall. So a walk started right after a turn in place is the only combination that wobbles (2/8 >= 18 deg) in the sim; straight walks 0/54.
- ROOT CAUSE of most 'no motion' c2g failures (c2g_n_dbg2 trace with rt/sup state): sup.need_neutral stays TRUE with held=True heartbeats at 66 Hz, so motion_authorised() is false and the target is ZERO although the stack's external cmd is (0,0,-0.3) and the guard says 'ok' (safety ok, reasons []). Harness bug (mine): c2g_sim's heartbeat threads hold the dead-man latch (held=True) from before ARM (and the sim's /api/arm path _do_arm does not send the released heartbeat that ses.arm() sends), and bench.reset's own arm is undone by the deadman (default deadman_action 'disarm') when the heartbeat pauses during the reset. UI-03 (neutral first) is a real rule; the real page sends held=False until the operator presses HOLD. Fix in c2g_sim.py: heartbeats with held=False through ARM, then held=True after armed. => the P2 reruns c2g_sonic_p2*/c2g_n_* 'no motion' (and some REFUSED) results are HARNESS-INVALID for the pipeline guard/phantom diagnosis; they stay valid only as 'the harness as it was'. The 'phantom' P4(d) readings (real_runner_reading 0.28-0.74 in empty space) are independent of this and stay. Rerunning P2 with the fixed harness.
- PART 5 cancelled by the user (p5_sim.py and the analytic swept-radius helper removed; nothing run, no obstacle_measured_sim.md).
- PART 5 REINSTATED (user: full plan). Recreated scripts/isaac/p5_sim.py (turn swing: wall at 9 distances 0.20-0.60, front+side, 90/180 deg, wz 0.25/0.5, both directions; contact reports + link-origin distances; braking idle vs guard ramp, N=5) and p5/swept_radius.py (URDF FK: swept radius origin 0.33 m (index_1 fingertip links), with stated hand extents 0.49 m; forward reach 0.39, lateral 0.41). Queue q_p5: p5_b then p5_a1 (after c2g_n_f1).
- c2g_n_f1 (FIXED heartbeat order: released heartbeats through ARM, then latch; c1 x3, c2 x3; 0 pauses; tree in JSON): 0/6. need_neutral now false and the first turn works (c2: 3/3 turn phases ran, ext cmd 0.26 rad/s passed). c1#0: turned, walked 1.15 m, 1 auto-replan ('off-path', robot 0.9 m east of the line), then TILT_LIMIT 20.1 deg -> 'disarmed' (final 2.25 m from goal). c1#1, c1#2: REFUSED not armed (a tilt trip right after the reset, 21.2/21.3 deg, then 'upright' preflight). c2 x3: STOPPED 'no motion in go': stack output (0.3, 0, 0.09) and sup.target 0.3 but rt.last_cmd 0: the runtime's ObstacleStage reads distance 0.0 ('blocked', direction 1) from runner.clearance_ahead = 0.0 (the runner's fail-closed value) while stack.safety reports 'ok', reasons [] -> inconsistency: clearance_ahead 0.0 without a stack stop reason (also stage 'turn_memory' with distance 0.0). First blocker for c2 = that fail-closed clearance reading, not the camera phantom.
- P5(B) braking DONE: p5_b.json (N=5 per speed, idle vs guard ramp). Waiting for p5_a1 (wall turns, N=1 full grid).
- P5(B) braking (p5_b.json, N=5/speed, pelvis travel after IDLE until MA speed < 0.03 for 0.5 s): IDLE: 0.3 -> median 0.076 / worst 0.151 m, 1.2 / 1.65 s; 0.4 -> 0.138 / 0.151 m, 1.45 / 1.65 s; 0.5 -> 0.146 / 0.269 m, 1.65 / 1.95 s. Guard-style (ramp 4.5 m/s^2 then IDLE below 0.3): 0.3 -> 0.098 / 0.162 m, 1.65 / 1.75 s; 0.4 -> 0.144 / 0.196, 1.35 / 1.55; 0.5 -> 0.192 / 0.337, 1.6 / 1.8. Actual steady speed for cmd 0.3/0.4/0.5: 0.27 / 0.36 / 0.46 m/s. 0 falls in 30.
- P5(A) first pass p5_a1.json (144 runs, N=1, 14 'fell_before'): labelled D is the placement distance; the robot drifts 0.1-0.2 m toward the wall during the 2.5 s settle after the teleport, so D is unreliable by that drift -> p5_a2 re-run records D_actual (queued after the click-to-go f2 job).
- c2g_n_f2 (c3,c4g,c5,c6 x2; fixed harness, 0 pauses): c3#0 STOPPED 'no motion' in GO, c3#1 REFUSED not armed, c4g#0 REFUSED not armed, c4g#1 STOPPED 'no motion' in go, c5#0 STOPPED 'no motion' in go, c5#1 NOT_STARTED 'no room to turn: only 0.17 m clear', c6#0 NOT_STARTED 0.05 m clear, c6#1 REFUSED not armed.
## GATE VERDICT (rerun with the coordinator's fixes + the fixed harness): FAIL. 0 of 14 click-to-go trials reached the goal (goals c1 x3, c2 doorway x3, c3 x2, c4g x2, c5 x2, c6 x2), SONIC, 0.3 m/s (executor floor), 0 guard pauses; collisions 0 (c1/c2 touched earlier runs only); no guard override.
Ranked blockers (evidence: c2g_n_f1/f2.json + runlogs; trace columns hold rt/sup state):
 1. In the 'go' phase the runtime ObstacleStage reads runner.clearance_ahead = 0.0 (the runner's fail-closed value) while stack.safety is 'ok' with no reason: stage 'blocked', rt.last_cmd 0 (c2 x3, c3, c4g, c5: 5 of the 8 trials that got as far as 'go'). The camera phantom is mostly gone (turns now execute; camera_self_box helps) - what remains is this 0.0.
 2. Tilt-limit trips (20.0-21.5 deg) right after the scenario reset or a few seconds into a walk (c1#0 mid-walk; resets in f1 trials 1-2): then 'REFUSED not armed' (preflight upright) for the next trial: 6 of 14 trials never started because of it.
 3. Map start cells: 'no room to turn here: only 0.05-0.17 m clear of the map's obstacles' at c5#1, c6 x2 (the start pose is open floor; the map house3_m2 marks obstacle cells there).
 Wobble characterisation: p4_wobble_1 (54 straight walks from calm, 3 speeds, ramp/direct/no-render) 0 trips, max 11.6 deg; p4_wobble_2 turn then walk: 1/8 fell (76 deg), 1/8 18.3 deg; c2g process itself (HTTP server + heartbeat threads) trips about 1 in 3 starts -> the start transient + turn-then-walk are the sim's weak spots, not the speed (0.3-0.5) nor the command ramp.
 Phantom answer: the camera-hand phantom was the sim's own SELF-VIEW (SONIC hanging arms in the D435 view) and camera_self_box removes most (turns now run); a smaller residue (hand at z 0.2-0.37 below the box, 0.84 m inside it in the costmap) remains; the new 0.0 clearance in 'go' is a different runner fail-closed state.
- P5 DONE: obstacle_measured_sim.md written (braking p5_b.json N=5; turns p5_a2.json N=1, 122 valid; 0 pauses). Zero-contact radius 0.40 front / 0.45 side (+0.05 margin); hands sweep the largest radius; d_stop 0.43/0.51/0.69 m vs the ramp rule 0.65/0.77/0.92 m.
- 2026-11-28: robot-code fixes (clearance None + RunnerClearance, camera_self_box lower edge 0.15). Applied RunnerClearance in isaac/session.py (lambda: self.stack.runner). Queue q_g: c2g_g1 (C1 x3), g2 (C2,C3 x2), g3 (C4g,C5,C6 x2), g4 (reset-trip experiment 'rs': 6 resets hb_off vs 6 hb_on, tilt recorded 50 Hz).
- c2g_g1 try 1 and 2 PAUSED by the guard (load > 28, other users) -> discarded as invalid; try 3 running.
- c2g_g1 (C1 x3, tries 1-2 PAUSED by the guard at load > 28 and discarded; try 3 valid, 0 pauses, tree hashes in JSON): 0/3. #0 FAILED 'no progress (replan 3.45 vs 3.47)': the robot turned, then sat at (5.0, 0.78) for ~45 s with the stage 'capped'/'turn_only': ObstacleStage distance constant 0.457-0.532 m ahead although the guard says ok; cap = sqrt(2*0.3*(0.532-0.5)) = 0.139 < 0.3 walk floor -> IDLE -> robot never moves 0.1 m -> the memory (moved >= 0.1 m rule) never expires = the memory deadlock again, now for FORWARD walking, fed by a 0.53 m reading in empty space (own hand / lidar self-hit). Also clearance_state toggles 'fail-closed: ground_not_ok' <-> ok every ~0.5 s (new event works; status text visible: obstacle.warning 'fail-closed: ground_not_ok', 'runner has not ticked'). #1 and #2 REFUSED not armed after tilt trips (tilt_limit at t=248 and 378).
- c2g_g2 (C2 x2, C3 x2) and c2g_g3 (C4g, C5, C6 x2), 0 pauses: 0/8. REFUSED not armed x4 (c2 x2, c3#0, c4g#1) + c5#0 (preflight 'upright' after a tilt_limit trip: 5 tilt_limit transitions in the two runlogs), c4g#0, c6 x2 NOT_STARTED 'no room to turn: only 0.09-0.18 m clear of the map's obstacles', c3#1 STOPPED no motion in go (turned, walked 0.14 m, then runner 'stop ground_not_ok', then stage 'blocked'/'turn_memory'), c5#1 STOPPED no motion in TURN: stage 'blocked' with reading 0.07 m (own body/hand in front).
  TOTAL this rerun: 0 of 13 trials (C1 x3 in g1, C2 x2, C3 x2, C4g x2, C5 x2, C6 x2). Gate FAIL.
- Lidar cells vs the robot's own links (FK of the SONIC default pose, p5/swept_radius.json, cell in body frame): f2 (0.325,+0.225) z 0.60-1.23, 47 lidar pts: 0.10 m from left_hand_index_1_link (origin (0.229,0.241)); g2 (0.375,-0.175) z 0.74-0.79, 8 lidar pts, f1 (0.375,-0.175) z 0.79-0.85, 14 lidar pts: 0.16 m from right_hand_index_1_link. All within a Dex3 finger/hand extent (~0.16 m) of own fingers; no real object exists in the empty house3 kitchen -> sim lidar self-hits of the robot's hands (the 0.10 m arm mask is smaller than the hand). They still matter: a cell reading of 0.5 m gives the stage memory cap 0.139 (< walk floor) and c1#0 sat still for 45 s.
- c2g_g4 'rs' crashed in my own code (name clash); redone as c2g_g5. Finding on the way: with the heartbeat threads OFF during Bench.reset the reset's own ARM is ALWAYS refused ('UI heartbeat 0 Hz') -> 'armed_after_reset False' in every trial since the start; the real SONIC start transient therefore happens at the trial's HTTP ARM.
- c2g_g5 try 1 PAUSED by the guard at 10/12 (load), discarded; try 2 running.
- c2g_g5 (reset-trip experiment, 12 resets, try 3, 0 pauses after 2 discarded; tree in JSON): trial_like (c2g way: heartbeats OFF during the reset so Bench.reset's ARM is refused, then HTTP ARM): 2 clean tilt trips at/after the ARM (136 deg/tilt_limit, 99 deg/tilt_limit = falls), 1 contaminated reading (69.6 deg at t0 = previous fall; ended armed), 3 clean (max 6.2 / 5.8 / 15.1 deg). hb_during_reset: 1 of 6 above 20 deg (26.2 deg during the start window at t=32.7 s), others 5-16 deg. Versus the p4 harness (same Bench, same deploy, no HTTP server / heartbeat threads): 0 trips in 18 starts + 54 walks (max 11.6 deg). A 'wait N s before ARM' cannot be tested: the root is held until ARM (the start message releases it), so the transient only exists after ARM. Conclusion: not intrinsic SONIC speed/ramp; leading cause = the click-to-go harness process (HTTP + 60 Hz heartbeat threads + goal service competing for the GIL with the 50 Hz wall-clock deploy); not proven (no run with threads on and off in one job).
## GATE VERDICT (2026-11-28 rerun with clearance None + camera box 0.15): FAIL, 0 of 13 trials reached (C1 x3, C2 x2, C3 x2, C4g x2, C5 x2, C6 x2), no collisions, no guard override, 0.3 m/s only.
First blocker per failure: C1#0 stage memory cap 0.139 from a 0.53 m lidar self-hit -> IDLE forever (replan 'no progress'); C1#1,#2, C2 x2, C3#0, C4g#1, C5#0 REFUSED not armed after tilt trips (start transient, harness process); C3#1 runner stop 'ground_not_ok' after 0.14 m then stage 'blocked'/'turn_memory'; C5#1 stage 'blocked' reading 0.07 m during a pure turn (own body/hand); C4g#0, C6 x2 map 'no room to turn' 0.09-0.18 m.
- 2026-11-28 (3rd tree): applied the requested change: session.py autonomy_overrides("sim_sonic" if ctrl_cls is not None else "sim"). NOTE: the sim Bench ALREADY overrode pelvis_height_m.sim to 0.788 for SONIC (scenarios.py SONIC_PELVIS_HEIGHT_M since 11-24), so the sim's ground check never saw 0.72; the flapping seen in c2g_g1 (clearance_state fail_closed 'ground_not_ok') happened with 0.788. Trace now logs obstacle_source (parts) + obstacle_info per sample. Queue q_h: c2g_h1 (C1 x3), h2 (C2,C3 x2), h3 (C4g,C5,C6 x2), h4 (rs2: 6x bare vs 6x threads, same process, tilt from ARM).
- c2g_h2: deploy init timeout flake (no trials), re-queued as c2g_h2b. c2g_h1 (C1 x3): REFUSED not armed x2, c1#1 STOPPED no motion in go: lidar inf, camera_obstacle flips 0.61-0.99 m <-> inf in empty space (ground plane misfit), stage memory 0.5005 -> cap 0.0175 -> IDLE forever; clearance_state toggles fail_closed(ground_not_ok)/ok 37x in ~100 s: the ground check STILL FLAPS with pelvis 0.788 (the sim already used 0.788: Bench override).
- c2g_h4 (rs2, 0 pauses, tilt from the ARM): bare (no heartbeat threads, internal heartbeat, p4-style) 2/6 >= 20 deg (80.9 fell, 26.8 tilt_limit; others 4.4-14.8), threads (3 HTTP heartbeat threads, c2g style) 1/6 (91.3 fell; 19.7 and 18.2 close). Medians of the max tilt 10.5 vs 12.7 deg. => the trips are NOT process load: the same Bench/deploy start after a reset trips about 1 in 3 starts either way (N=6 each): the SONIC start transient (deploy reboot + root-hold release) in this sim. p4_wobble_1's 0/18 start trips used calm(); the walk itself never trips (0/54).
- c2g_h1/h2c/h3 results (3rd tree, sim_sonic applied): 0/10 so far. h1: C1 REFUSED x2 (tilt trips), #1 no motion (camera_obstacle 0.6-0.99 m flipping with inf in empty space + memory 0.5005 -> cap 0.0175). h3: C4g x2, C5 x2 REFUSED (5 tilt_limit trips in 6 resets), C6 x2 NOT_STARTED map 0.13-0.23 m clear. h2c: C2#0 NOT_STARTED map 0.22 m, C2#1, C3#0 REFUSED, C3#1 STOPPED no motion in TURN: stage 'blocked': 'obstacle memory 0.28 m ahead (closer than 0.40 m): no turn ...' - the memory is STALE: the stage object lives across scenario resets (teleports) in my harness. Harness fix: Bench.reset now calls rt.clear_obstacle_memory('CLEAR MEMORY'). Re-running everything as c2g_i1-3 (q_i).
- c2g_i1/i2/i3 (after the harness fix: stage memory cleared at scenario reset; 0 pauses; trees in JSON): 0/13 again. c1: #0 'no motion' in turn (stage 'blocked', reading 0.37: the RUNNER's own memory 0.38 after a costmap 0.475 hand cell), #1 tilt_limit 21.6, #2 REFUSED; c2#0 STOPPED 'touched furniture/wall' (clearance 0.061 m, cross-track 1.83 m: the robot DRIFTED ~2.7 m from the start pose (5.2,5.0) to (7.83,3.86) during the post-ARM transient with no command, ground_not_ok stop at the start), c2#1 NOT_STARTED map 0.17 m, c3#0 REFUSED, c3#1 STOPPED no motion in 'go': stage distance 0.5005 'capped' cap 0.0168 (< 0.3 walk floor) while ALL instantaneous parts are inf; c4g x2, c5#0 REFUSED, c5#1 walked 0.4 m then the same 0.5006 memory cap 0.019 (parts at that time costmap 0.775/camera 0.744 flipping with inf), c6 x2 NOT_STARTED map 0.03-0.12 m clear.
  => FIRST BLOCKER now: the ObstacleStage memory latches ONE transient 0.50 m reading (memory 'a farther reading never replaces it', expiry only after moving 0.1 m) -> cap 0.017 -> IDLE forever; the live per-source parts are inf. Second: tilt trips / a ~1/3 failure of the SONIC start after a reset (bare 2/6, threads 1/6), including a 2.7 m uncommanded drift in c2#0. Third: the map's start cells. The ground check still flaps (clearance_state fail_closed 'ground_not_ok' toggles 26-37x per 100 s in h1/h2c) with pelvis 0.788: the sim ALREADY used 0.788 for SONIC (Bench override), so sim_sonic changes nothing for the sim.
## 2026-11-28 c2g_j1-3 (newest tree, ObstacleStage mode STOPDIST in the sim session only, 3-tick/0.3 s memory debounce on; 0 guard pauses; 0.3 m/s only)
- Harness: scripts/isaac/c2g_sim.py got --stage-cfg (yaml `obstacle_stage:` applied by obstacle_stage.configure to the SIM session's stage in place; values = config/obstacle_stopdist_example.yaml: table 0.162/0.196/0.337, reaction 0.4, margin 0.15, turn 0.50; d_stop 0.432/0.506/0.687), --clear-starts, --ground-log. Mode is logged in the JSON (obstacle_mode, obstacle_stage), in every trial (obstacle_mode, obstacle_mode_end) and in every trace sample (stage_mode). Shipped defaults untouched (ramp). No onboard/** edits.
- Start cells (gates/c2g_j_starts.json): map clearance = MapPlanner.planner.turn_ok(x, y, 0.5) over a 0.1 m grid within 1.5 m of the old start, same side of the door wall, >= 2.5 m from the goal; the value saturates at 0.83 m, so the rule was 'clearance >= 0.8 m (limit asked: 0.6), nearest to the old start'. Old/new: C1,C3 (5.0,1.0) kept (0.83); C2,C4g (5.2,5.0)->(5.2,4.9); C5 (2.0,5.0, was 0.68)->(1.8,5.0); C6 (6.5,3.0, was 0.09)->(6.8,3.7). Goals unchanged. Result: 0 of 13 NOT_STARTED for map reasons (was 3-4 of 13).
- RESULT 0 of 13 (c2g_j1 C1 x3, j2 C2,C3 x2, j3 C4g,C5,C6 x2). 0.5 m/s not run (no 0.3 goal reached).
  C1#0 STOPPED no motion (turn, then stage 'stopdist'/'blocked' with distance 0.34-0.43 while the live parts were 0.7-inf); C1#1 FAILED touched wall (min clearance 0.058, robot at (3.9,0.15), ground_not_ok stop then obstacle_stop); C1#2 FELL (77.6 deg); C2#0 REFUSED not armed; C2#1 FAILED 'no progress (replan 5.95 vs 3.26)'; C3#0 REFUSED not armed; C3#1 no motion in go (stopdist 0.40-0.43 vs live 0.65-0.94); C4g#0 no motion in TURN (stage blocked/turn_memory 0.36-0.41, live 0.92-0.98); C4g#1 REFUSED not armed; C5#0 touched wall/furniture (clearance 0.073, walked 2.75 m, final 6.3 m from goal); C5#1 no motion in go (stopdist 0.41-0.43); C6#0 no motion in TURN (stage 'blocked' 0.43 vs live 0.45-0.89, true clearance 1.1 m); C6#1 no motion in go (stopdist 0.43).
- Debounce: the exact old failure (a single 0.5005 reading -> cap 0.017 forever) did NOT appear again. But the stage memory still latched near readings 0.36-0.43 m in empty space in 7 of the 8 trials that showed a stage block (the 8th, C6#0, had live readings 0.44-0.45 m): the false near readings last >= 3 ticks / 0.3 s (camera_obstacle 0.4-0.9 m flickering with inf, same time as the ground check flaps), so a time debounce cannot reject them. With stopdist the latched value (<= 0.432 = d_stop at 0.3 m/s) blocks walking and the 0.1 m travel needed to expire it never happens -> still a deadlock. Ramp vs stopdist: no difference in outcome (0/13 both); stopdist only moves the threshold 0.65 -> 0.43 m, and the false readings sit at or just under 0.43 (latched memory shrinks by commanded travel) so it blocks anyway.
- GROUND CHECK (per-tick log gates/c2g_j{1,2,3}_ground.jsonl: plane normal/offset/inlier fraction/rms/n_in/tilt, region and band point counts, roll/pitch, truth pelvis z/tilt, fit_ok, gate_ok, reason, corridor result; samples around 8 toggles per run in the JSON 'ground_diag.toggle_samples'; PNGs gates/c2g_j{1,2,3}_ground_png/tog*_{before,at}.png): 4078 ticks, 215 gate toggles; 449 ticks fit failed, 448 with reason 'plane tilt > 12 deg' (1 'offset'); never too few points (region 13-21k points), never low inlier fraction (the rejected plane has 0.68-0.94 inliers, rms 0.013 m) and the pelvis height is fine (0.77-0.80). So the floor IS found, but it is found TILTED by 12-18 deg (normal y 0.2-0.26) in the gravity-aligned frame; the fit refuses > 12 deg. Good ticks: plane tilt median 3.8 deg. Residual plane tilt follows the IMU attitude: normal_y = -1.11*roll + 0.03 (r -0.51), normal_x = 0.90*pitch (r 0.49), and with the true body tilt (r 0.56); 66% of the failed ticks are at truth tilt > 5 deg vs 16% of the good ones. PNG tog0_at: after alignment the floor still slopes ~0.4 m across y +-1.5 m, and the raw depth image is visibly rolled. => the gravity alignment (roll/pitch from the IMU) leaves most of the body sway in the camera view (the camera tilt is bigger than the roll/pitch handed to gravity_align: camera on the torso/head, which moves relative to the pelvis IMU under SONIC, or a convention/sign issue); the plane tilt then hovers around the 12 deg limit while the robot sways. Not proven which (waist angles not logged). Side effect: the same misaligned floor puts floor points at 'height' 0.1-0.3 m = the camera_obstacle 0.4-0.9 m phantoms that feed the stage memory.
- Start transient: 5 tilt_limit trips (22.4, 23.2, 20.1, 20.2, 21.9 deg) + 1 fall (C1#2 77.6 deg mid-trial after a turn) in 13 trial starts; 3 trials REFUSED not armed afterwards (C2#0, C3#0, C4g#1).
## 2026-11-28 c2g_j1-3 trajectories + ground-check root cause (analysis from logs; one short Kit job c2g_k_tilt2, 0 pauses)
PART A (plots gates/c2g_j_traj/*.png, overview_contact_sheet.png, table.json). DATA GAPS: the JSON stores no plan per trial (only nav_status_end path of the LAST trial per file); the plan drawn is an OFFLINE re-plan on house3_m2 (MapPlanner, same map/planner) from the start to the goal (length matches goal_resp.length_m within 0.1-0.3 m except replans). Actual path = the harness 'trace' (truth x,y every ~1.5-2 s sim, last 60 samples; coarse, so path length is a lower bound; service walked_m also shown). Blocker marker = final truth pose (+ nearest_cell of the last stop_detail where logged).
Per trial (moved = trace path / service walked_m; disp = first->last trace point; left = final distance to goal; time sim):
 j1 c1#0 STOPPED no motion: 2.2/2.59 m, disp 0.24, left 3.08, 25.5 s: walked a loop, ended 0.35 m from start; first block 'hold' then stage stopdist.
 j1 c1#1 FAILED touched wall: 0.29/1.18, left 4.05, 6 s: trace starts 1.3 m from the nominal start (drift before the goal), ground_not_ok stop first, min clearance 0.058.
 j1 c1#2 STOPPED fell (77.6 deg): 0.72/0.65, left 3.66, 3 s; ground_not_ok stop at the fall; moved away from the goal (west).
 j2 c2#0 REFUSED not armed (tilt trip before). j2 c2#1 FAILED no progress: 1.41/1.87, left 4.42 (start-goal 3.2: moved 1.3 m EAST, away), 6.5 s, first ground_not_ok.
 j2 c3#0 REFUSED not armed. j2 c3#1 STOPPED no motion: 0.21/0.22, left 4.22, 11 s, first 'speed_capped' (stage).
 j3 c4g#0 STOPPED no motion: 0.37/0.48, left 3.86, 31 s, first ground_not_ok. j3 c4g#1 REFUSED not armed.
 j3 c5#0 touched wall: 1.85/2.75, left 6.35 (start-goal 4.81: walked WEST to x=0.17, away, hit the west wall, clearance 0.073). c5#1 no motion: 0.20/0.29, left 5.02, 14 s, speed_capped.
 j3 c6#0 no motion: 0.01/0.0, left 2.50, stage blocked at d=0.432 (= d_stop 0.4 m/s row); c6#1 no motion 0.07/0.1, left 2.63, stage stopdist 0.430.
 Net progress toward the goal (start-goal minus left): <= +0.24 m in all 10 trials that started; NEGATIVE (moved away) in 5 (c1#1 -1.0, c1#2 -0.6, c2#1 -1.2, c5#0 -1.5, c5#1 -0.2). 3 of 13 REFUSED. 0 reached.
PART B ground-check flapping. Evidence:
 1. At rest the fitted floor is level (tilt 0.01 deg): the camera mount pitch/roll values are right (47.6 deg d435, sensor_mounts.yaml) -> not hypothesis (3 mount value).
 2. Structure: sim d435 prim = torso_link/d435_link/camera (rigid with the TORSO, moves with the 3 waist joints); the runner's cam_to_body is the FIXED mount at waist zero (sensor_mounts.yaml xyz_pelvis 'waist at zero'; camera_pose_from_mount); roll/pitch come from the PELVIS IMU (state.imu.quat, imu_pelvis). Only the lidar gets waist_correct (stack._lidar_in_body, RunnerConfig.lidar_waist_correct, default False); the depth camera never does. (hypothesis 1 true by construction.)
 3. New probe (sim harness only: scripts/isaac/c2g_sim.py --ground-log now also logs truth pelvis/torso_link rotation, depth stamp, tick time; job c2g_k_tilt2, C1 x1, 570 ticks): the fitted floor normal equals EXACTLY R_imu(now) . R_torso(t_img - 0.5 s)^T . e_z : corr 1.00 / 1.00, rms error 0.0006 (normal units; observed rms 0.076) -> conventions (roll/pitch sign, alignment applied once) are CORRECT (hypothesis 2 ruled out: no sign error, no double alignment). Two causes remain, both visible in that equation:
    a. the torso leans against the pelvis (angle torso vs pelvis: mean 2.0, max 18.8 deg; SONIC leans the waist when turning/stepping); the camera follows the torso, the IMU the pelvis, the mount is waist-zero. Earlier-run cross-check (state.jsonl waist joints, 4078 ticks of j1-j3): ticks with |waist roll|,|pitch| < 1 deg have tilt > 12 deg in 0.5 %, others 15 %.
    b. SIM ONLY: the depth image stamped t shows the scene at t - 0.5 s (image content one 0.5 s update older than its stamp; the camera updates at ~2 Hz, 57 distinct stamps in 570 ticks, configured 10 Hz), while roll/pitch are read at the tick -> a few deg of sway mismatch plus the waist term.
    Counterfactual on the same ticks (share of ticks with predicted floor tilt > 12 deg / p95 tilt): as is 4.3 % / 10.4 deg; waist-corrected only 0 % / 5.7; stale fixed only 5.4 % / 13.2; both fixed 0 % / 1.7 deg. => the waist lean makes the >12 deg events; stale image adds a few deg.
    The false 'obstacles' follow: a 15-18 deg floor tilt puts the floor 0.4-0.9 m ahead into the obstacle band (self_model.py docstring has the same estimate: 0.17 rad waist pitch lifts the floor 2 m ahead by 0.34 m).
PROPOSED FIX (ONBOARD, NOT APPLIED; no onboard edits allowed): in onboard/stack.py step(): when f.joints has the waist joints, replace the depth frame's cam_to_body by the waist-corrected pose before the runner uses it, using the existing self_model helpers: Rw,tq from _torso(q) and R0,t0 from _torso0(); R' = (Rw R0^T) R_cam ; p' = (Rw R0^T)(p - h) + (tq - Rw R0^T t0) + h  (h = [0,0,pelvis_height]; same maths as waist_correct, applied to the camera pose instead of every point), then DepthFrame(stamp, depth, K, Pose(p', quat(R')), camera). Add RunnerConfig.camera_waist_correct (default True) next to lidar_waist_correct and set lidar_waist_correct True. Secondary (real robot): pair roll/pitch with the depth frame's capture time (ring buffer in SensorHub) instead of the tick time. The real robot has the same structure (config/sensor_mounts.yaml d435/mid360 parent torso_link, imu_pelvis; autonomy.yaml camera.mount_torso_xyz [0.06,0,0.43] pitch 50 = placeholder, unmeasured) so the fault is expected there too as soon as SONIC leans the waist; the real mount pitch value itself is unverified (no camera analogue of lidar_mount_check).
 Sim-side fix NOT applied: the 0.5 s image lag is a sim artifact whose mechanism (annotator update rate/latency in isaac/sensors._read_camera) I have not isolated; a blind stamp shift would hide it. Next step: log annotator frame ids/render times for the d435 in one short Kit job.

## c2g_j1..j3 "robot went opposite to the plan" - analysis 2026-11-28 (read-only, runlogs cmd/state.jsonl + trial traces; no Kit)
- NOT a frame offset. Facing reference is consistent in every trial: face (controller yaw, deploy frame) = IMU yaw - start yaw (c1: face -62 <-> imu 29 = 90-61; c2/c4g: face 0/-31 <-> imu 178/150; c5: face 3 <-> imu 2; c6#1 face -40 <-> imu 143). yaw0 is bound at the trial's HTTP ARM (groot_controller.py:613-619) AFTER Bench.reset (isaac/scenarios.py:276 teleport w/ start yaw, :290 deploy.reboot, :306 ses.arm), and the deploy takes its heading reference at `start` with the root held at the new yaw, so deploy frame == IMU - yaw0. Truth/IMU/localizer are the same map frame (IMU quat 90 deg at the C1 start, 180 at C2, 0 at C5). Executor turns go the right way (executor.py:938-945 wz = k*err; c1#0 err -49 -> wz -0.3, imu 94 -> 29 while the leg bearing is 41: 12 deg short, fine).
- What moved the robot "backwards": the SONIC start transient after the HTTP ARM (hold release), with ZERO command. gyro 2-5 rad/s, accel spikes 15-18 m/s2 for ~10 s after ARM (c2g_j3 ARM t=317.5, quiet again t~329; c2g_j2 ARM 228.5, still wobbling at 239). The goal is confirmed ~4.5 s after the ARM (c2g_sim.py:361-380: sleeps 3+1+0.5 s), i.e. inside the transient; the trace starts already displaced and cmd (cmd.jsonl) is [0,0,0] while it moves.
- Per moving trial (start cell -> end of trace, vs first plan leg bearing; robot heading from IMU): c1#1 218 deg vs plan 41 (177 apart; 130 off heading 88; trace starts 1.3 m from the start cell); c1#2 197 vs 41 (157 apart; fell, tilt 77.6); c2#1 9 vs plan ~172 (163 apart; 169 off heading 178; moved 1.3 m east with cmd 0); c5#0 200 vs plan ~7 (173 apart; ~165 off heading ~0; 1.6 m west, cmd 0, hit the west wall; the executor then failed 'turn did not converge +73 deg'); c1#0 only 0.35 m net. So the motion is backward/sideways stumble relative to the robot heading; plans start in the heading direction (c2, c5 start facing the goal), hence 'opposite'. n=5 of 5 is the transient direction, not a command direction.
- The 'barely moved' trials (c1#0 late, c3#1, c4g#0, c5#1, c6 x2): the ObstacleStage returns cap 0.0 with 'blocked'/'stopdist' reading 0.30-0.43 m (own hand/arm, known phantom; trace obs_info) so rt.last_cmd = 0 while ext (executor) asks 0.3/0.3 (c4g#0 'blocked' 0.2996 m for 10 s; c6#1/c5#1 stopdist 0.43/0.36). 'no motion' is the guard chopping the command (also ground_not_ok flapping, c1#0 cmd alternates 0.3/0 every 0.5 s).
- Fix proposals (harness, none applied): (1) c2g_sim.py trial(): after the HTTP ARM wait until gyro < 0.1 rad/s and pelvis speed < 0.03 m/s for 2 s (about 12 s) BEFORE /nav/goal, and re-read truth start; fail the trial as 'start_transient' (not nav) if displacement > 0.3 m or tilt > 20. (2) Stop heartbeat-off reset: leave hb on during reset so Bench.reset ARMs and waits S1_SETTLE_S (3 s was not enough either: transient ~10 s). (3) Obstacle stage self-hit: separate blocker (stage cfg). 
- Real robot Monday: facing design is frame-agnostic: executor commands a yaw RATE from the localizer heading error, controller facing = integrated rate clamped to IMU - yaw0, movement = body-frame dir rotated by facing; so a constant offset map(DLIO)<->IMU does not matter. It matters only if yaw0 is bound to a different IMU yaw than the deploy's at policy start (stale facing file, deploy restarted by someone else: ARM refuses via deploy identity), or if DLIO yaw sign convention differs from the IMU's (check once: rotate CCW by hand, both must increase). The start-release transient on the robot is not a hold-release (no root hold), so the sim transient is a sim artifact of the pinned root.

## 2026-11-28 c2g_m1 (final dev tree, same args as c2g_j1: C1 x3, stopdist stage cfg, ground-log) - STOPPED, gate not run
- 1 Kit job via guarded_run --kit, 0 guard pauses (exit 0, 486 s). All 3 start attempts of C1 ended with the robot FALLEN right at the ARM (tilt 100/85/85 deg; arm_sim_t 91/210/335) -> settle_result 'not_armed', never reached the settle wait. Ground log has only 19 ticks (t 91.0-91.9): pelvis_z 0.80 -> 0.75 within 0.1 s of the ARM, roll/pitch tiny at first, fit_ok/gate_ok 'ok' in all 19 ticks (no no_down_depth, no 'plane tilt' in those ticks - too short to say anything about the waist correction or flaps).
- Then harness crash: c2g_sim.py trial() line 467 KeyError 'bad' (start_phase 'not_armed' branch returns before a['bad'] is set); summary empty, no trials, no per-trial PNGs (c2g_m1_traj empty). One-line harness fix needed (a["bad"]=[] in that branch). NOT applied.
- C2-C6 and 0.5 m/s not run (instruction: sim never settles -> stop and report). Nothing about (1)-(5) is measurable from this run.
- Unknown cause: collapse at ARM. In c2g_j (old harness: settle only after ARM, no hb-on reset) the robot did not collapse at ARM, so suspect the new start_phase order (heartbeat ON during Bench.reset, reset's own ARM then possible second arm) or the stage/tree changes; not diagnosed.

## 2026-11-28 sim speed analysis + video module (read-only analysis, no Kit run, no edits to c2g_sim/scenarios/session/sonic/onboard)
c2g_mB (1 job, C1 x1, 393 s guard 'active'; Kit log + gates/c2g_mB.json timing + runlog):
- Kit process up / "app ready": 9.4 s (Kit log). Scene load (Bench init: USD, robot, sensors, deploy spawn): timing.scene_load_s 74 s -> first sim step ~85 s after launch.
- Sim clock: robot reset t_reset_begin 13.5 -> t_reset_end 94.5 sim s (81 s; SONIC sim is wall-paced 1:1 with realtime=True, so ~81 wall s; of that Bench.reset itself = reset_s_median 28.9 wall s, the rest is the deploy (re)start/Init Done wait + the harness' "heartbeat OFF -> ARM refused -> HTTP ARM after 1 s + 2 s sleeps"). ARM at 98.6, settle 3.8 s (wait_settle needs 2.0 s calm hold), navigation 15 sim s (FAILED 'no progress'), +0.5 s hb sleep +2.5 s standstill.
- Total sim_seconds 121; runlog state wall stamps run 85 -> 206 s, but the job ran to 392 s: ~165-185 s wall after the sim clock stops/slows are NOT visible in the sim logs. Machine load1 was 18-25 on 24 cores (other jobs) while ours is pinned to 4 cores; the PhysX 'copyInternalStateToCache while simulation is running' errors (Kit t 365-387 s) are right before TRIAL FAILED. Shutdown ~1 s after C2G_DONE (391.6 s). Plot/PNG/JSON write: seconds.
- Rough table (wall s): Kit start 9 | scene load 74 | reset+deploy init+ARM (sim 13->99) ~85-95 | settle 4 | nav 15 sim (~20 wall) | unexplained/slowdown-under-load ~165 | shutdown 1.  rtf (unpaced median outer step) 2.5-3.0x real time, i.e. the physics alone could run ~3x faster than the SONIC wall pacing allows.
- Other jobs: j1 3 trials 494 s, n_a3 3 trials 476 s, m1 3 start attempts 315 s, mA 1 trial 387 s: fixed cost per job (Kit+scene+first deploy init) ~95 s; per extra start ~60-110 s.
- deploy init timeout 150 s (SonicDeploy init_timeout_s) hit in c2g_h2, h2b, m1, n_a: it is a WALL timeout; under load1~25 the deploy (TensorRT engine load, 27 s nominal in mB: w=244 -> Init Done 271) needs > 150 s.
Speed-ups ranked (saving / validity risk):
 1. One Kit job for C1..C6 (+retries) instead of one job per group: saves ~95 s per extra job (Kit 9 + scene 74 + first deploy init). Risk low (j1/n_a3 already do 3 trials per job); trial independence rests on Bench.reset which already restores pose/faults/obstacle memory.
 2. Run the gate when load1 is low / give the job 8 cores (budget 8, job uses 4): the ~165 s unexplained slowdown and deploy init timeouts are load symptoms. Saves up to 40-60% wall; risk: SONIC is wall-paced, so MORE cores = fewer lag events, i.e. results become MORE faithful; but 2 Kit jobs then cannot run in parallel under the 8-core budget (throughput neutral, latency better).
 3. Skip the second deploy restart/reboot per reset (sonic_reboot_on_reset only after the first reset; check c2g reuses boot): saves 30-60 s per trial after the first; risk: start transient of a long-running deploy differs from a fresh one (heading frame) - must stay equal to what the real operator does, so keep it if the real procedure restarts.
 4. Shorter fixed sleeps in start_phase (1.0 + 2.0 s per ARM try, 2.5 s standstill, 0.5 s): saves ~5 s/trial; risk very low but only the ARM-preflight 'upright' wait is physical.
 5. Skip the 1.5 s render-paused post-reset run and the 0.5 s: ~2 s, no.
 6. Lower render rate / render_paused while no camera needed: rtf not the bottleneck (paced), so no wall saving for SONIC; helps only unpaced standin runs. Do NOT change for gates (sensors drive the stack).
 7. Unpaced sim (realtime=False) would give up to 2.5-3x, but the deploy is a real-time process (gives up at 0.5 s silence): invalid for SONIC. Not safe.
Harness redundancies (read-only): (a) Bench.reset ARMs then start_phase re-arms by HTTP with 1 s + 2 s sleeps, 8 tries; (b) reset settle 1.5 + 0.5 + S1_SETTLE + 1.5 s then wait_settle again (two settle stages); (c) snap/trial loop polls /nav/status every 0.5 s and builds a big trace dict with per-tick sup.status each time (CPU in the Kit process under load); (d) _mon runs at 50 Hz in the physics callback computing norms with numpy, (e) plot_trials/matplotlib import inside the Kit job; (f) the runlog (state/cmd jsonl) appends across jobs in the same dir so wall stamps from old runs mix in; (g) c2g_sim crashes at the end when start_transient (KeyError 'bad', noted in c2g_m1 entry) so no summary.
Video: NEW scripts/isaac/c2g_video.py + tests/test_c2g_video.py (5 pure-python tests pass with python3 -m pytest tests/test_c2g_video.py --noconftest). Isaac python has imageio_ffmpeg (bundled ffmpeg 7.0.2 binary), PIL, moviepy, no cv2; no system ffmpeg on PATH. Recorder = extra USD camera + Replicator render product + rgb annotator per view (follow: 2.5 m behind, 1.8 m up, looking at pelvis; topdown: 7 m above), 10 fps sim time, 640x360, text overlay (sim t, cmd vx/wz, stage cap, tilt, pos), ffmpeg pipe -> mp4 (gif fallback).
Lines to add to c2g_sim.py (not applied):
  ap.add_argument("--video", default="")
  (after bench built:) sys.path.insert(0, str(Path(__file__).parent)); from c2g_video import VideoRecorder; vid = VideoRecorder(args.video, bench, views=("follow","topdown"), name=Path(args.out).stem) if args.video else None
  (with the other every): if vid: bench.sim.every(0.02, lambda s: vid.tick(s.t, stage_cap=(bench.ses.rt.obstacle_info or {}).get("cap")))
  (start of trial(): `if vid: vid.start(name)`; end of every return path / after trial: `if vid: print("VIDEO", vid.stop())`)
First Kit run must verify: (1) camera prim /World/c2g_video_* creation does not change physics timing (compare rtf_median / lag_max vs a no-video run); (2) annotator get_data returns non-empty after first render and orientation/up is right (follow cam behind robot; check one frame); (3) tick inside the physics callback is allowed for Replicator get_data (else move to bench.sim.on_frame); (4) ffmpeg pipe from imageio_ffmpeg runs under the guard cgroup/cores; (5) the extra render product's GPU/CPU cost and that the lidar/depth sensor results are unchanged; (6) camera not seen by the robot's own sensors (it is a camera, no geometry).

## 2026-11-28 SONIC command audit (read-only, no Kit): why c2g_mB walks lurch (agent analysis; scripts in work/scratch_audit/)
- GROUND TRUTH of what the deploy received = gates/c2g_mB_runlog.deploy.log "Replanning" lines (57 lines; deploy prints on each replan). Walk start: IDLE -> SLOW_WALK speeds 0.09, 0.24, 0.24, 0.30 x5 (movement==facing, ~(0.52,-0.86), i.e. -1.03 rad) for ~1.1 s wall, then IDLE, IDLE, SLOW_WALK 0.24, IDLE. Matches cmd.jsonl reconstruction (reconstruct_planner_stream.py): 43 messages t=106.1-108.2, 6 IDLE<->walk flips, 5 messages with speed < 0.1 (0.03,0.09,0.03,0.03,0.09) sent as mode 1.
- Walk episodes in c2g_mB/j1/j2/j3 last 0.1-1.4 s each (gait test: 0.8-1.0 s to reach 90% of steady speed, 0.8 s to 10 cm): the stack never lets a walk develop. Sustained steady walk with clean messages: 0 falls in 101 gait-test runs.
- Gyro: calm 0.1 until 105.0; blips 1-2 rad/s during the IDLE turn at 0.3 rad/s (105.1-105.6); walk start 106.3 calm (gyro 0.2-0.6 for 0.7 s); jump at 107.0 (1.7 -> 3.8 rad/s, accel 24) exactly at first IDLE-mid-first-step (stage stopdist 107.02, distance 0.4285 < d_stop 0.432), then a 6 s recovery under constant IDLE (107.46+ all IDLE, facing fixed) until 113 (gyro 0.1) with no fall (roll/pitch <= 0.17 rad).
- NVIDIA senders: keyboard_handler.hpp sends constant speed (mode default -1 or 0.2-0.8 clamp l.272-273), momentum decay 0.999/frame (walk continues until R), no IDLE flips; pico gamepad sender: speed 0.1+0.5*mag, facing = smooth integral of stick. Our ramp starts at 0.03 (keyboard never sends < 0.2).
- Replay file for an open-loop A/B: scratch_audit/c2g_mB_planner_stream_replay.json (t_rel, mode, movement, facing, speed).

## 2026-11-28 ARM-collapse bisect + c2g_mB single trial (no baseline gate; stopped by user before more Kit jobs)
- Runs (1 trial C1 each, new tree, 0 guard pauses unless noted): c2g_m1/mA (heartbeat ON during Bench.reset) collapsed at ARM 4/4 (tilt 85-104, fallen); mR (+root released 1 s after first lowcmd) collapsed (tilt 80.5) -> release timing not the cause; mB (heartbeat OFF during reset, HTTP ARM) CALM: settled 3.83 s, tilt 1.0, disp 0.044 m. Same tree => cause is the harness start order (reset's own ARM ~1.6 s after the deploy's Init Done; calm j1 started 4.6 s after Init Done), not the waist correction/debounce.
- Harness now defaults to the calm order (hb off during reset, hb on before the HTTP ARM); --hb-off-reset/--release-first-cmd/sonic.py opt-in removed; KeyError 'bad' fixed (c2g_sim.py).
- Re-run of c2g_m1 (C1 x3) after the change: FAILED to start, deploy init timeout 150 s (host load 8-16, other users) -> no result; c2g_m1.json on disk is the old crashed one. No baseline for the old tree beyond mB's one trial.
- mB trial (C1#0, view of c2g_mB_traj/c1_0.png): turned 90 -> 41 deg (plan leg bearing 41, truth yaw = controller yaw), forward 0.3 only 1 s (t106.5-107.5), then stage 'blocked' 0.3993 (cap 0) latched ~10 s while all live sources were inf (memory latch from 0.50/0.43/0.40 camera_obstacle readings during sway, tilt 5.7-9.6); robot lurched ~0.6 m SW (backward to its heading) at t107-110 with cmd 0 (gyro to 2.2, accel 17); FAILED 'no progress' t117.8, walked 1.3 m. Waist correction: no_down_depth never seen in ticks logged (19 ticks m1, 7 ticks mA; not measured over a walk). Flap count not measured. 0.5 m/s, C2-C6 not run.

## 2026-11-28 new-tree review: SONIC command experiments A/B/C + click-to-go C1 (shaping fixes landed) - all files in gates/new_tree_review/ (README there)
Harness: --video added to c2g_sim.py and sonic_gait_test.py (c2g_video.py: follow + topdown cameras, near-clip cut-away of the house ceiling z 2.55, brightness x2.5 for the house, duplicate frames for skipped slices, lock; build on the stepping thread). Gait harness got A0/B1/B2/B3/C1 experiment functions, 50 Hz gyro/accel envelope from the LowState the deploy sees, per-run 20 Hz traces, --runlog (deploy.log in gates). c2g_sim.py: is_armed() = supervisor state (live.snap['armed'] was STALE after a start retry: 3 of 6 trials in n1/n2 were 'ok' but disarmed -> REFUSED 'robot is not armed'; fixed before n3). gait_run.sh/c2g_run.sh: CORES env (jobs ran with 8).
Recorder check: mp4 written, camera orientation sane, overlay readable. rtf: gait harness without video lag max 0.03 s, with video lag_gt50ms 168 / gt100ms 29 / max gap 0.19 s (a render per frame) - experiment results with and without video agree, no falls. c2g slice median 169-190 ms (mB/j1, no video) vs 224-240 ms (n1/n3 video), rtf 2.1-2.2 vs 2.6-3.0 (still > 1, paced). v1 camera (2.5 m behind, 1.8 m up) was OUTSIDE the house walls -> white frames; v2/v3 cut-away cameras work. Lidar/depth not compared against a no-video run beyond the img stamps (2 Hz both).
Gait results (planner messages straight to the deploy, mode 1, 0.3 m/s; no-video e2+e3, N=3 per cell; lurch = gyro > 2 rad/s or accel norm > 15 m/s2 within 3 s of the walk start, 50 Hz envelope): A0 lurch 2/3 (both by accel 15.4 / 19.0, gyro max 1.63) -> the accel>15 test fires on normal gait impacts, gyro>2 never in A0/B2/B3 (N=6 incl video); fell 0 in all 36 runs. B1 replay: 0/3 lurch, robot barely moved along the commanded direction (-0.05..0.00 m in 3 s; the replay never lets a walk develop; with video 1/3 gyro 2.16). B2 1/3 (accel 16.4), disp 3 s 0.50-0.76 m vs A0 0.45-0.76. B3 1/3 (accel 16.5), 0.51-0.70 m. C1 (90 deg IDLE turn, then 0.3 m/s; tolerance 0.35 rad because the deploy turn stops ~73 deg): nowait 0/3, gate 0/3 (waits 0.5, 0.6, 0.0 s), disp 3 s 0.65-0.78 vs 0.61-0.76; the TURN itself gives gyro 2.7-4.0 rad/s. => IDLE pulses, replay chop and turn-then-walk without a wait do not reproduce the c2g lurch (gyro 2.2-2.4 at walk start) by command shape alone.
C1 click-to-go, new tree, 0.3 m/s stopdist, 5 real trials (n1 t0,t2; n2 t1; n3 t1,t2) + 3 REFUSED (harness bug above) + 1 start transient (n3 t0: ARM collapse tilt 92 deg, 3 attempts fell; n1/n2 attempts also collapsed/displaced 0.6-1.6 m at ARM: the ARM collapse is NOT fixed): 0/5 reached. Progress along the plan 0.66, 0.03, 0.54, 0.02, 1.97 m of ~3.3 (best ever; n3 t2 walked 2.87 m, drifted 1.6 m off the path -> replan -> 'no progress'). Walk episodes 0.94+1.04 s; 0.04 s; 1.44 s; none; 1.34/0.16/0.38/1.64/0.88 s: the 1.5 s hold (hold ticks 12-28) kept the first walk ~1-1.4 s, then the stage cut it as soon as it expired. Stop reasons: FAILED no progress (replan blocked) x3, STOPPED no motion x2 (stage memory latched at 0.425 m, 0.005 m under d_stop 0.432, constant for 6-10 s while live camera reading 0.7-0.9 m, in 2 trials). Phantom readings (truth min clearance 0.69-0.90 m): 240/48/333 ticks < 0.65 m in the three walking trials, min 0.32-0.39 m; ground_ok flips per 100 s: 24, 20, 54 (0 in the two stuck trials). Gyro 2.0-2.4 rad/s and tilt 5-7 deg at walk start in the 3 walking trials (no fall, no backward lurch of 0.6 m as in mB). Old tree j1: 0/3 (walked backwards 2.6 m, touched wall, fell tilt 78); mB (new tree before shaping): walked 1.3 m, lurched 0.6 m backwards, stage latched 10 s.
Likely next cause (evidence: gates/c2g_n2_ground.jsonl t 335-336.5): the depth image refreshes at 2 Hz (stamps 335.0/335.5/336.0) while pelvis roll/pitch swing +-0.1 rad within 0.2 s during the walk-start sway; the fitted floor tilt goes to 7-11 deg, the floor 0.4-0.8 m ahead becomes a camera 'obstacle' (reading 0.78 -> 0.39 while walking, truth 0.84 m), stage cap 0, memory latch. Waist correction is in; the remaining term is the image-time/IMU pairing (sim 2 Hz image; also not done onboard). Not run: C2-C6, 0.5 m/s (C1 no progress).

## 2026-11-28 nav stack review (read-only; code + gates/new_tree_review n1-n3, c2g_j*, c2g_n_*; no jobs run)
- Reading chain (VERIFIED code): camera distance_positive and lidar distance are RAW distances from the body axis; the footprint costmap term is `raw - inflation_radius(0.30)` (runner.py:517-522); fused by min (runner.py:549-553), then stage memory (obstacle_stage.py:_read). So the stage's d_stop 0.432 (written as "distance from the axis", example yaml) is applied to a costmap reading that already lost 0.30 m: a costmap cell at raw 0.725 m reads 0.425 (cell centres are at 0.025+0.05k). INFERRED link: the constant 0.4250000000000004 seen at the start of n1#2 and n3#1 (camera live 0.7-0.97 m, truth clearance 0.79-0.9 m) = a raw 0.725 m cell minus 0.30.
- Release rule (VERIFIED obstacle_stage.py:_turned_out): a remembered point is released by a turn only when |turn| >= 90 deg or rem*sin(turn) > 0.45. For rem <= 0.45 only a 90 deg turn releases; n3#1 turned 56 deg (0.977 rad), memory stayed 0.425 for 10 s -> stopdist 300 ticks -> 'no motion' STOPPED. Memory travel is integrated from the SENT command (actual SONIC speed is 0.77x at 0.3), and a farther reading never replaces it.
- 'no progress' (VERIFIED service.py:629-641): blocked replan adds a lethal disc (0.35 m) at the stop cell; the detour must be shorter than the previous TOTAL plan by 0.5 m, so any detour fails by design (n1#0: 3.73 vs 3.27; n2#1 4.23 vs 3.19). The cell it blocks was a memory cell (stop_detail limiting memory 0.289, camera 0.903, n_points 0).
- Metric artifact (VERIFIED c2g_sim.py:599-606): max_cross_track is measured against the LAST plan over the WHOLE trace; n3#2 '1.613 m' = distance of the start pose (4.99,0.79) from the replan polyline starting at (5.87,2.11). Real cross-track vs plan 0 is about 0.5 m (from the figure; INFERRED). Off-path trigger is 0.35 m (service.py:78).
- Margin mismatch (VERIFIED numbers): planner r_lethal 0.30 + core band 0.07 (config.py), service turn check radius 0.30 (service.py:83), runner turn clearance 0.45, stage turn clearance 0.50, runner footprint half width 0.37, planner narrow-passage min width 0.74 = 2*0.37. A path 0.30-0.37 m from a wall is legal for the planner but the wall is inside the swept corridor for the stage.
- Sim sensors: 2 Hz one-process (scenarios.py:76-80) and freshness limits relaxed to 1.5/hz = 0.75 s (scenarios.py:177-180); real config 15 fps camera, 10 Hz lidar, 0.3 s. Stage debounce counts control ticks (50 Hz), so one 2 Hz frame satisfies '3 ticks over 0.3 s' (INFERRED).
- Real robot: autonomy.yaml lidar.enabled false, guard_camera down max_range 1.0, require_lidar false; what ran on the Jetson was guard_process (lidar only, z 0.15-1.3, min_range 0.4); DLIO untrusted (day1/TODAY_ADDITIONS.md:81), so click-to-go and the costmap/runner fusion are sim-only until the camera mount and DLIO are measured.
- Detail and scripts: scratch_review/ (cmd_scan.py).

## 2026-11-28 variants L (lidar-only obstacle source) / N (no random depth noise) / LN, C1, SONIC 0.3 m/s stopdist, harness of c2g_n3 - gates/new_tree_review/variants_L_N/ (README there)
Flags added (default unchanged): c2g_sim.py --obstacle-source lidar, --depth-noise 0 (install_variants; wrappers, no onboard edit; onboard has no switch: runner.py l.545-552 fuses camera/costmap/lidar unconditionally). N removes only the random part of apply_depth_noise (gauss sigma 0.001+0.0072 z^2, p_drop 0.005, p_edge 0.30); no camera pose noise exists in the sim.
Valid trials: L 3 (vL1#1, vL3#0,#1), N 4 (vN1#1,#2, vN2#1,#2), LN 3 (vLN1#1,#2, vLN3#2). Two jobs (vL1, vL2) were killed by SIGTERM from outside the guard (no watchdog event; cause unknown), vL2 lost; vLN2 deploy-init timeout (host load 11-14).
Results: L 1/3 reached (vL1#1: goal in 51 s, 12 walk bursts, 2 replans, 6.1 m walked for a 3.3 m plan; the other two FELL at walk start, tilt trip > 20 deg, gyro 4-7 rad/s, no stage reading at all). N 0/4 (phantom camera readings remain without noise: vN1#2 313 blocked ticks, readings < 0.65 in 316 ticks while truth min 0.80 m; vN2#2 561 ticks, truth 0.93; ground flips 10-157/100 s; vN1#1 tilt-trip before the first step). LN 0/3 (no sensing stop at all: readings < 0.65 m 0, first blocker none; 'no progress' replan x2, settle-gate stop x1). Hold (1.5 s) never fired in any variant trial (hold_ticks 0).
=> The camera obstacle phantoms are NOT the depth noise (N still stops on phantoms); removing the camera from the clearance removes every sensing stop but the robot still fails mostly by the gait: fall / tilt trip at walk start and drift off the path (cross-track 0.7-2.9 m). L sample is 1 success in 3 and cannot be called a rate. Lidar-only is a SIM EXPERIMENT: the lidar is blind inside ~1 m (day-1 notes), so a low box/step within 1 m, a drop edge (camera_drop removed), a thin or low obstacle that the lidar floor-relative threshold (0.10 m) misses, are NOT tested by these runs (the house is empty; the only obstacles are walls).
