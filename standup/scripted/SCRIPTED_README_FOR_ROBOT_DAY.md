# Scripted get-up on robot day (2026-12-12): one page

Nothing here has run on a robot. Everything below was measured in simulation (MuJoCo; see README.md for the numbers).
**Plan changed on 2026-12-11 09:20: use v8 (`traj/getup_v8.npz`), SUPERSEDED at 11:23 by v9 (`traj/getup_v9.npz`, the only file the runner accepts; there is no `getup.npz` alias). v8 = v7 with the knees tucked fully
(2.88) and the ankles flexed (-0.6/-0.87) already at 8.6-10.5 s, so the feet are closer under the hips before the push.
Isaac Sim (real harness, patched SONIC deploy, gate, 10 s idle), from lying on the back: 10/10 stood; hand-over 7 PASS,
1 fell 6.5 s after SONIC's start while the simulation ran slower than real time (harness marks it INVALID), 2 the deploy
crashed at start (port 5557 in use, another job). The 10 Isaac trials are not randomised (all nearly identical), so they
show the plan transfers, not how robust it is. v7 stood 0/12 in Isaac.** MuJoCo randomised: v8 184/200 (v7 181/200).
**Randomised Isaac (friction 0.4-1.2, torso -1..+3 kg, PD x0.8-1.2, random start): 15/20 stood and handed over;
the 5 failures fell back in the push (heavier torso with weaker PD), the retry did not fire (pelvis x-axis z 0.29 < 0.3)
and the player damped the robot on the floor. A forced abort during the rise (pelvis 0.42 m) dropped the robot into a
squat at up to 1.1 m/s, then it tipped over: the catch person matters most in the rise.** **With the robot-side runner itself (runner/getup_scripted.py, its gate and ZMQ start sender) in Isaac, randomised:
8/10 stood and handed over (gate -> SONIC in 0.02-0.04 s); 2 push failures were damped on the floor by the runner's
110 deg floor tilt limit.** **11:23: v9 (`traj/getup_v9.npz`, sha256 8000e3d2...) = v8 with the retry firing on a curled fall
(threshold 0.0): in Isaac it rescued 4 of v8's 5 failed conditions and stood 18/20 on fresh conditions; MuJoCo 184/200 as
v8. The runner layout still pins v8 until the runner agent updates the hash, and the runner's 110 deg floor tilt limit
damps before a retry can happen. Abort at 20 s (near standing) = the robot sits down and falls onto its back within
1.2 s: catcher/frame needed in the rise.** Expect the floor phase to be the riskiest part on the robot. A failure there is low (sitting height) and ends in damping.
The safety rules, people, places and catch-person/frame decisions in `../runner/ROBOT_TEST_PLAN.md` apply unchanged.
This runner uses the policy runner's code (DDS, prechecks, watchdog, keys, e-stop table, SONIC gate) with a trajectory
in place of the ONNX policy.

## Files and environment

- Folder: `standup_overnight/scripted/`. Copy the whole folder to the robot laptop.
- Trajectory: `traj/getup_v9.npz` (22.5 s, then it holds the SONIC default pose with the balancer).
- Runner (run from `runner/`; the old scripted/getup_runner_scripted.py is superseded): `getup_scripted.py` with `layout_scripted_g1.yaml`.
- Python: the same environment as `runner/getup_runner.py` (numpy, pyyaml, the unitree DDS binding). No ONNX is needed.

## Floor: the pads/mat requirement

- In the push from sitting to the crouch, the hands carry body weight and must not slide.
- Measured in MuJoCo (seed 7, N=100):

  | condition | success |
  |---|---|
  | hand friction ≥ 1.2 (rest randomised 0.3-1.5) | 99/100 (v8) |
  | friction ≥ 0.6 | 65/66 (v8) |
  | friction < 0.6 | 24/34 (v8) |

- Feet and pelvis friction did not matter.
- **Put a thin, firm rubber mat (a few mm, not foam) under the hand area.** The hands touch down beside and behind the hips.
  - Lay the robot on its back with its hips in the middle of the mat. The mat runs from the shoulders to the knees and is
    about 1 m wide.
  - The feet may be on the hard floor.
  - The rubber and the Dex3 hand surface were not measured: try a hand-slide test by hand first.
- Hard floor around it, 2 m clear, as in ROBOT_TEST_PLAN.md. Start position: lying on the BACK only. There is no plan from the front.

## Commands, in this order (stop at the first that fails)

```
cd standup/runner      # the layout is here; the recorded replay logs are in ../scripted/logs
# 1. file check, no robot: must print "check: trajectory loaded and inside the joint ranges"
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz check --layout layout_scripted_g1.yaml
# 2. replay, no robot: a recorded simulated run through the runner. Expect POLICY -> HOLD_FOR_SONIC and exit 0.
#    With a key at 5 s: expect "-> DAMP (key; robot lying ...)"
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz replay --layout layout_scripted_g1.yaml --replay ../scripted/logs/sim_v8_trial0.npz
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz replay --layout layout_scripted_g1.yaml --replay ../scripted/logs/sim_v8_trial0.npz --keys 5.0:x
# 3. robot lying on its back, READ ONLY (no publisher): the precheck must pass
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz dry-run --layout layout_scripted_g1.yaml --iface eth0 --seconds 20
# 4. robot: gains ramp on the lying robot, then freeze; 'd' ends
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz run --layout layout_scripted_g1.yaml --iface eth0 --allow-lowcmd --ramp-only
# 5. robot: full get-up, NO hand-over (the balancer keeps holding; operator stop/d per ROBOT_TEST_PLAN)
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz run --layout layout_scripted_g1.yaml --iface eth0 --allow-lowcmd --no-handover
# 6. robot: full get-up with hand-over to the PATCHED SONIC deploy (handover/PROTOCOL.md: start the deploy with the gate
#    file first, wait for its "[start-gate] loaded" line)
python3 getup_scripted.py --traj ../scripted/traj/getup_v9.npz run --layout layout_scripted_g1.yaml --iface eth0 --allow-lowcmd \
    --sonic-gate-file $GATE --sonic-log $SONIC_LOG
```

In the replay of step 2, the printed phase times read 0.00 s. The phase order and the exit codes are right.

## What should happen, and what to watch

| time (s) | phase | watch |
|---|---|---|
| 0-2 | RAMP (times include the 2 s ramp; plan time = runner time - 2): gains ramp to the first trajectory row | no motion |
| 2-9 | sit-up: knees up, on the elbows, then on the hands | elbows/hands on the mat, PALMS DOWN. The plan bends the wrists back (target -1.3 rad, end stop -1.61) so the hand lands palm-flat. **A hand that folds under (knuckles/back of the hand on the floor) means the push will fail**; that is the Isaac failure |
| 9-16.5 | push: hands behind the buttocks, shoulders extend, body moves forward over the feet, then the arms swing forward FAST (shoulders about 5 rad/s) | **hands sliding** = will fail (the plan restarts up to 2 times, then damping); arms swing through the space in front of the robot: nobody there |
| 16.5-17.5 | crouch hold, balancer on | |
| 17.5-23.5 | rise in 4 slow steps (1.5 s each) | knees and hips straighten together, no forward step |
| 23.5-24.5, then held | SONIC default pose, balancer holds; gate opens about 0.5 s later if all gate conditions hold | small ankle corrections are normal |

- **Wrist speed fault.** The runner faults at 0.9× a motor's speed limit. With v8 no simulated run reached it (0/200,
  max 0.86×; v7 also 0/200; v6 had 3/200, at the moment the hands leave the floor). If it trips on the floor phase, the robot is
  damped from sitting height.
- **plan_deviation.** The tilt leaves the planned envelope, or a leg tracks more than 0.6 rad off for 0.5 s. Lying or
  half-risen, this damps the robot.
- **Retries.** If the robot falls back onto its back after the push, the plan restarts from the measured pose (up to 2
  times, with stiffer arms). In MuJoCo (v6, seed 7) no retry led to a stand; in Isaac with v7 a retry fired once and
  failed the same way.
- **After every run:** check the wrist and elbow temperatures (they carry the load), the hands (Dex3 fingers touch the
  floor), and that nothing hit the wrists behind the back.

## Not checked

- Isaac hand-over after the full v8 get-up from lying: 7 PASS of 7 valid trials (10 s idle, drift 0.6-0.7 m during
  the idle, which is large: watch for SONIC creeping after the hand-over). The Isaac trials were not randomised.
- v8 in Isaac never reached the retry (the pelvis was pitched forward ~20 deg at the retry rows).
- In MuJoCo the push leans on the wrist pitch END STOPS: about 1.6 rad bent back, 5 Nm saturated, for several seconds.
  On the robot, stop after the first run and check the wrists.
- With v6 in Isaac the retry did not trigger: the robot lay curled, and its pelvis x-axis z of 0.30 was not above the
  0.3 threshold. With v7 it did trigger. If it does not, expect plan_deviation and damping.
- Real floor and hand friction, Jetson timing, a real IMU.
