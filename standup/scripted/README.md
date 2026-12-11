# Scripted get-up for the G1 (no RL): lying on the back -> SONIC default pose

Status line (keep in sync with STATUS.md): SEE "Measured results" BELOW. Nothing here has run on a robot.

## What it is

A keyframe trajectory (50 Hz joint targets plus per-row kp/kd) played by a small numpy player. On the feet the player
adds a joint-space balancer. The route, all in MuJoCo (GR00T g1_29dof_with_hand.xml, 36.2 kg):

1. **sit-up** (0-7 s, hand design). Knees up a little, the robot props itself on its elbows, then on its hands. Arms run at
   3x SONIC kp, waist at 4x. Measured 16/16 randomised to sitting.
2. **push** (7-~13.5 s, CMA-ES optimised). Tight tuck with the hands behind the buttocks. The shoulders extend to push the
   body forward over the feet, then the arms swing forward. It ends in a deep crouch on the feet. The balancer is
   already on for the last push keyframe.
3. **crouch hold** (1 s, balancer on).
4. **rise** (4 x 1.5 s, statically balanced path from design_rise.py, COM 4.5 cm ahead of the ankle). Uses a
   quasi-static feed-forward (static_ff.py) and the balancer.
5. **stand**: SONIC default pose. The balancer holds it until hand-over.

## Files

| file | what |
|---|---|
| `traj/getup_v9.npz` | THE trajectory since 2026-12-11 11:23 (there is no `traj/getup.npz`) = v8 + retry_fwd_z 0.0 (section "v9") |
| `traj/getup_v8.npz` | pick 09:20-11:23; pinned by runner/layout_scripted_g1.yaml = v7 with knees 2.88 and ankles -0.6/-0.87 at the first two tuck keys (feet closer under the hips before the push). Source `runs/getup_v8_source.json`; build as v7 with WRIST_BIAS=-1.3 (`eval_fresh.sh` with WRIST_BIAS=-1.3). The only plan that stands in Isaac (section "Isaac v8"). |
| `traj/getup_v7.npz` | previous pick (stands 0/12 in Isaac) = v6 + wrist pitch bias -1.3 rad while the hands are on the floor (4.5-11 s). Build: `WRIST_BIAS=-1.3 RETRY_MAX=2 ARM_ESC=1.333 RUN=runs/getup_v7_source.json $P make_traj.py --spec spec_v4 --out traj/getup_v7.npz --ff`, then envelope.py. `getup_v4/v5/v6.npz` are older versions |
| `player_core.py` | the player: start blend, range/rate clamps, balancer, abort (tilt envelope, leg tracking error), `validate()` |
| `balance.py` | the balancer: COM from leg FK + IMU, ankle pitch/roll offsets |
| `getup_runner_scripted.py` | the robot runner in trajectory mode. It subclasses `getup_runner_base.py`, a byte-identical copy of runner/getup_runner.py |
| `layout_scripted_g1.yaml` | layout for it (runner layout without the policy, getup timeout 75 s) |
| `handover_plugin.py` | the same player as a `handover/handover_sim.py` plug-in (NOT RUN: needs a Kit slot) |
| `make_traj.py`, `spec_v4.py`, `static_ff.py`, `envelope.py` | build: keyframes -> npz -> feed-forward -> tilt envelope |
| `stages.py`, `opt_stage.py` | CMA-ES (stage `full` = the whole get-up scored through the player) |
| `gsim.py` | MuJoCo harness: PD at 200 Hz, torque-speed box, randomisation |
| `evaluate.py` | randomised evaluation, success = the task definition |
| `sim_runner_test.py` | runs the ROBOT runner code closed loop on MuJoCo |
| `frames/*.png` | still-frame sheets |

## Reproduce

All commands are run from this folder. Python is `/home/connor/isaacsim/python.sh` (it has mujoco). `cma` is in ./pydeps.

```
P=/home/connor/isaacsim/python.sh; export GSIM_SELFCOL=1      # robot self-collision ON for everything below
# build (RUN = the optimiser result to use; getup_v7 = CMA sc_full3 gen-24 mean (runs/getup_v7_source.json) + WRIST_BIAS)
WRIST_BIAS=-1.3 RETRY_MAX=2 ARM_ESC=1.333 RUN=runs/getup_v7_source.json $P make_traj.py --spec spec_v4 --out traj/getup_v7.npz --ff
$P envelope.py --traj traj/getup_v7.npz --trials 30          # writes tilt_lim (required by the robot runner)
# measure
$P evaluate.py --traj traj/getup_v7.npz --trials 100 --seed 7 --hold 3 --out runs/eval_v7_s7.json
$P evaluate.py --traj traj/getup_v7.npz --trials 100 --seed 7 --hold 3 --hand-friction 1.2 --out runs/eval_v7_s7_pads.json
$P sim_runner_test.py --traj traj/getup_v7.npz --trials 20 --seed 100 --seconds 75
# or all of build + measure on the held-out seeds 7 and 11:  [WRIST_BIAS=-1.3] ./eval_fresh.sh SRC.json NAME 100 "7 11"
# Isaac + real SONIC deploy (patched copy), N back trials:  DEPLOY=../deploy_copy/gear_sonic_deploy CORES=3 MEM=15 ./run_isaac_handover.sh NAME $PWD/traj/getup_v7.npz 5
#   (HAND_MU=1.2 binds friction 1.2 to the hand colliders; plug-in step log isaac/NAME_k*.npz; plot: $P dev/plot_isaac.py out.png isaac/NAME.json)
MUJOCO_GL=egl $P dev/render_traj.py traj/getup_v8.npz frames/getup_v8_nominal.png 0 25 0.75
# optimiser (heavy: through the guard)
GSIM_SELFCOL=1 CORES=3 MEM=4 ./run_guard.sh full3 opt_stage.py --stage full --gens 300 --pop 14 --conds 10 --workers 3 --sigma 0.05 --seed 38 --x0 runs/snap_full3.json --resample --out runs/full3
# robot runner, file check only (refuses a file without a tilt envelope or with bad gains)
$P getup_runner_scripted.py --traj traj/getup_v7.npz check
```

Randomisation in every evaluation (opt_stage.sample_cond):
- friction 0.3-1.5, set on the robot geoms AND the floor. MuJoCo uses the max of the pair, and mj_sim.py's robot friction
  of 0.8 hid low floor friction.
- torso mass -1..+3 kg.
- kp and kd x0.8-1.2 per joint.
- command delay 0-10 ms.
- start joints ±0.15 rad, body roll/pitch ±0.1-0.15 rad, random yaw.

Success:
- pelvis ≥0.73 m and tilt <10° during the whole last 3 s;
- every joint slower than 0.5 rad/s at the end;
- no abort.

## Measured results

All in MuJoCo with robot self-collision on (GSIM_SELFCOL=1). Randomisation as above. Success as above.
Seed 0 was used to SELECT candidates, so the headline numbers are on seed 7 (never used for selection).

| trajectory | test | N | success | notes |
|---|---|---|---|---|
| **traj/getup_v8.npz** | evaluate.py, full randomisation, seed 7 | 100 | **89 (89 %)** | friction <0.6: 24/34; >=0.6: 65/66; wrist speed >0.9x: 0 (max 0.84) |
| **traj/getup_v8.npz** | same, fresh seed 11 | 100 | **95 (95 %)** | friction <0.6: 18/23; >=0.6: 77/77; speed >0.9x: 0 (max 0.86) |
| traj/getup_v8.npz | pads (hand friction >=1.2), seed 7 | 100 | 99 | |
| traj/getup_v8.npz | robot runner closed loop / file check | 20 | 20 / passes | replay log logs/sim_v8_trial0.npz |
| traj/getup_v7.npz | evaluate.py, full randomisation, seed 7 | 100 | **87 (87 %)** | friction <0.6: 21/34; >=0.6: 66/66; wrist speed >0.9x limit: 0 (max 0.86) |
| traj/getup_v7.npz | same, fresh seed 11 | 100 | **94 (94 %)** | friction <0.6: 17/23; >=0.6: 77/77; speed >0.9x: 0 |
| traj/getup_v7.npz | pads (hand friction >=1.2), seed 7 | 100 | 100 | |
| traj/getup_v7.npz | robot runner closed loop / file check | 20 | 19 / passes | 1 sim-host overrun_compute |
| traj/getup_v6.npz | evaluate.py, full randomisation, seed 7 | 100 | 85 (85 %) | friction <0.6: 19/34; 0.6-0.9: 17/17; >=0.9: 49/49 |
| traj/getup_v6.npz | same, hand friction >=1.2 (pads), rest randomised, seed 7 | 100 | **100 (100 %)** | peak contact force max 774 N |
| traj/getup_v6.npz | sim_runner_test.py: the ROBOT runner code, closed loop | 20 | 18 (90 %) | |
| traj/getup_v6.npz | `getup_runner_scripted.py ... check` (the runner's file check) | - | passes | v5 and the unclipped gen-24 file were REFUSED (knee plan > limit, see below) |
| traj/getup_v6.npz | seed 11 | 100 | 94 | 3 runs with wrist speed >0.9x over seeds 7+11 |
| traj/getup_v6.npz | evaluate.py seed 0 (selection set) | 50 | 46 / pads 50 | biased, for comparison only |
| traj/getup_v5.npz (sc_full3 gen 9) | seed 7 / runner | 100 / 20 | 74 / 17 | friction >=0.6: 63/66 |
| traj/getup_v4.npz (before resampled CMA) | seed 0 / pads / runner | 50 / 50 / 20 | 33 / 44 / 13 | |
| rise only (placed in the crouch) | dev/rise_player.py | 6 | 5 | |
| sit-up only (stage 1) | opt_stage conditions | 16 | 16 reach sitting | |
| standing hold at SONIC default, balancer | sim_balance.py, 3 deg start tilt | 20 | 20 | plain PD: 0/12, falls in 0.9-2.1 s |

Robustness attempts that did NOT help (seeds 7 + 11, N=200 each; v6 = 179, v7 = 181):
- slower arm swing: A 170 (81 + 89), C 164 (80 + 84). The swing's momentum is what gets the body over the feet at low friction.
- CMA with half the conditions at friction 0.3-0.6 and a 4x stronger speed penalty (sc_rob1 gen 23): 172 (83 + 89).
- wrist bias held to 13.3 s (wb13b): 170 (78 + 92).

So, for v7: the 90 % target is met over seeds 7+11 at friction >= 0.6 (143/143) and with pads (100/100), but not over the
full 0.3-1.5 range (181/200 = 90.5 % over both seeds, 87 % on seed 7). Earlier statement about v6:
the 90 % target is met with pads / friction >= 0.6 (66/66 in that range on seed 7, 100/100 with pads), and NOT met
over the full 0.3-1.5 friction range (85 %).

Failure causes, measured:
- **Low friction (<0.6).** The push needs the hands not to slide. All 15 v6 failures on seed 7 had friction < 0.6.
- Heavy torso (+2..+3 kg): 22/25 vs 40/50 at < +1 kg (mixed with friction).
- Retries: in v6 on seed 7 all 85 successes were first attempts; the retry did not rescue any run there (it did rescue
  8 runs of v4). It still returns the robot to a defined state.
- Peak contact force in successful runs: median 327 N. Failures at friction 0.3 can produce large impact spikes
  in MuJoCo (one 18.7 kN spike in v5, a fall); v6 max 2458 N.
- Wrist pitch speed above 0.9 x its motor limit in 2 of 100 runs (the runner faults on that and damps).
- Planned poses overlap at the wrists/elbows behind the back (up to 6.8 cm) and ankle-hip in the deep crouch
  (8.4 cm) - with self-collision on these become real contacts, measured self-contact forces <= 17 N.
- Knee plan values above the joint limit (3.77 > 2.88 rad, keys + feed-forward in the deep crouch) in v5/gen 24. The
  player clipped them, so behaviour was in range, but the runner refuses such a file. make_traj.py now clips the stored
  plan; v6 rebuilt with the clip measures the same (85/100, 100/100, 18/20).
- SONIC gate (runner HandoverCfg, tilt < 5 deg (also < 3), gyro, |dq| < 0.25, legs within 0.15 rad, 0.5 s): opens
  0.48 s after the plan end in 9/9 runs that stood (dev/gate_check.py on v4).

## Final phase and hand-over (closing the loop)

SONIC's stiff hold alone does not keep a standing G1 up. Measured here as well: plain PD at the SONIC default pose
falls in 0.9-2.1 s, 0/12. So the last phase must keep balancing. In this design the balancer does that: the trajectory's
last row is held with ankle feedback, measured 20/20 at a 3° start tilt and 18/20 at 5°. It keeps going until the
runner's hand-over gate opens (handover/PROTOCOL.md). After that, SONIC's first rt/lowcmd must follow within one
20 ms tick, and SONIC must start from the patched standing start (SONIC_STANDING_START_RAMP_S=0.5), not the stock fold
ramp. If SONIC does not command within 0.1 s, the runner takes over again (base runner code, unchanged). The hand-over
itself was reached in Isaac with v8 (7 PASS of 7 valid trials); see "Isaac v8" below.

## Isaac v8 (2026-12-11 08:47-09:20): stands 10/10 from lying, hand-over 7/7 valid

Batch b4 (`run_isaac_batch.sh`, one Kit, 10 variants of the sitting-to-crouch transition, 1 trial each):
- x_f1 = feet closer (K1/K2 knee 2.88, ankle -0.6/-0.87): reached the crouch with the pelvis 5-25 deg FORWARD (v7: 45-50
  back) and rose to standing (0.75 m, tilt ~1 deg). (It then fell in the batch only because the batch harness has no
  controller while the deploy loads.)
- Did not reach the crouch: x_t1/x_t2 (torso forward first, hip -2.4, waist 0.45, longer keys), x_h1 (hands pushing
  in front), x_ft, x_fth (combinations with torso forward), x_r1/x_r2 (lean forward from sitting with the arms reaching
  forward, no hands-behind push), x_k1/x_k2 (knee hug then rock forward). All lay at 75-100 deg tilt at 20 s.
Real harness (`run_isaac_handover.sh`, unchanged handover_sim.py, real time, warm-up, gate, patched deploy, 10 s idle),
x_f1 from lying on the back, 2 x N=5 (ho_xf1, ho_xf1b):
- Stood (gate open, harness FinishedCheck) in 10/10, each after 22.1 s.
- Hand-over: 7 PASS (max tilt 7.5-10.6 deg, final 0.8-1.7 deg, pelvis 0.785-0.789 m, drift 0.62-0.72 m in the 10 s idle).
  ho_xf1 trial 1: fell 6.5 s after SONIC's start while standing still; the harness marks it INVALID (simulation ran at
  0.73 real time). ho_xf1 trials 3-4: the deploy crashed at start ("Address already in use", debug port 5557; another
  job held it), so no SONIC command.
- Caveat: the Isaac trials are not randomised; the 10 trials are nearly identical. They show that the plan transfers to a
  second simulator, not how robust it is there. The drift during SONIC's idle (0.6-0.7 m) is larger than from the
  crouch teleport (0.3-0.4 m).
- `traj/getup_v8.npz` has the same q_ref and gains as x_f1, plus retries (2) and the tilt envelope. Checked offline on the
  10 Isaac logs: the envelope keeps >= 19.6 deg margin and the retry condition is never met (pelvis x-axis z <= -0.34).
- Plots (viewed): `frames/isaac_b4.png`, `frames/isaac_ho_xf1.png`, `frames/isaac_ho_xf1_after.png`,
  `frames/isaac_ho_xf1b.png`, `frames/isaac_ho_xf1b_after.png`; MuJoCo nominal `frames/getup_v8_nominal.png`.
  Results `isaac/b4.json`, `isaac/ho_xf1.json`, `isaac/ho_xf1b.json`.

## v9 = v8 + retry threshold 0.0 (2026-12-11 10:00-11:22): promoted

`traj/getup_v9.npz` (no `getup.npz` alias exists), sha256 8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c.
Same rows and gains as v8; new npz field `retry_fwd_z = 0.0` (player_core.py now reads it; files without it keep 0.3,
so v8 behaves as before; runner tests 176 pass after the change). Reason: in Isaac the failed pushes lay curled with
pelvis x-axis z 0.28-0.29, just under 0.3; passes had -0.33..-0.47 in the retry rows.
- MuJoCo seeds 7+11: 184/200 (= v8; friction >= 0.6 142/143, < 0.6 42/57); trials with a retry 17 (v8 12); wrist speed
  > 0.9x 0/200. Runner check: loads, no problems (layout still pins v8: `run` refuses v9 until the pin is updated).
- Isaac (handover_rand.py, player plug-in, real time, gate, patched deploy, 10 s SONIC; run rand_v9):
  - the 5 failing rand_v8 conditions replayed: 4/5 now stand and hand over (each after 1 retry); 1:6 rolled past flat
    (tilt 127, x-axis z -0.8): correctly no retry, damped lying.
  - fresh 20 (seed 2, trial 0 friction 0.40): 18/20 PASS. The 2 failures (mu 0.40/+1.63 kg/PD 0.81; mu 1.13/+1.86 kg/
    PD 0.91) were still in their 2nd retry when the harness's 40 s get-up timeout ended them (the runner allows 75 s).
  - (v8 on seed 1: 15/20. Different seeds; the replayed conditions are the direct comparison.)
- UNDER THE RUNNER the retry cannot help yet: the runner's floor tilt limit (110 deg) damps a failed push at row ~545
  (failures peak 113-128 deg, passes 86-91 deg), before the retry rows 734-784. For v9's retry to act under the runner,
  the floor limit must allow ~130 deg until the retry window, or the runner must defer to the player there.

Forced abort at 20 s, near standing (rand_v9 trials 0-2, conditions of rand_v8 trials that stood, damping kp 0 kd 8):
3/3 the same: pelvis 0.68 m at the abort, straight down into a squat (0.30 m after 0.7 s, tilt 4 deg), then over
backwards onto the back (0.06 m, tilt 89-109 deg) within about 1.2 s. Pelvis down speed at most 0.84-0.89 m/s. The
head and back hit the floor from standing-squat height: on the robot a catch person/frame must be there in the rise.
(The runner never damps an upright robot by itself; this is the operator 'd' / e-stop case.)
Plots: frames/isaac_rand_v9.png (viewed below). Results isaac/rand_v9.json, `python3 dev/v9_summary.py`.

## Isaac with the ROBOT-SIDE RUNNER (2026-12-11 10:30-10:45, `run_isaac_runner.sh`, `handover_runner.py`): 8/10

`handover_runner.py` = handover_rand.py (same randomisation, real time, warm-up, patched deploy copy with the v3 patch)
in which `runner/getup_scripted.py` (ScriptedRunner on `runner/getup_runner.py`, imported unchanged from runner/) drives
rt/lowcmd: the runner's precheck, ramp, player, finished check, gate (deploy log config + gated mode + loaded lines,
<gate>.status), take-back logic and `sonic_start.py` ZMQ start sender (bound to the deploy's ZMQ port in place of the
harness's sender; the harness sends no start or planner messages). Adapter, in my folder only: `IsaacLink`, a lockstep
stand-in for the DDS link (50 Hz lowstate from the simulator, publish = the command the motors keep, foreign rt/lowcmd
= the deploy's commands). PD scale x0.8-1.2 applies to the runner's commanded gains. Trajectory getup_v8.npz
(sha256 d37309ee..., the layout's pinned file). Seed 3, N=10.

| result | n |
|---|---|
| runner DONE -> gate -> RELEASED -> FINISHED, SONIC holds 10 s (harness PASS) | **8/10** |
| push failed; runner fault plan_deviation "tilt 110 > 110 deg on the floor" (row 543) -> DAMP lying | 2/10 (torso +2.8 kg with PD x0.94-0.96) |
| stood but hand-over failed / take-back / timing invalid / deploy crash | 0 |

- Passes include friction 0.40-0.45 (x3), torso +2.97 kg (PD 0.99), +2.55 kg (PD 1.03).
- Every pass: done 24.5 s after the get-up start (2 s ramp + 22.5 s plan), gate -> SONIC's first rt/lowcmd 0.02-0.04 s
  (limit 0.08 s), 10 ZMQ start messages, RELEASED, FINISHED after 10 s; SONIC max tilt 3.7-7.9 deg, drift 0.56-0.69 m.
- The first attempt (run_v8, 10:23) used the runner code from before its 10:26 change; its reading of the deploy log
  kept only the last 4 KB of each read and missed the '[start-gate] loaded' line (robot stood, gate never opened). The
  10:26 runner (line-based parsing, v3 checks) opened the gate every time. Run killed and repeated as run_v8b.
- Floor tilt limit: in all 20+10 randomised v8 trials, every PASS peaked at 86-91 deg on the floor and every push
  failure at 113-128 deg (rows 547-615). The runner's 110 deg limit separates them, so the runner damps a failed push at
  row ~545, BEFORE the player's retry window (rows 734-784): with the runner, a retry can never run.
- Plots (viewed): `frames/isaac_run_v8b.png`, `frames/isaac_run_v8b_after.png`. Results `isaac/run_v8b.json` (per trial
  `runner`: phase, fault, events, ZMQ summary), runner logs `isaac/run_v8b_runner_k*.npz`.

## Isaac v8 randomised (2026-12-11 09:26-09:54, `run_isaac_rand.sh`, `handover_rand.py`): 15/20

`handover_rand.py` = a copy of handover_sim.py (original unchanged): real time, warm-up, gate, patched SONIC deploy,
10 s stand, plus per trial: friction 0.4-1.2 (one material, combine mode min, bound to all 91 colliders, robot and
scene; trial 0 forced to 0.4), torso mass -1..+3 kg (set through the articulation, read back), get-up PD gains x0.8-1.2
(commanded kp/kd scaled; SONIC's own gains not scaled), start yaw uniform, pitch +-0.1 rad, roll +-0.15 rad, start
joints +-0.15 rad (the MuJoCo randomiser's values). Each deploy gets a free debug port (`--zmq-out-port`, from 5671): no
port crash in 23 starts. Real time: rt_factor_stand 1.0 in every hand-over; rt_trial 1.01-1.03 except trial 0 (0.23,
the first trial after warm-up; the get-up runs in simulation time, so its physics is not affected).

| result | n | conditions |
|---|---|---|
| stood + hand-over PASS (10 s SONIC idle) | **15/20** | includes both friction 0.40 trials, torso +2.3 kg, PD x0.82 |
| push failed, fell back, player aborted lying -> damping | 5/20 | all had torso +0.8..+2.7 kg AND PD x0.89-0.94 |
| stood but hand-over failed | 0 | |
| invalid timing / deploy crash | 0 | |

- Hand-over: max tilt 4.7-10.7 deg, final 0.7-1.6 deg, pelvis 0.787-0.789 m, drift 0.62-0.90 m in the 10 s idle.
- In all 5 failures the retry did NOT fire: the robot lay curled with pelvis x-axis z 0.29, just under the retry
  threshold 0.3 (the same as v6 in Isaac). The tilt envelope then aborted (77-78 > 49 deg) -> damping on the floor.
- Plots (viewed): `frames/isaac_rand_v8.png`, `frames/isaac_rand_v8_after.png`. Result `isaac/rand_v8.json`, plug-in logs
  `isaac/rand_v8_k*.npz`, summary `python3 dev/rand_summary.py isaac/rand_v8.json 20`.
- Friction: applied by a USD material at run time; not checked by an independent slide test.

Forced aborts (same run, trials 20-22, randomised too; plug-in `SCRIPTED_FORCE_ABORT_LIST`: at the abort the player
switches to the runner's stop-table answer for a lying/rising robot, DAMP = kp 0, kd 8):
- Abort at 10.5 s (push, hands on the floor): pelvis dropped 0.18 -> 0.07 m, ended lying (tilt 108 deg), pelvis vertical
  speed at most 1.2 m/s. Low and safe in the simulator.
- Abort at 17.0 s (rise, pelvis at 0.42 m): the robot collapsed straight down into a squat (0.42 -> 0.19 m in about 0.5 s,
  tilt 1 deg), then tipped over slowly to 0.09 m, tilt 64 deg. Pelvis down speed at most 1.1 m/s.
- Abort at 20.0 s (near standing): NOT measured. In that trial (friction 0.40, torso +2.7 kg) the push had already
  failed and the robot lay on the floor at 20 s.
- Damping during the rise drops the robot from crouch height; on the robot the catch person must be ready there.

## Isaac Sim cross-check (handover/handover_sim.py, real SONIC deploy, patched copy, effort limits): v6/v7, 0/10 (history)

Settings for both runs: `run_isaac_handover.sh`, 3 cores, 15 GB. With 8 GB the job's cgroup ran out of memory and the
OOM killer stopped it during the deploy warm-up; that is what killed the three earlier attempts.

| run | condition | N | got up | hand-over |
|---|---|---|---|---|
| sc_isaac_v6_patch_m15 | back, nominal start, scene friction (concrete 0.7/0.6) | 5 | 0 | not reached |
| sc_isaac_v6_pads | same + friction 1.2 (combine max) bound to the 18 hand/wrist colliders | 5 | 0 | not reached |

Plots `frames/isaac_v6_patch_m15.png` and `frames/isaac_v6_pads.png` (looked at). All 10 trials are almost identical:
- the sit-up reaches tilt ~38 deg;
- at the push the pelvis does not lift (z 0.13 m against 0.22 m in MuJoCo), and the robot tips back to ~95 deg;
- it ends curled on its back (tilt 74-78 deg). The player aborts later in the rise ("tilt 78 > 49").

The retry did not fire: the pelvis x-axis z was 0.30 in the retry window, and the threshold is > 0.3.

Per-step plug-in log: `isaac/isaac_v6_pads_k*.npz`. MuJoCo carries the push on the wrists at their pitch end stop
(-1.58..-1.66 rad against the range ±1.61, target 0, 5 Nm saturated). In Isaac this load path is different and the push
fails. The hand pads made no visible difference. Note that the material was bound at runtime, and I did not verify
that PhysX applied it.

Diagnosis and the v7 change. Comparing the per-step log with MuJoCo: the joint limits match. In Isaac the wrists fold
FORWARD under body weight (+1.4 rad, hand knuckled under). In MuJoCo they fold BACK onto the end stop (-1.6, palm flat).
v7 therefore commands wrist pitch -1.3 while the hands are on the floor (4.5-11 s).

Isaac with the bias, 1 trial each (wb13 = v7, and wb13b = bias held to 13.3 s), back:
- the wrists stay palm-flat through the push, and the robot reaches the deep crouch on its feet (knees 2.88, tilt ~50)
  for the first time;
- then the body stalls at tilt 42-53 deg (MuJoCo: 5 deg, over the feet, by 13 s);
- as the arms swing forward, the hands drag and the wrists fold forward again;
- the robot falls back, one retry fires (the retry works here), and it aborts.
- Plug-in logs: `isaac/isaac_wb13_k0.npz` and `isaac/isaac_wb13b_k0.npz`. Not standing in Isaac: 0/12 trials in total.

Isaac-side rework (08:00-08:30, experiments.md sc-9). I ran 3 batches of plan variants in one Kit process each
(`run_isaac_batch.sh`, `isaac_fast.py` = non-real-time copy of the harness, 40 s per trial). There were 24 trials of
20 variants: K4 timing, hip pitch -2.4/-2.5, elbows/shoulders, a hand-lift key, combinations. **0 stood.** The best
variant (ic1: K4 elbow 2.5, shoulder 0.3, hip -2.4) reached tilt 31 deg during the transition, against 46 for v7.

The Isaac trace shows why. After the fast hip fold, the robot sits on its heels with knees fully bent (2.88), ankles at
their limit, and the pelvis tilted back ~45-50 deg. The plan needs ~25 deg forward there. MuJoCo bridges this with the
arm-swing momentum; in Isaac the hands drag on the floor and the robot falls back.

Teleport test: the robot is placed directly in v7's crouch (simulator only, plan row 774, pelvis pitch 0.44). From
there the crouch hold, the rise and the stand WORK in Isaac (harness FinishedCheck after 6.6 s). So the open Isaac
problem is only the sitting-to-crouch transition.

Hand-over from the crouch (ho_crouch_v7b, 08:25-08:45): the UNCHANGED handover_sim.py in real time, warm-up, gate on,
patched SONIC deploy, 10 s stand, N=5. Start: teleport into v7's crouch (row 774, pitch 0.44, retries off; simulator
only). Every trial rose and passed the gate (getup_s 6.6 s each). After SONIC's start message: **4/5 PASS** (max tilt
5.7-9.2 deg, final tilt 0.9-1.5 deg, pelvis 0.788 m, drift 0.28-0.41 m in the 10 s idle). Trial 0 FAIL "fell": 1.5 s
after the start the tilt swung to 30.7 deg (harness limit 20), then it recovered and stood (final tilt 1.2 deg, drift
0.66 m). In trial 0 the deploy had loaded at 4.3 s instead of ~25.7 s; the harness source already notes that trial 0
misbehaves under load. Plots: `frames/isaac_ho_crouch_v7b.png` (whole trial), `frames/isaac_ho_crouch_v7b_after.png`
(after SONIC's first command). Result: `isaac/ho_crouch_v7b.json`, plug-in logs `isaac/ho_crouch_v7b_k*.npz`.
This shows the rise, the gate and the hand-over work in Isaac. It does NOT show the get-up from lying: from lying,
Isaac stays at 0 stood (about 36 trials over all runs and batches).

Conclusion: **the floor phase (sit-up + push) does not transfer from MuJoCo to Isaac.** On the robot this phase is the
least trustworthy part of the plan. The rise, stand and hand-over work in Isaac when started from the crouch (4/5).
- Front start: not supported by the plan (back only).
- Stock-deploy "held until Init Done" fallback: not run. The get-up never finished, and handover_sim.py has no root
  hold for a real get-up.

## Known risks for the robot

- **The push needs hand friction.** In MuJoCo the hands slide at friction below ~1 and the robot falls back onto its
  seat or back. That fall is low-energy, from sitting height. Test on a rubber mat first.
- **Hands and wrists bear weight** in the sit-up and the push. Wrist pitch sits at its ±1.61 rad limit with its 5 Nm
  saturated for seconds. On the real robot that load is on the joint end stop.
- **The arm swing is fast**: shoulder about 5 rad/s. The wrist pitch spikes to about the motor speed limit when the hands
  leave the floor. The runner's joint_velocity fault (0.9 x limit) may trip and damp the robot while it sits.
- MuJoCo contact is not the real floor. Isaac: 0/10, the push fails (section above).
- The push bears weight on the wrist pitch END STOPS. On the robot that load goes into the joint hard stop.
