# G1 get-up policy (lying -> SONIC default standing pose)

Overnight work 2026-12-11. Simulation only; nothing has run on the robot. See STATUS.md for the measured results and
experiments.md (entries `su-*`) for every run.

## Policy interface (what a deploy must reproduce exactly)

* **Rate:** 50 Hz policy (dt 0.02 s). Motor PD runs on the motor drivers (sim: 200 Hz physics, PD every physics step).
* **Joints:** 29 body joints in hardware order (= SONIC deploy / MuJoCo order), `standup/robot_params.py: JOINTS`:
  L hip pitch, roll, yaw, knee, ankle pitch, roll; R same 6; waist yaw, roll, pitch; L shoulder pitch, roll, yaw,
  elbow, wrist roll, pitch, yaw; R same 7. Dex3 fingers are NOT driven by the policy (sim: soft PD to 0 = open,
  1 Nm cap); on the robot keep the hands open and soft.
* **Default pose q0** (SONIC `default_angles`, policy_parameters.hpp):
  legs (-0.312, 0, 0, 0.669, -0.363, 0) x2, waist (0, 0, 0), L arm (0.2, 0.2, 0, 0.6, 0, 0, 0), R arm (0.2, -0.2, 0, 0.6, 0, 0, 0).
  Measured: with soles flat this pose puts the pelvis at 0.757 m (not 0.78-0.80).
* **Action -> motor command** (every 20 ms):
  ```
  a      = clip(policy_output, -5, 5)
  target = target_prev + 0.4 * (q0 + 0.5 * a - target_prev)      # EMA smoothing; target_prev = measured q at start
  target = clip(target, joint_lower + 0.02, joint_upper - 0.02)   # URDF limits
  # from r9 on, additionally: hip yaw in [-0.6, 0.6], waist yaw [-0.5, 0.5], waist roll/pitch [-0.25, 0.25] (robot_params.TARGET_LIMITS)
  motor: kp, kd = SONIC kps/kds (robot_params.KP/KD), dq_target = 0, tau_ff = 0
  ```
  Torque limits used in sim: hip 88, knee 139, ankle 50, waist yaw 88, waist roll/pitch 50, arm 25, wrist pitch/yaw 5 Nm,
  plus a DC-motor torque-speed line (saturation 180/120/70/35/7 Nm, speed limit 20/32/37/37/22 rad/s by motor type).
* **Observation** (465 floats = 5 history frames x 93), TERM-MAJOR, each term's 5 frames oldest -> newest:
  ```
  [ ang_vel_body*0.25 (3) x5 | gravity_in_body (3) x5 | (q - q0) (29) x5 | dq*0.05 (29) x5 | last a (clipped) (29) x5 ]
  ```
  ang_vel = pelvis IMU angular velocity in the pelvis frame; gravity = unit gravity vector in the pelvis frame
  ((0,0,-1) upright, (-1,0,0) lying on the back). At the first step every history slot holds the first frame.
  The observation normaliser is inside the ONNX (input raw values as above).
* **Files:** `onnx/standup.onnx` (input `obs` [1,465], output `actions` [1,29]) and `onnx/standup.pt` (TorchScript).

## Status at hand-in (06:35, 2026-12-11): NOT READY FOR THE ROBOT

`onnx/standup.onnx` = run r7 (PROVISIONAL). It was trained WITHOUT the extra TARGET_LIMITS line above: to run it,
use only the URDF clip (mj_sim.py / eval: `STANDUP_NO_TARGET_LIMITS=1`).

| r7, supine start, no assist | Isaac (N=200, 14 s, DR + obs noise + pushes) | MuJoCo (N=20, 14 s, friction 0.5-1.1) |
|---|---|---|
| reaches standing (pelvis > 0.70 m, upright) | median 1.3 s | 20/20, median 1.17 s |
| standing continuously 10-14 s | 130/200 | 1/20 (7/20 upright at 14 s) |
| strict rule (still, legs within 0.15 rad of q0) | 0/200 | 0/20 |

r13 (`onnx/standup_r13.onnx`, same interface, URDF clip only) = r7 fine-tuned for the end stance: pelvis tilt median
1.0 deg in MuJoCo (r7 26.6), <2 deg over 60 s in Isaac, but legs still twisted (leg error 2.54 rad) and only 10/20
(r7 13/20) still standing at 14 s in MuJoCo; Isaac 60 s: 53/200 standing continuously 10-60 s. Gate 0 for both.
In the hand-over harness (--match-policy, back x3) r13 scored 0/3 (getup_timeout, ends lying), like r7.
Narrowing hip yaw to +-0.6 (r9-r12) removed the get-up skill every time (does not get up within 200-600 iterations).

Why not usable: (1) the final stance is twisted (right hip yaw ~ -2.4 rad, elbows/wrists far from q0), so SONIC
cannot take over; (2) the get-up is still fast and hard (torque peaks at the limit, median contact peak 785 N, max
3.4 kN in Isaac); (3) it falls again after standing in most MuJoCo runs. Front-lying (prone) was not trained.
The scripted get-up in ../scripted/ is the leading candidate.

## Hand-over to SONIC

Intended: the policy ends in q0 (the pose SONIC's INIT ramps to), standing still. NOT achieved by r7 (twisted
stance, see above). This switch was NOT simulated with the real deploy here.

## Reproduce

```
cd /var/lib/sim-cache/work/standup_overnight/policy
# train (Isaac Lab 3.0 PhysX, guarded):
CORES=2 MEM=15 TIMEOUT=... ./run_kit_retry.sh RUN train.py --num_envs 4096 --iters N --run RUN [--resume ckpt] [--assist A] [--prone P]
# evaluate in Isaac (no assist, DR + obs noise on):
./run_kit.sh ev eval_isaac.py --policy logs/rsl_rl/RUN/policy.pt --num_envs 200 --prone 0 --out logs/eval_RUN
# MuJoCo sim-to-sim (CPU) and frames:
MUJOCO_GL=egl /home/connor/isaacsim/python.sh mj_sim.py --policy onnx/standup.onnx --episodes 20 --frames frames/mj
MUJOCO_GL=egl /home/connor/isaacsim/python.sh mj_sim.py --replay logs/eval_RUN_traj.npy --frames frames/RUN
/home/connor/isaacsim/python.sh verify_onnx.py logs/rsl_rl/RUN/policy.pt logs/rsl_rl/RUN/policy.onnx
# export a run to onnx/standup.onnx (+ .pt, standup_meta.json), checks ONNX == TorchScript:
/home/connor/isaacsim/python.sh export_final.py logs/rsl_rl/RUN --tag NOTE
# interface check: dump Isaac obs/state, rebuild obs in MuJoCo, compare term by term (agrees to 1e-7):
./run_kit_retry.sh obsdump obs_dump.py --policy logs/r5_last.pt --seconds 6 --out logs/obsdump_r5.npz
/home/connor/isaacsim/python.sh obs_compare.py logs/obsdump_r5.npz
```
r7 lineage (all resume = previous checkpoint): r5 from scratch, full collision, assist 0.6 fading (891 iterations) ->
r6 + latency/CoM/armature/push randomisation (297) -> r7 + quasi-static penalties, `STANDUP_STAGE=2` (default),
assist 0.3 fading (396). Exact env/reward code at r7 time differs from the current files only by the later
additions pen_pose_up/rew_pose_wide (r8-r11), TARGET_LIMITS (r9-r11) and STANDUP_STAGE (r11).

## Long run (r14, started 2026-12-11 09:12, detached, keeps training after the hand-in)

From scratch, `long_run.sh` (launched with `setsid nohup ./long_run.sh > logs/long_run.txt &`):
- stage 1 `r14a` (guard job `su_r14a`, 2 cores, MEM 15, guard timeout 4 h): STANDUP_STAGE=1 (mild motion penalties),
  3500 iterations, assist 0.8 fading, 30 % prone starts, seed 14;
- stage 2 `r14b` (guard job `su_r14b`, 4 h): STANDUP_STAGE=2 (quasi-static penalties), 3000 iterations, resumed from
  r14a's last checkpoint, assist 0.2 fading.
- Both: narrowed target ranges from the start (hip yaw +-0.6, waist yaw +-0.5, waist roll/pitch +-0.25), end-pose and
  pelvis-tilt rewards from the start (pose_wide, pelvis_level, legs_default), full collision, 16 s episodes, pushes,
  latency/CoM/armature/mass/friction/gain randomisation. Checkpoints every 100 iterations: logs/rsl_rl/r14a/, r14b/.
- It NEVER writes onnx/standup.onnx.

Check progress:
```
cd /var/lib/sim-cache/work/standup_overnight/policy
cat logs/long_run.txt; cat logs/r14a.guard.txt logs/r14b.guard.txt 2>/dev/null | head
grep "chunk done" /var/lib/sim-cache/work/humanoid_arc_data/pipeline_test/runs/su_r14a.log | tail -3     # r14b likewise
grep -E "succ_ema|Episode_Reward/(height|pelvis_level|legs_default|pose_wide):|violent" \
  /var/lib/sim-cache/work/humanoid_arc_data/pipeline_test/runs/su_r14a.log | tail -6
```
Evaluate + export beside the deliverable (onnx/standup_r14a.onnx; MuJoCo end stance N=20 always, Isaac 60 s N=200 with
30 % prone only when the run is not training, or with ISAAC=1):
```
./auto_eval.sh r14a        # or r14b
cat logs/auto_r14a_i*_mujoco.txt | tail -1    # standing_last3s, tilt_median, leg_err_median, tilt_le3_and_leg_le0.15
```
Stop early: `touch logs/rsl_rl/r14a/STOP` (stage 2 is then not started) or `touch logs/rsl_rl/r14b/STOP`.
Hand-over harness on a candidate (narrowed ranges -> use the adapter):
```
cd ../handover; MEM=15 CORES=5 WAIT=3600 DEPLOY=/var/lib/sim-cache/work/standup_overnight/deploy_copy/gear_sonic_deploy \
GETUP_POLICY=/var/lib/sim-cache/work/standup_overnight/policy/onnx/standup_r14b.onnx ./run.sh su_hs_r14b handover_sim.py \
"--n 3 --pose back --getup /var/lib/sim-cache/work/standup_overnight/policy/getup_onnx_tl.py:make --getup-timeout 25 --stand 10 --match-policy"
```
Promote to onnx/standup.onnx only by hand (`export_final.py logs/rsl_rl/r14b --tag NOTE`) and only if it beats r7 on
end tilt and leg error.
