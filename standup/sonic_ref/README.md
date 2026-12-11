# SONIC tracking a get-up reference (getup_v8 as a SONIC reference motion)

Question: can GR00T SONIC's own tracking policy get the G1 up from lying on its back when it is given a get-up
REFERENCE MOTION (the way NVIDIA's README "Getting Up" demo plays a get-up clip to the policy)?

RESULTS (Isaac physics, real deploy, simulation only): YES, partly. SONIC's release policy, given this get-up clip
(]` then `T`), follows it from lying on the back to standing in **10 of 17 valid trials** (gr_AB 5/8, gr_AB2 5/9).
When Enter (planner IDLE) is pressed during the clip's standing lead-out, the robot keeps standing under SONIC:
**5/5 still standing 10 s later** (gr_AB2). The other 7 trials end on the floor: 2 never sit up, 5 sit up and then fail
in the push to the crouch. Details and caveats in "Results" below.

## What is here

| file | what |
|---|---|
| `make_ref.py` | getup_v8 -> SONIC reference folder; `--check-squat` = convention check against the deploy's squat example |
| `squat_convention_check.json` | output of that check |
| `motions/getup_v8_ref/` | the reference (deploy CSV format + metadata.txt + info.txt; `_rollout.npz` = the source rollout) |
| `motion_sets/getup_v8/` | a folder holding only that motion (what the deploy is pointed at) |
| `getup_ref_sim.py` | Isaac harness (new; based on humanoid_arc_bme/scripts/isaac/ref_sim.py, which is unchanged) |
| `run.sh` | guarded launcher (one Kit, CORES 4, MEM 15) |
| `analyze.py`, `plot_ref.py` | summaries, plots, frame sheets (MuJoCo kinematic replay of the Isaac log) |
| `results/`, `plots/`, `logs/` | outputs |

## The SONIC reference format (gear_sonic_deploy, read from the code)

- Reader: `src/g1/g1_deploy_onnx_ref/include/motion_data_reader.hpp`. The deploy's motion argument is a folder of motion
  folders. Each motion folder: `joint_pos.csv` (T x 29), `joint_vel.csv`, `body_pos.csv` (T x 14*3), `body_quat.csv`
  (T x 14*4, wxyz), optional `body_lin_vel.csv`, `body_ang_vel.csv`, and `metadata.txt` whose line after
  "Body part indexes:" gives the 14 IsaacLab body indexes `[0 4 10 18 5 11 19 9 16 22 28 17 23 29]`. CSVs have one
  header row. 50 Hz.
- Conventions, CHECKED numerically (`make_ref.py --check-squat`): joint_pos = ABSOLUTE joint angles in IsaacLab order
  (`policy_parameters.hpp` `mujoco_to_isaaclab[isaac_i]` = hardware index); body_pos/body_quat = MuJoCo world poses
  (xpos, xquat) of pelvis, L/R hip_roll, knee, ankle_roll links, torso, L/R shoulder_roll, elbow, wrist_yaw links.
  MuJoCo FK of the squat clip's joint_pos with its own root pose reproduces its body_pos within 0.0001 m and body_quat
  within 0.15 deg over all 424 frames; joint_vel = forward difference (q[t+1]-q[t])*50 (max error 5e-5).
- What the policy actually uses (`policy/release/observation_config.yaml`, encoder mode "g1"): 10 future frames
  (step 5 = 0.1 s, i.e. 1 s look-ahead) of joint_pos, joint_vel and the root ("anchor") orientation relative to the
  robot's pelvis IMU orientation. The root orientation is heading-aligned: at the start the reference's yaw is replaced
  by the robot's yaw (`calc_heading_quat` = normalised (w,0,0,z)), roll/pitch are kept. Root height and body positions
  are not in mode g1's required-observation list (root z is enabled in the config; I did not check how the mode masks it).
- Playback (keyboard input, `include/input_interface/keyboard_handler.hpp`): after the deploy's 3 s INIT ramp to the
  default pose ("Init Done"), `]` starts control with the current motion paused at frame 0 (the policy tracks frame 0),
  `T` plays to the end, after the end the last frame is held, `Enter` toggles the planner (IDLE stand). Our harness
  types the keys into a pty (`HAB_SONIC_INPUT=keyboard`, `HAB_SONIC_MOTION=<folder>`, isaac/sonic.py).
- Alternative: ZMQ `pose` topic (`include/input_interface/zmq_manager.hpp`, STREAMED_MOTION mode) carries the same
  per-frame joint_pos / joint_vel / body_quat and feeds the same encoder inputs, so a streamed clip gives the policy the
  same observations as the file. Not run here.
- NVIDIA's README "Getting Up" demo is `media/teleop_getup.gif`: a get-up done by a person through whole-body teleop
  (streamed motion), not a file clip.
- IMPORTANT for get-up clips: when a FILE clip finishes, the deploy sets play=false and RESETS to frame 0
  (`g1_deploy_onnx_ref.cpp` ~3449-3463, "Reset to frame 0."). For a get-up, frame 0 is lying, so the policy then pulls
  the standing robot back down to the floor. Switch to the planner (Enter) or another motion BEFORE the clip ends.

## How the clip was made

`getup_v8.npz` holds only 50 Hz joint TARGETS, no root pose. So the reference is the nominal MuJoCo rollout of
getup_v8 through the real player (scripted/gsim.py model = GR00T g1_29dof_with_hand.xml, self-collision on, no
randomisation, yaw 0): measured root pose and joint angles every 20 ms, then FK for the 14 bodies. 1 s lead-in (first,
lying frame repeated), the 22.5 s get-up, 3 s lead-out (the player's balance hold at the SONIC default pose).
1325 frames = 26.5 s. Reference pelvis: 0.06 m lying -> 0.756 m standing, tilt 90 -> 1.6 deg
(`plots/ref_getup_v8.png`, `plots/ref_getup_v8_frames.png`).

## Earlier status note (gr_A, superseded)

gr_A trial 0 is INVALID. The simulation ran at 0.06x real time (two other Kit jobs were running) and the deploy
stopped itself 2.5 s after `]` ("Lost LowState data connection from robot!"; LowState age up to 290 ms, limit 500 ms
of silence). This was before `T`, so nothing was played. The harness then moves on to the next trial. Check
`deploy_exited` events and `boot.rtf` in results/gr_A.json before using any trial. If they repeat, rerun gr_A when the
machine is free (guard status shows no other Kit job).

## Results

### gr_AB (2026-12-11 11:23-11:35): N=10 in one Kit, hold modes alternating, Enter 2 s AFTER the clip end
`results/gr_AB.json`, `results/gr_AB_summary.json`, `plots/gr_AB.png`, frames `plots/gr_AB_t5_frames.png` (stands),
`plots/gr_AB_t3_frames.png` (stays down). I looked at all of these.
- Invalid: trials 0 and 1. The deploy stopped itself ("Lost LowState data connection") at 0.05 s and 8.55 s after `]`.
  The simulation stalled (step gaps up to 10.15 s). The guard paused the job 3 times on load1 > 28, and the first
  deploy start in a Kit process runs the simulation slowly (known from handover_sim.py).
- Valid 8 (4 per hold mode): **standing at the clip end (pelvis >= 0.70 m, tilt < 15 deg): 5/8**. after_start 2/4,
  init_done 3/4. The hold mode made no visible difference: the 5 successes are near-identical runs.
  - The 5 successes: pelvis 0.757-0.766 m, tilt 0.7-1.6 deg at the clip end (reference 0.756 m, 1.6 deg).
    Median joint RMS error vs the reference during the clip 0.188-0.199 rad (legs 0.24-0.25). At the reference's
    rise (clip 20 s): z 0.63 vs 0.59 m and RMS error 0.12 rad. The robot did the get-up in the same way as the
    reference (sit-up on the elbows/hands, push, crouch, rise). It ran a bit AHEAD in the push/crouch: at clip 15 s,
    z 0.43 vs 0.22 m.
  - The 3 failures (trials 2, 3, 6): z max 0.12-0.18 m, RMS error 0.63-0.73 rad. Trials 2 and 3 never sat up: they lay
    with the arms up, then rolled partly to one side, tilt 50-70 deg. Trial 6 sat up like the successes (tilt 38 deg
    at clip 8 s) and then fell back in the push. Trials 2 and 3 were the first valid trials after the Kit/deploy
    start; trials 2 and 3 have identical numbers. I cannot prove they were slowed by the start-up load, so they are
    counted as failures.
  - **After the clip: 0/8 still standing.** All 5 standing robots fell back onto their backs AT the clip end (26.5 s),
    before the Enter key (28.5 s). Cause: the deploy resets a finished clip to frame 0 (= lying, see above), so this
    is our protocol, not a balance failure. Fix: Enter during the clip's 3 s standing lead-out (gr_AB2).

### gr_AB2 (2026-12-11 11:36-11:50): same, plus a 90 s deploy warm-up, Enter 1.5 s BEFORE the clip end
`results/gr_AB2.json`, `results/gr_AB2_summary.json`, `plots/gr_AB2.png`, frames `plots/gr_AB2_t3_frames.png` (stands,
then idles), `plots/gr_AB2_t4_frames.png` (fails in the push). I looked at all of these.
- Invalid: trial 0. The deploy stopped itself 0.05 s after `]` (simulation stall, guard paused 3x on load1 > 28).
- Valid 9: **standing at the clip end 5/9** (after_start 2/4, init_done 3/5): pelvis 0.784-0.789 m, tilt 0.6-1.7 deg,
  median joint RMS error 0.214-0.224 rad.
- **Idle after the clip: 5/5 of those still standing 10 s after Enter**: pelvis min 0.763-0.767 m during idle, final
  0.783-0.789 m, tilt 0.8-1.8 deg. No fall when SONIC's planner takes over.
- Failures (trials 1, 2, 4, 5): trial 1 never sits up (tilt 77 deg at clip 8 s; reference 31). Trials 2, 4 and 5 sit up
  like the successes (tilt 41-43 deg at 8 s), then fail in the push: they end up sitting on the buttocks (z 0.15 m) and
  fall back or sideways (z max 0.29-0.34 m). The successes pop up to the crouch at clip ~14 s (z 0.45 m), ahead of the
  reference (0.20 m).
- The same trial index (same start yaw) stood in one run and failed in the other (gr_AB trials 4 and 5 stood, gr_AB2
  trials 4 and 5 failed). So the outcome is not set by the start yaw. It looks like a near-50/50 split at the push.
  The successes are near-identical runs, and so are the failures of each kind.

### Summary over both runs (17 valid trials)
| | n | stood at clip end | stood 10 s after Enter (idle) |
|---|---|---|---|
| hold until 1.5 s after `]` (after_start) | 8 | 4 | 2/2 (gr_AB2 only) |
| hold released at Init Done (init_done) | 9 | 6 | 3/3 (gr_AB2 only) |
| all | 17 | **10 (59 %)** | **5/5** |
The hold mode makes no clear difference at this N.

### What it means
- SONIC does not need get-up-specific code: given a physically consistent get-up clip, its tracker reproduces
  the sit-up, the push and the rise on this simulated robot, and then hands over to its own planner without falling.
- It is not reliable: 59 % here, with a deterministic simulation start (only yaw ±0.3 rad varied; no friction, mass
  or gain randomisation). The scripted player that made the clip stands 15/20 randomised and 10/10 nominal in Isaac.
  The weak point is the push (hands behind the buttocks, swing over the feet). SONIC tracks joint angles with its
  own gains and its own balance strategy, and loses the reference's timing there (it runs ahead to 0.45 m while
  the reference is at 0.20 m).
- Not tested: friction / mass randomisation, front or side lying, the ZMQ `pose` stream, the real robot.

### What would make it better (not measured)
- Clips SONIC was trained on, or fine-tuning on get-up clips. Bones-SEED is gated, and I did not try other public
  get-up motion data.
- A clip closer to what SONIC does: record SONIC's own successful runs (e.g. gr_AB2 trial 3) as the reference, or slow
  down the push section.
- Switch out before the clip ends (Enter) every time, as in gr_AB2.

## Reproduce
```
cd /var/lib/sim-cache/work/standup_overnight/sonic_ref
P=/home/connor/isaacsim/python.sh
GSIM_SELFCOL=1 $P make_ref.py --check-squat                                   # format check (squat_convention_check.json)
GSIM_SELFCOL=1 $P make_ref.py --out motions/getup_v8_ref                      # build the clip (1.5 s, deterministic)
$P plot_ref.py motions/getup_v8_ref plots/ref_getup_v8.png
# Isaac (guarded, one Kit, CORES 4 MEM 15; caps Kit/BLAS threads at 2):
./run.sh gr_AB2 "--motion $PWD/motion_sets/getup_v8 --trials 10 --hold-mode both --warmup 90 --idle-after -1.5 --idle-secs 10"
MUJOCO_GL=egl $P analyze.py results/gr_AB2.json motions/getup_v8_ref --frames 3
```
Harness log: $ARC_DATA_DIR/pipeline_test/runs/NAME.log (TRIAL_DONE lines). A trial where the deploy stops itself
("Lost LowState", simulation stall) is INVALID. analyze.py marks it so.
