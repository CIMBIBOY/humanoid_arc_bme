# Real G1 get-up tests, evening 2026-12-14 to 00:20 2026-12-15 (old/normal hands)

Runner logs `getup_run_*.npz` (runner/getup_runner.py format). SONIC logs `sonic_*.log` are named after the run they belong to.
Runs before midnight are in ../2026-12-14/.

## Versions after this session
| item | version | real result | notes |
|---|---|---|---|
| back get-up | **getup_back_i2w** (layout_scripted_g1_back_i2w.yaml) | 3/3 stood from flat | waist held at +0.20 rad in the squat lift, hips do the trunk-back move; no hover |
| face-down get-up | **getup_front_f3w** (layout_scripted_g1_front_f3w.yaml, `supine_gate: true`) | 2/2 stood | f3 roll (right side, ~12 s) + i2w rows; runner must be getup_scripted.py with the supine gate (this commit) |
| SONIC hand-over | **v4 hold+shadow+fade** (now deploy/sonic_patches/sonic_handover_v4.patch, opt-in `SONIC_HANDOVER_HOLD=1`) | 1/1 clean | built on the Jetson only in ~/GR00T-WholeBodyControl/gear_sonic_deploy_v4; the original deploy is unchanged |
| NOT for Dex3 | all of the above | | the sit-up/tuck still load the palms (Isaac: 300-700 N) |

Superseded: i2 (needs a propped start: hover cancels the hip drive from flat), i2s (did not sit up from flat), i2t (2 of 3 fell forward: waist pitch saturated at 50 Nm in the lift), i2u/i2v (Isaac-only guesses, never run), f3 (hover inside).

## Runs
| run | plan | swap | start tilt | result | sit-up pitch gyro | lift max pitch | lift waist tau | lift hip tau L/R | rise roll p2p | swap: pitch p2p / pitch gyro / roll gyro |
|---|---|---|---|---|---|---|---|---|---|---|
| 14 19:57 | i2 (propped) | v3 | 76 | stood | 2.6 | 23.9 | 38 | 24/26 | 1.2 | 7.8 / 1.32 / 0.58 |
| 14 22:49 | i2s | v3 | 91 | no sit-up (hover), stopped | 2.7 | - | - | - | - | - |
| 14 22:55 | i2t | v3 | 90 | stood | 2.5 | 22.4 | 38 | 29/33 | 1.3 | 5.7 / 1.03 / 0.71 |
| 14 23:02 | i2t | v3 | 88 | FELL FORWARD (plan_deviation) | 5.2 | 26.4 | **50** | 27/**80** | - | - |
| 14 23:07 | i2t | v3 | 80 | FELL FORWARD (plan_deviation) | 5.1 | 64.6 | **50** | **76**/29 | - | - |
| 14 23:59 | i2w | none | 85 | stood | 5.2 | 18.3 | 39 | 23/24 | 1.6 | - |
| 15 00:01 | i2w | v3 | 91 | stood ("wiggled") | 3.7 | 9.9 | 32 | 28/25 | **12.8** | 5.9 / 0.91 / 0.50 |
| 15 00:03 | i2w | v3 | 95 | stood | 2.5 | 14.8 | 36 | 28/32 | 1.9 | 7.3 / 1.39 / 0.53 |
| 15 00:06 | f3w (prone) | none | 94 | stood | 5.0 | 12.8 | 34 | 24/25 | 1.6 | - |
| 15 00:15 | f3w (prone) | **v4** | 110 | stood | 5.0 | 13.7 | 34 | 24/25 | 1.5 | **3.8 / 0.25 / 0.14** |

Units: degrees, rad/s, Nm. Lift = 9-12 s after the back rows start (front plans: +34.02 s). Swap = first 3 s after RELEASED.

## Forward fall (i2t), cause
In the lift from the deep squat the plan swings waist pitch from +0.20 to -0.2 rad. The real waist could not follow in any run;
in the two falls it stayed at +0.30 with its torque at the 50 Nm limit, the trunk stayed ~25 deg forward, one hip stalled at 76-80 Nm,
the same-side arm was pushed out, the lift went forward and the pace torque retry rewound toward the squat (hip flexion, trunk further
forward). Isaac never reproduced it (same effort limits; the sim squat is not loaded like the real one). i2w keeps the waist at +0.20
there and lets the hips extend instead: lift waist tau 32-39 Nm, hips 23-32 Nm in all 5 later runs, including two violent sit-ups (5 rad/s).

## Open
- 00:01 rise wobble: roll +-5 deg at 13.5-15.5 s, hip roll uneven (L 0.10 / R -0.04); 1 of 5 i2w-family runs. Cause unknown.
- Every swap logs "HOLD_FOR_SONIC (NO rt/lowcmd from SONIC within the silence limit)" at +60 ms and RELEASED at +120 ms, but `sent` is 0
  after the gate and foreign rt/lowcmd arrive from the first tick: the runner did not publish again (one writer); the silence check looks wrong.
- v4: the fail-closed path (stale or out-of-range capture -> exit 3) was not tested in sim or on the robot. Only 1 real run.
- Isaac does not reproduce the real squat lift loads; sim results for the lift are not evidence.
- Dex3: none of the plans is safe for Dex3 hands.
