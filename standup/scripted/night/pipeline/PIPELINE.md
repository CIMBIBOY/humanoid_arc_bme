# Pipeline loop in Isaac Sim (2026-12-14)

get-up (scripted) -> live swap to the REAL SONIC deploy -> text command pick-and-place walk -> trip -> fall guard takes the motors
-> settle -> gated SONIC restarted -> next get-up. One Isaac process = one robot = one instance, several cycles per instance.

## Run
    cd /home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/pipeline
    ./run_instance.sh NAME IDX SEED CYCLES [pipeline_loop.py args]     # headless; output /media/satiadmin/data0/humanoid_arc_data/pipe_runs/NAME
    STREAM=35748 ./run_instance.sh ...                                 # same, plus WebRTC (SIGNAL_PORT = MEDIA_PORT = 35748)
    ./stop_instance.sh NAME                                            # kills exactly the PIDs of that instance
    python3 summarize.py /media/satiadmin/data0/humanoid_arc_data/pipe_runs/{A,B,...}     # pass counts over all cycles
Example (the one used for the statistics):
    ./run_instance.sh q1 0 51 3 --warmup-s 40 --first-pose back --back-plan v9 --teleport-fallback --front-teleport
IDX gives the private DDS domain (80+2*IDX) and SONIC debug ports (5700+30*IDX); use distinct IDX per concurrent instance (max 3 at once).
Fall-guard variants: `--fg-spec FILE` (ABSOLUTE path, the script runs from another cwd) and `--fg-cfg-json '{"rate_fast":1.0,"tilt_step":22}'` (merged over the spec's cfg).

## Files (all new, nothing else in the tree was edited)
- `pipeline_loop.py`  the loop (copy-and-extend of `scripted/handover_runner.py`: same IsaacLink/RunnerCtrl, same gate protocol)
- `run_instance.sh`, `stop_instance.sh`, `py.sh` (Isaac python launcher: numpy<2 overlay, this tree, sonic_env/env.sh), `summarize.py`
- SONIC build for this machine: `/media/satiadmin/data0/humanoid_arc_data/sonic_env/` (env.sh, patched deploy, TensorRT 10.9 engines)
- per run: `result.json` (scores, args, shortcuts), `result.kN.deploy.log`, `result_runner_kN.npz` (get-up runner log),
  `result_fallrec_kN.npy` (50 Hz walk+fall record: t, tilt, guard_fired, pelvis xyz, min z right hand links, min z left hand links, cup z, q[29], q_target[29])

## What is real
- SONIC deploy binary (`g1_deploy_onnx_ref`, standing-start patch v3, gate file, ZMQ planner), real DDS rt/lowstate / rt/lowcmd on a private
  loopback domain, PhysX 200 Hz, real time (rt factor 0.9-1.0 measured with 3 instances).
- Get-up: `runner/getup_scripted.py` ScriptedRunner (robot code, unchanged) with its gate, finished check, ZMQ start sender.
- Fall guard: `scripted/fall_guard.py` + a spec json, 50 Hz, input = lowstate only (q, dq, IMU quat, gyro) + SONIC's last q command.

## Sim-only shortcuts (also in the `shortcuts` key of every result.json)
See SHORTCUTS in pipeline_loop.py. In short: attach-based grasp (the cup is kinematic, welded to the right palm +10 cm; no finger physics, no arm reach),
regex grammar + ground-truth walker (planner messages over the runner's ZMQ socket), scratch tables/cup/trip bar added to the generated room,
command mux in the harness (read_cmd) + 3 ZMQ stop messages instead of a command relay, trip = bar in the route and, if the robot is still up 1.2 s
after the bar, a velocity step of the whole robot (push-dv 1.4-2.0 m/s), teleport onto the back when the landed pose has no plan or the get-ups fail
(`--teleport-fallback`, `--front-teleport`; front plan v3b does not get up in Isaac, a separate agent works on that), heading-frame calibration by turning on the spot,
deploy built against TensorRT 10.9 (robot has 10.7), CycloneDDS domain/loopback patch in the deploy copy (sim only).
`--stand-start` (fall-guard tuning without get-up) exists but does NOT work: SONIC cannot hold a robot that was placed standing (gantry-held) and released; unused.

## Metrics notes
- hand_floor_contact: any `*hand*`/`*wrist_yaw*` link touching a mesh under `/floors/` (contact reports, self-collision on). summarize.py splits Dex3 hand links vs wrist-only.
- object_floor_contact: cup centre below 7.5 cm (cup is carried kinematically, so this means the carrying palm reached the floor region).
- fg latency: from the last tilt < 12 deg sample before the pelvis first drops below 0.5 m to the guard's first output.
- head acceleration: finite difference of the velocity of a point 0.40 m above torso_link, 200 Hz (per-step, contact spikes) and filtered over 10/20/50 ms windows.

## How the guard pre-empts SONIC (harness) and what the real robot needs

Harness (`--preempt mux`, default). SONIC is the unmodified `g1_deploy_onnx_ref` child process; it writes `rt/lowcmd` over DDS (private loopback domain 80+2*IDX) and reads `rt/lowstate`.
The guard runs inside the sim control callback at 50 Hz on the same state SONIC sees (q, dq, quat, gyro) plus SONIC's last q command. When it fires:
1. the harness' `read_cmd` (the sim-side motor driver) stops returning SONIC's `rt/lowcmd` and returns the guard's LowCmd (q, kp, kd, optional Dex3 hand q) instead. SONIC keeps publishing; the sim ignores it. THIS MUX DOES NOT EXIST ON THE ROBOT.
2. three ZMQ `command` messages `start=0 stop=1 planner=1` are sent to the deploy (its keyboard "O" damping: the policy exits), so SONIC no longer fights for the motors.
3. about 0.6 s later a NEW deploy is spawned behind the start gate (`SONIC_START_GATE_FILE`); it loads while the robot lies, and after the get-up the gate file is touched, the ZMQ start + IDLE planner stream are sent and its first lowcmd ends the hand-over.

`--preempt dds-stop` (the robot-equivalent, no mux anywhere): at fire the harness SIGSTOPs the deploy (the process stops writing, its last lowcmd stays in DDS history but a fresh writer wins in a keep-last reader) and a SECOND DDS participant publishes the guard's commands on the same `rt/lowcmd` (and `rt/dex3/*/cmd`) topics, with a valid CRC. The sim's driver is the stock `DdsLink.read_cmd` (newest message). Later the stopped deploy is SIGKILLed (a stopped process ignores SIGTERM). This is the mechanism that must be reproduced on the robot.

Robot needs (blocker for the hardware test):
- a guard process on the Jetson (same host as the deploy, `rt/lowstate` at 500 Hz in, guard at 50 Hz, `rt/lowcmd` out at 50+ Hz with CRC, mode_pr/mode_machine as the deploy sets them). It needs SONIC's last q command: read it from `rt/lowcmd` (a reader on the same topic, filter on the deploy's writer) or from a patched deploy.
- one writer at a time. Options, safest first: (a) deploy is SIGSTOPped by the guard on fire (needs the guard to know the pid; cheap, verified in the sim: `pe1`), (b) deploy publishes to a private topic and a relay forwards one of the two (needs a deploy patch, not done), (c) ZMQ stop=1 only: the deploy damps (kp=0 style) for a few ticks, a window in which the robot falls without control: NOT acceptable unless the guard's first command lands inside it.
- the runner's `foreign_lowcmd` check (standup/runner/getup_runner.py `_on_cmd`) treats a writer with a different CRC as foreign and damps: the guard process must be allowed (or the check must be off) after the guard fires.
- limits: the guard's kp/kd must pass the same joint/temperature/torque gates as the runner; the Dex3 hand commands go on `rt/dex3/{left,right}/cmd`.
- re-start: gated SONIC after the next get-up, as in the loop (stop_sent, gate file, ZMQ start).
- safety layer around it (not in the sim): operator key to cut the guard, gantry or lowering rig for the first tests.

## Replay / tuning tools (sim, open loop on recorded falls)
- Every cycle with a fall saves `*_fallstate_k*.npz` (50 Hz: tilt, pelvis, root vel, q, dq, SONIC q command, kp, kd, hand/cup z, push, bar, friction).
- `--replay DIRS --variants-json F [--tune JSON] --replay-pre 0.5 --replay-post 1.5 --no-realtime --no-warmup`: restore the state a bit before the fire, replay SONIC's recorded commands, apply the same push/bar, run a guard variant, score the contacts (Dex3 hand links, wrist links, cup). About 1.2 s per event and variant.
- `dirbreak.py result.json VARIANT` breaks a replay down by direction; `summarize.py` gives the per-stage pass counts; `fg_offline.py` replays the detector only (numpy) for lead time and false alarms.
- Options added to the loop: `--stand-push` (+ `--push-dur`, `--push-ladder`, `--push-dir-set`, `--push-dir-spread`, `--no-cup`), `--back-plan i1 --back-fallback v9`, `--fg-cfg-json '{"tilt_step":15}'` (ts15 is the recommended default), `--preempt`.
- Absolute paths for `--fg-spec`.

## Stop gate (the robot design for the pre-emption) and cup mass
- `sonic_stop_gate.patch` (proposal, applied only to the sim deploy copy `sonic_env/gear_sonic_deploy`, rebuilt with `make g1_deploy_onnx_ref` in `sonic_env/build109`; backup of the previous binary `sonic_env/g1_deploy_onnx_ref.bin_prestopgate`): env `SONIC_STOP_GATE_FILE`; when the file is touched the command writer publishes nothing more (rt/lowcmd and Dex3), latched, no resume. One stat() per 500 Hz tick. Unset = unchanged behaviour.
- `--preempt stop-gate`: at fire the harness touches the file and in the same control tick the guard publishes on rt/lowcmd (+ rt/dex3/*/cmd) through a second DDS participant. The gap is measured from DDS arrival timestamps at the sim side (a listener on rt/lowcmd; the guard's messages carry `reserve[0]=1`): result.json cycle key `stop_gate` = touch_to_last_sonic_ms, gap_last_sonic_to_first_guard_ms (time with no new command), touch_to_first_guard_ms, sonic_msgs_after_first_guard.
- `--cup-mass 0.3`: the cup becomes a dynamic body of 0.3 kg held to the right palm by a fixed joint (collisions with the hand off), so it loads the arm; released on table B at the end of the cycle. 0 = the old kinematic attachment.

## Scene fixes found 2026-12-14 (all numbers recorded before these are "no arm colliders, 10 cm slab")
- The house floor is a 10 cm slab; hands/elbows were buried in it (elbow origin at -0.097 m, hand links -0.04..-0.066, finger origin -0.465 m right after the lying spawn). Now: `--floor-thick 1.0` (default), `--arm-colliders 1` (default; `standup/scripted/night/isaac_common/colliders.py`, 22 links, self-collisions on) and the lying spawn lifts the robot high and lowers it until the lowest link origin is 4 cm above the floor (same idea as the get-up harness' `lift_clear`). First cycles with these: arm-chain min z >= +0.01 in the fall.
- PhysX reports no robot-robot contact pairs in this setup, so `hand_hand_contact_n` / `hand_body_contact_n` are UNVERIFIED. Use the geometric ones: per-cycle `link_min_z_origin[phase].hand_hand_min_dist` (min distance between left and right Dex3 link origins, touching ~ < 0.04 m) and `hand_body_min_dist` (min distance of a Dex3 link origin to pelvis/torso/hip link origins, at the body < ~0.10 m); replay events carry `dhh_min`, `dhb_min` and the tally `geo_hands_apart(>0.04)`, `geo_hands_off_body(>0.10)`. These are origin distances, not surface distances.
- The DDS gap tap is a polling thread (a listener callback deadlocked the process once, cp1 2026-12-14 13:25).
