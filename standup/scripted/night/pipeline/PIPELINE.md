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
