# Behaviour supervisor: runbook

Contract: docs/behaviour_chain.md. Code: humanoid_arc_bme/behaviour/. Config: config/behaviour.yaml.
Status: CPU-tested and run in Isaac (full chain over DDS with the patched sim deploy). NOT run on the robot yet.
Isaac (2026-12-14, `standup/sim/run_instance.sh` with sup_chain.py, run sup_chain_r3): 3 back get-ups, 2 pushes (1.4 m/s), 2 guard fires, 0 writer
overlaps, 0 SONIC commands after a stop gate. The run passed the sim-only `--overrun-factor 4` (busy shared PC; two earlier runs faulted
`overrun_period` at the pinned 2.0), but its worst loop period was 43 ms, which the pinned layout also accepts. That run predates the
audit fixes (2026-12-15); see the end of this file for the rerun.

## Build once (separate deploy copy; only with the go of the robot owner)

Never patch or build in the original `~/GR00T-WholeBodyControl/gear_sonic_deploy`. Make a copy and patch that:

    cd ~/GR00T-WholeBodyControl && cp -a gear_sonic_deploy gear_sonic_deploy_chain && cd gear_sonic_deploy_chain
    F=src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp        # every patch touches only this file
    patch $F < <repo>/deploy/sonic_patches/sonic_standing_start_v3.patch   # 1. start gate + standing start v3 ('[start-gate]')
    patch $F < <repo>/deploy/sonic_patches/sonic_handover_v4.patch         # 2. hand-over v4, SONIC_HANDOVER_HOLD=1 ('[handover]')
    patch $F < <repo>/deploy/sonic_patches/sonic_stop_gate.patch           # 3. stop gate, SONIC_STOP_GATE_FILE ('[stop-gate]')
    source scripts/setup_env.sh && just build

If the copy already has patch 1 (the robot tree has v3 today), `patch` reports it as applied: answer no, go on with 2 and 3.
Each patch is opt-in by env: unset, the binary behaves as before. Checked on the PC (patch applies with offsets and fuzz 2): from the source reconstructed out of the sim
build, the order 1-2-3 and the order 1-3-2 give the same file, identical to the sim build's source. Not checked against the robot's tree.

Then, without the robot moving: `python -m humanoid_arc_bme.behaviour check --iface <if>` must print `OK: the chain may run`
(markers in the binary, plan pins, fall-guard spec). The supervisor refuses to start a get-up otherwise.

Library path of the deploy: what `scripts/setup_env.sh` exports (TensorRT lib, /usr/lib/aarch64-linux-gnu/nvidia, CUDA lib64).
Put it into `sonic.ld_library_path` once:
`bash -c 'source scripts/setup_env.sh >/dev/null 2>&1; echo $LD_LIBRARY_PATH'`, or start the supervisor from a shell that sourced it.

## Once per boot

    sudo jetson_clocks          # the max-performance step deploy.sh did on every start (the supervisor never runs sudo)

## Start order

1. Robot lying on the floor, area clear, e-stop / remote in hand. Vendor motion mode is released by the supervisor at the first
   confirmed get-up (`vendor_mode_check: true`).
2. No SONIC deploy running (the supervisor refuses otherwise: it starts its own, from the copy, behind its gates).
3. Supervisor: `python -m humanoid_arc_bme.behaviour run --iface <if>` (python with unitree_sdk2py, numpy, pyyaml, pyzmq, as the
   get-up runner). Its state goes STOPPED -> LYING once rt/lowstate shows a robot lying still. Nothing is sent.
4. Runtime with `groot.sonic_input_endpoint: tcp://127.0.0.1:5572` in robot_runtime.yaml (it connects to the gateway instead of binding
   5556) and `behaviour: {}` in the autonomy config (grab / walk sub-mode reports; the endpoint defaults to `control_endpoint` of
   config/behaviour.yaml, which the operator page's /api/behaviour/* proxy reads too; `G1_BEHAVIOUR_ENDPOINT` overrides both, loopback only).
5. Operator: Get up (UI, "area is clear" confirm) = `{"op":"getup","confirm_clear":true}` on 5571. The deploy loads behind its start gate
   (tens of seconds, nothing sent), then the plan, hand-over, SONIC. Walk / grab as before; the fall guard is armed throughout.
6. After a fall: FALL_REFLEX, DAMP, SETTLE (pose shown). Supine / prone: Get up again. Side / other: roll the robot, then Get up.

Stop: SONIC holds (POLICY_HOLD: runtime not forwarded, IDLE planner stream); Resume forwards again. Damp: stop gate + damping (an
upright robot drops). Ctrl-C / SIGTERM on the supervisor = operator stop, never an exit while we or SONIC write: with SONIC holding a
standing robot it stays in POLICY_HOLD. To end the supervisor: support the robot (gantry / hands), Damp, wait for SETTLE; it then exits
and terminates the deploy. Only `{"op":"release","confirm_unsupervised":true}` (token, API) exits with SONIC still balancing, unsupervised
and without a fall guard (logged as a fault). SIGHUP (closed terminal / ssh) is ignored: run it in tmux. One supervisor per host
(`/tmp/g1_behaviour.lock`, mode 0666 so root and the operator share it; Isaac: one per DDS domain); refused while its ports (SONIC input
5556, gateway 5572, control 5571) are taken. A fault while SONIC holds the robot leaves the supervisor in FAULT, still guarding:
support the robot and Damp (or release). A fatal fault (the runner's give-up tick counts) ends the loop with the
runner's last words: lying = 1 s damping; upright = the last command frozen until 2 s of failure, then 1 s damping (it drops).
No rt/lowstate during the fall reflex: the reflex command stays frozen, and after 2 s without lowstate (the runner's
`stale_hold_max_s`) the robot is damped: its state is unknown, the same rule as the runner's ESTOP_HOLD.
`getup_layout_overrides` and `sonic.exclusive_host: false` are refused without `sim_loopback`.

Stopping a deploy nobody supervises (after `release`, or after the supervisor died): support the robot first, then

    python -m humanoid_arc_bme.behaviour sonic-stop            # binds SONIC's input port 5556, sends the deploy's own stop (= its 'O':
                                                                # damping, a standing robot drops) 20 x over 1 s
    python -m humanoid_arc_bme.behaviour sonic-stop --kill     # the same, then SIGTERM the deploy, SIGKILL after 2 s: the last resort
                                                                # (the motors keep the last command they got, damping if the stop arrived)

Both are refused (exit 2, nothing sent or killed) while a supervisor holds the host lock: use its Damp. --kill targets only the pid
the supervisor recorded when it spawned the deploy (`/tmp/g1_behaviour.deploy_pid`, removed when that deploy exits) or an explicit
`--pid N`, and only if it is a g1_deploy process of the calling user; never "whatever g1_deploy runs on the host".

## A stalled supervisor (no log line, no answer on the control socket)

A blocked C call that holds the GIL stops every Python thread, signal handlers included: SIGTERM does nothing, the control socket is
silent, only SIGKILL ends it. The loop therefore arms faulthandler (`behaviour/stall.py`), which runs on its own C thread:

- a tick that does not return within 0.5 s writes the stacks of ALL threads to `<run dir>/stall.log`, and again every 0.5 s while it
  lasts (the timer is re-armed by the loop every 0.1 s);
- `kill -USR1 <pid>` writes the same dump on demand, also on a deadlocked process (the pid is in `<run dir>/pid`; the Isaac harness
  sends it before it SIGKILLs a supervisor that did not end);
- `summary.json` has `publish: {max_s, slow}` (Writes slower than 20 ms) and the events log reports a publish slower than 50 ms once.

Read the dump from the bottom: the main thread's last Python frame says which call blocked. Cause found with this method
(2026-12-15, `e2e_fall_fwd3`): the first reflex write deadlocked against a SONIC rt/lowcmd sample being delivered to the supervisor's
own listener reader (GIL held in `ddspy_write`, the reader's listener waiting for the GIL). Fixed by reading rt/lowcmd with QoS
IgnoreLocal.Process (`getup_runner.make_foreign_reader`); `tests/behaviour/test_stall_and_dds.py` reproduces it with real CycloneDDS
(`ARC_DDS_CANARY=1` also runs the stock reader that hangs). Never add a DDS listener reader on a topic this process writes.

## Known limits

- Rogue-SONIC detection after a stop gate counts rt/lowcmd ARRIVALS (receive time; the LowCmd sample carries no send time on this
  link). A burst of 3 or more delayed DDS deliveries of messages SONIC sent BEFORE the touch, all arriving more than 0.1 s after it,
  is indistinguishable from a deploy ignoring its gate: the supervisor then goes silent, SIGKILLs the deploy and resumes the reflex
  after 60 ms of quiet, i.e. the reflex pauses for at least ~60-100 ms. Not seen in Isaac (0 SONIC messages after any stop gate).
- A failing non-command part (observation, gateway, process poll) never sends a command; observation lost while we write = the
  reflex / hold freezes its last command (the runner has its own stale check) until the part recovers or the operator damps.

## Open before the robot

- Runtime deploy-identity check: every fall starts a NEW deploy process; the runtime's check needs its confirm_deploy_restarted.
- Robot log 2026-12-15: HOLD_FOR_SONIC at +60 ms with `sent 0` at every swap; re-check with v4 before trusting the hand-over.
- Dex3 hands: the supervisor does not command them (the guard's hand curl is off in the spec).

## Isaac full chain (PC, sim deploy)

    export ISAACLAB_DIR=/path/to/IsaacLab            # Isaac Sim 5.1; py.sh runs `isaaclab.sh -p`
    export ARC_DATA_DIR=/path/to/data                # outputs go to $ARC_DATA_DIR/pipe_runs/NAME (or set PIPE_OUT)
    export SCENE=/path/to/worldgen/scene             # default $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house-001124
    export DEPLOY=/path/to/patched/sim/deploy LDP=<its LD_LIBRARY_PATH>   # the three patches, built for x86
    standup/sim/run_instance.sh NAME IDX SEED CYCLES [--overrun-factor 4]  # IDX 0..9: private DDS domain and ports
    standup/sim/stop_instance.sh NAME                                      # stop it (explicit pids)

The harness (`sup_chain.py`) is physics + world only; it starts the supervisor (`--sim-loopback`) as a separate process, plays the
operator, the runtime and the pushes, and writes `result.json` (per cycle: stood, guard latency, writer switches, hand contacts).

## Isaac with the operator web page (supervised UI session)

    export ISAACLAB_DIR=... ARC_DATA_DIR=... SONIC_ENV=...   # as above; SONIC_ENV/env.sh sets DEPLOY and LDP
    IDX=1 scripts/isaac/e2e.sh NAME

Two Isaac processes, so that no sensor render can delay rt/lowstate (the get-up runner faults on 0.1 s of silence): the physics process
(`sim_physics.py --behaviour`: world, robot, rt/lowstate, motors, and the supervisor as its child, `isaac/supervised.py`, the same code as
`sup_chain.py`) and the render process (`sim_ui.py --physics-link`: sensors, onboard stack, the page; the robot is posed from the physics
process, `isaac/remote.py`). The robot starts lying on its back; the page's behaviour panel (Get up with the "area is clear" confirm, Stop,
Damp, Resume, walk / grab) drives the real chain, and arm, hold-to-run, velocity, click-to-go (`--nav`, on in e2e.sh) and sentences reach SONIC
through the gateway (forwarded only in state SONIC). Every deploy the supervisor starts is a new heading frame: the page disarms and shows a
notice; arm again once the state is SONIC. "Reset robot" is refused in this mode. Ctrl-C / SIGTERM on e2e.sh damps the robot, ends the
supervisor and prints `SIM_UI_PERF` (real-time factor, slipped simulated seconds, sensor Hz), `SIM_PHYSICS_PERF` and
`SIM_PHYSICS_SUPERVISOR_SUMMARY` (the supervisor's loop: max_period_s, n_over_2dt, unsafe_writes).
Isaac Sim 5.x has no RTX lidar: the rig is camera-only and the camera is the obstacle sensor (session.py). A first live run stopped forward
teleop at about 0.4-0.9 m on open floor: floor noise, not an obstacle (see `analyze_corridor`: the height threshold now follows the frame's own
floor scatter per range, and a hit needs 3 points in one 0.1 m square).
A realtime session never runs faster than the wall clock (`G1Sim._pace`): after a stall it slips instead of sprinting. The operator's deadman
is on the WALL clock (`Supervisor.hb_clock`, set by the page's LiveSim): a session at real-time factor 0.5 does not double the timeout.

A walk start from a long stand used to fire the guard (capture-point, tilt 2 deg, pelvis at 0.78 m) 0.1-0.2 s before the swing foot lifted;
the reflex then dropped the standing robot. The guard now also counts a step the standing controller COMMANDS: its joint targets lift a sole
by more than `step_dz` within the last `step_cmd_s` (a steady offset or drift of the targets is none) while the body is calm
(|gyro| < `step_cmd_gyro` 1.0 rad/s; a push is not a planned step, the capture-point test stays on). Checked with `standup/sim/sup_chain.py
--push-dir backward forward --push-modes stand walkstart` (pushes 2.4+ m/s, one inside the first 0.3 s of a walk start): the fire time of every real fall equals the
old guard's (replay of the recorded rows). Every fire writes `fire_<n>.npz` next to events.log (3 s before / after: joints, pelvis
quaternion, gyro, SONIC's targets, the guard's features, the reflex output, `guard_e0`; `FireRecorder`); `TRACE=1 e2e.sh` adds the physics
process's 50 Hz pelvis/feet ground truth (`physics/truth_trace.npz`).

## Isaac rerun after the audit fixes (2026-12-15, run sup_chain_r4, 1 cycle, `--overrun-factor 4`, host load ~60)

2 back get-ups (deploy readiness lines seen, fall guard armed over the runner's HOLD_FOR_SONIC / GATE_OPEN without a false fire), 1 push,
1 guard fire (capture-point, 0 SONIC rt/lowcmd after the stop gate, fire gap 0.0 s), landed supine, 0 hand-floor contacts, 2 writer
switches, unsafe_writes 0, worst loop period 53 ms. Teardown: Damp -> SETTLE, then SIGTERM = stop and a clean exit (summary written).
