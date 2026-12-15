# Behaviour chain and shared tree (design for the 2026-12-15 integration)

Repo: humanoid_arc_bme (PUBLIC, MIT). Integrated on branch integrate-20261215 (= origin/main + Dávid's robot work). Everything below must also work in Isaac (Isaac-only rule: no MuJoCo for new work).

## 1. The bracket

```
LYING ──operator "get up" (or auto)──► GETUP(plan) ──► HANDOVER(v4) ──► SONIC ─┬─ sub-mode WALK  (Dávid's runtime, obstacle guards ON)
  ▲                                                                            └─ sub-mode GRAB  (Pick / Place / Fetch grasp: obstacle guards OFF, STOP stays)
  │                                                                                     │ fall detector fires (in every SONIC sub-mode)
  └──────── SETTLE (guard 'landed'/'done', pose classified) ◄── FALL_REFLEX ◄───────────┘
any state ──STOP / 'd' / remote──► DAMP or POLICY_HOLD (rules of getup_runner.decide_estop: never damp an upright robot by itself)
```

Plan choice from the landed pose: supine -> getup_back_i2w; prone -> getup_front_f3w; side_L/side_R -> no plan: stay in SETTLE and ask the
operator (the fall guard's side reflex normally ends supine; if not, the operator rolls the robot). Sitting / kneeling: not covered: SETTLE +
operator. Before any get-up: clearance check (2 m clear) is the operator's confirmation in the UI ("area clear, get up"). Auto get-up skips
that confirmation: OFF at every start (config `supervisor.auto_getup`, default false), toggled at runtime only by the token-protected
`auto_getup` op (UI checkbox with its own confirmation).
The fall guard is armed in every SONIC sub-mode, in POLICY_HOLD under SONIC, and while the get-up runner holds a STANDING robot
(HOLD_FOR_SONIC, GATE_OPEN, its POLICY_HOLD / ESTOP_HOLD): a fire there releases the runner and the reflex replaces its commands (same
process, same writer). A reflex that ends (or times out) with the robot upright freezes its last command until the operator damps.

## 2. One writer on rt/lowcmd at a time

| state | writer of rt/lowcmd | SONIC process |
|---|---|---|
| LYING / SETTLE | nobody (motors damped by the last writer's final damping command) | not running |
| GETUP | supervisor (ScriptedRunner, existing standup/runner code) | spawned behind the START gate when the get-up is accepted; the plan starts after its `[start-gate] loaded` line (its model load starves the CPU; the robot lies, nobody writes meanwhile) |
| HANDOVER | runner until SONIC's first command (v4: SONIC holds the runner's last command, shadow 0.3 s, fade 1 s) | gate touched |
| SONIC | SONIC deploy | running |
| FALL_REFLEX | supervisor (fall guard) after touching SONIC's STOP gate (patched SONIC publishes nothing more, latched) | stop-gated, then terminated |

The supervisor treats SONIC as a possible writer while the deploy is alive and either its rt/lowcmd arrives (seen on DDS) or its start
gate was touched and the deploy was not given up. A deploy that never takes over after its start gate (runner `gate_failed`) is
stop-gated and terminated at once. Before a plan starts the deploy must have printed `[stop-gate] armed` and `[handover] v4 on` (unless
explicitly overridden, `--no-fall-guard` / `--no-handover-hold`). A deploy whose rt/lowcmd keeps arriving after its stop gate was
touched (3 messages within 0.1 s, all later than touch + 0.1 s; a single late delivery does not count) is not fought: the supervisor
goes silent, SIGKILLs it, waits until its rt/lowcmd has stopped (60 ms quiet) and then continues the reflex / damping as the single
writer; still arriving after 1 s: FAULT, nothing of ours writes.
A failure of the supervisor itself while SONIC holds the robot is never a dead end: state FAULT with SONIC still the writer, the fall
guard stepped every tick (it still fires the reflex), the runtime no longer forwarded, IDLE to SONIC; stop / damp / release are
accepted, resume and get-up refused with the fault. A fall guard that keeps raising shows `"fall_guard": "DOWN"` and a fault.

SONIC patches needed on the deploy (one series, applied in order, each opt-in by env so the unpatched behaviour is kept when unset):
1. start gate + standing start v3 (`deploy/sonic_patches/sonic_standing_start_v3.patch`; on the robot),
2. handover v4 (`deploy/sonic_patches/sonic_handover_v4.patch`, `SONIC_HANDOVER_HOLD=1`),
3. stop gate (`deploy/sonic_patches/sonic_stop_gate.patch`, `SONIC_STOP_GATE_FILE`).
The robot build happens only in a separate deploy copy and only with the user's go. Never touch ~/GR00T-WholeBodyControl/gear_sonic_deploy.

SONIC is started by running the deploy binary directly (the env above + its normal args), NOT deploy.sh: deploy.sh runs `just build` and a sudo
max-performance step every time. The max-performance step is done once per boot by the operator (documented in the runbook).

## 3. One gateway to SONIC's ZMQ input

Today both the runner's SonicStarter and the runtime's GrootController BIND tcp://127.0.0.1:5556: they cannot both live in a loop.
New: the supervisor owns 5556 (PUB, the deploy connects to it). The runtime's GrootController publishes to the supervisor's input port
(config `sonic_input_endpoint`, default tcp://127.0.0.1:5572; the runtime CONNECTS; not 5557: the deploy itself binds 5557, its
`--zmq-out-port` default with `--output-type all`) and the supervisor forwards those messages to 5556
only in state SONIC (never a command with stop=1: the runtime's stop goes to the supervisor's control socket). In HANDOVER the supervisor sends the start + IDLE planner stream itself (the existing SonicStarter logic).
Without the supervisor (old setups) the runtime keeps binding 5556 (config switch), so nothing breaks for a deploy without it.

## 4. Supervisor <-> runtime/UI contract (local only, 127.0.0.1)

Supervisor serves ZMQ REP on tcp://127.0.0.1:5571, JSON in/out:
- {"op":"status"} -> {"state": "LYING|GETUP|HANDOVER|SONIC|FALL_REFLEX|SETTLE|DAMP|POLICY_HOLD|STOPPED|FAULT",
   "sub_mode": "walk|grab|null", "pose": "supine|prone|side_L|side_R|upright|unknown", "plan": name|null, "plan_progress": 0..1|null,
   "fall_guard": "armed|disarmed|falling|landed|done|DOWN", "sonic": {"running": bool, "pid": int|null, "gate": "waiting|open|stopped|null"},
   "auto_getup": bool, "last_event": str, "events": [[t, str], ...last 20], "faults": [...], "t": unix}
- {"op":"getup","confirm_clear":true} -> start the chosen plan from LYING/SETTLE (refused otherwise, with the reason):
  {"ok": true, "plan": name} | {"ok": false, "error": reason}; the other ops reply {"ok": bool, ...} | {"ok": false, "error": reason}
- {"op":"stop"} -> operator stop (decide_estop rules). Under SONIC with the robot upright: POLICY_HOLD = the runtime's messages are no
  longer forwarded and the supervisor streams SONIC the zero-velocity IDLE planner message (SONIC keeps balancing, the guard stays armed).
- {"op":"resume"} -> from POLICY_HOLD under SONIC back to SONIC (forwarding again); refused elsewhere.
- {"op":"damp"} -> damping (an upright robot drops): stop gate + the supervisor's damping, or SONIC's own stop without the stop-gate patch.
- {"op":"release","confirm_unsupervised":true} -> only while SONIC owns the motors: the operator hands the robot to SONIC UNSUPERVISED
  (no fall guard), logged as a fault; the supervisor process then exits leaving the deploy running. The only way to exit with SONIC
  writing: a signal (Ctrl-C, SIGTERM) is an operator stop, SIGHUP is ignored, and the process otherwise exits only when nothing of ours
  writes and SONIC does not write.
- {"op":"sub_mode","value":"walk|grab"} (sent by the runtime when TaskExecutor.grabbing() changes, and re-sent every 2 s so a restarted
  supervisor has it; the supervisor resets it to walk at every get-up); {"op":"auto_getup","value":bool}
Every request gets one reply, whatever it contains (malformed or multipart: {"ok": false, "error": ...}).
The runtime's web server proxies these under /api/behaviour/* with its existing token rules (STOP without token, as today).
The sim backend (Isaac UI server) serves the same /api/behaviour/* from the sim supervisor.

## 5. Shared UI

Base: our sim UI page (was humanoid_arc_bme/isaac/ui/static/index.html, now humanoid_arc_bme/ui/static/: 3D view, typed commands with the vocabulary/grammar, detector, confirm
flow). Added from Dávid's robot UI: camera, lidar 3D, costmap, walk / goto / waypoints, joystick drive, damp, release to vendor, resources,
plots, logs, events, preflight, clear map / clear obstacle memory, Bring me the cup / What do you see. New: behaviour panel (state, pose,
plan + progress, fall guard, SONIC, events; buttons: Get up (with "area is clear" confirm), Stop, Damp, auto get-up toggle).
One page, one JS API layer; GET /api/capabilities tells the page which panels the backend supports (robot vs sim). Served by the robot
runtime's web server and by the Isaac UI server. Security model unchanged (token; STOP without token; loopback/tailscale bind).

Where it lives: humanoid_arc_bme/ui/static/ (index.html, style.css, app.js; view3d.js = sim 3D view, loaded only on the sim; map2d.js =
robot 2D/3D lidar map, loaded only on the robot; hbworker.js = sim heartbeat clock) and humanoid_arc_bme/ui/backend.py (panel lists,
capabilities, BehaviourProxy over behaviour/client.py). ONE endpoint: control_endpoint of config/behaviour.yaml (the supervisor's own
file; behaviour/endpoint.py), read by both servers and by the runtime's sub-mode reporter (autonomy config `behaviour: {}`);
G1_BEHAVIOUR_ENDPOINT may override it, loopback-checked like the file; a bad one disables only the behaviour panel. The old pages
(isaac/ui/static/index.html, onboard/runtime/web/static/) are deleted. Both servers: GET /api/capabilities and /api/behaviour/status
(token); POST /api/behaviour/{getup,damp,resume,release,auto_getup} (token; getup needs confirm_clear: true, release
confirm_unsupervised: true; the panel has a Resume button, release is API only); POST /api/behaviour/stop without token;
/api/behaviour/stop is the same full STOP as /api/stop (runtime first, then the supervisor in a finally; the forward is retried for
3 s in the background and its result, last_stop, is shown next to the STOP answer and in the behaviour chip). No supervisor: the panel
says so, nothing else changes.

## 6. Package layout (final, after the cleanup)

- humanoid_arc_bme/behaviour/   supervisor (state machine + the fall guard as a step of its loop), sonic_process, gateway (ZMQ), dds_io,
  plans (pose classifier + plan registry), control (REP socket), cli (`python -m humanoid_arc_bme.behaviour check|run`), standup_core
  (the one sys.path shim to the get-up engine); config/behaviour.yaml; runbook docs/behaviour_runbook.md
- standup/runner (getup_runner, getup_scripted, gate_spec, sonic_start, reposition + the two shipped layouts) and standup/scripted
  (player_core, balance, fall_guard + fall_guard_spec_v3.json, traj/): the get-up engine, imported by behaviour/. standup/README.md.
- plans: only the robot-proven ones: getup_back_i2w, getup_front_f3w (+ their layouts, sha256-pinned). Engine test fixtures (v8/v9
  plans, their layouts) live in standup/runner/tests/fixtures/ and nothing outside the tests points there.
- standup/handover/PROTOCOL.md: the hand-over protocol; standup/sim/: the Isaac full-chain harness (run_instance.sh, py.sh, sup_chain.py; the shared Isaac side is
  humanoid_arc_bme/isaac/supervised.py + colliders.py, also used by `scripts/isaac/e2e.sh`, the supervised web-page session); standup/robot_logs/: real-robot runs.
- deploy/sonic_patches/: the three deploy patches (apply order and build: docs/behaviour_runbook.md).
- Removed (git history keeps them): the experiment trees (night, dev, hf_*, spec_v*, policy, sonic_ref, bc, handover harnesses), the plan
  generators and the envelope optimiser, every other plan, the RL-policy (ONNX) path of the runner, the old demo stack (envs, policies,
  skills, tasks, table tour) and the one-off scripts.
- Public repo hygiene: no internal IPs, hostnames, user home paths in tracked files; machine paths come from env (ISAACLAB_DIR,
  ARC_DATA_DIR, ARC_ISAAC_PY, ROBOT_HOST, SONIC_SEND_TARGET).
