# The onboard stack: natural-language pick and place on a Unitree G1 (Jetson Orin NX)

Standalone: this repository is everything a university needs. Nothing here imports the private `arc` package (a test
enforces it). The advanced repository replaces parts through the interfaces listed under "Overriding a part".

Status: **validated in a CPU simulator, in unit tests and (2026-11-14) in Isaac Sim with a stand-in locomotion policy. Nothing
has run on the robot.** Every number tagged
UNMEASURED is a placeholder until it has been measured (see "Calibration").

## What it does

    "pick up the red cup"  ->  the robot walks to the table, stands with the cup inside the arm's reach, grasps and lifts it
    "put it down on the left"  ->  places it, returns the arm to rest
    "go forward 2 meters" / "turn left 90 degrees"  ->  walks / turns under the safety guard
    "stop"  ->  always wins, from any state, at any sentence length

No LLM. The sentence goes through a deterministic grammar. An *optional* intent classifier (for example the Jev decision
model, a cloud service) may help with sentences the grammar rejects; it only chooses among six intents, and every number,
object and colour still comes from the grammar (`onboard/command/composite.py`). The robot never depends on it.

## Architecture

    laptop --Tailscale/SSH--> FastAPI command gateway (token, confirm step, STOP without token)   onboard/runtime/command_gateway.py
                                  |
    RealSense (down) --+          v
    Livox (optional) --+--> SensorHub --> RobotStack --------------------------------+          onboard/stack.py
    DLIO pose ---------+     sensors/hub     | perception: YOLO-seg -> scene (class, colour, 3-D position)
    joints + Dex3 feed-+                     | TaskExecutor: Move / Turn / Pick / Place / Stop / Status      onboard/task/
                                             | PipelineRunner: down-camera guard, costmap, speed caps         onboard/pipeline/
                                             v
                                    base (vx, vy, wz)  +  arm / hand joint targets
                                             |
    AutonomyLoop (runtime/autonomy.py) --> OperatorRuntime: arming, hold-to-run deadman, S1 clamp, supervisor
                                             |
                                    GrootPlannerController --ZMQ--> GR00T deploy (whole-body controller, owns rt/lowcmd)

* The robot moves only while the operator has armed it AND holds the HOLD input (the runtime's `ros` mode). A disarm, STOP
  or trip cancels the running task; re-arming never resumes it.
* GR00T takes the arms too: the planner message carries `upper_body_position` (17 joints) and `left/right_hand_joints`
  (7 each). The adapter clamps them with S1 and rate-limits them (`GrootPlannerController.set_upper_body`).
  **Slot order (fixed 2026-11-26, day-1 audit):** the SONIC deploy reads the 17 slots in its own order (policy_parameters.hpp
  `upper_body_joint_isaaclab_order_in_mujoco_index`: slot i drives motor `SONIC_UB_ORDER_MOTOR[i]`); before the fix `serve --groot` sent
  our order (waist, left arm, right arm) and every arm task would have moved the wrong joints on the robot. Now `serve --groot` uses
  `robot_runtime.yaml groot.upper_body_order: sonic` (default sonic); the class default `ours` remains for the simulator's stand-in and
  WBC receivers; the Isaac SonicPlannerController sets sonic and no longer reorders itself. Hand fields are unchanged (Dex3 7-joint
  order; whether the deploy forwards them in that order is UNVERIFIED). Check on the robot: move one joint at a time in the dry stage.
* **Arrival under SONIC (2026-11-27).** Floored Moves/Routes brake with IDLE at once at the arrival point (`executor.arrival_brake: idle`;
  `ramp` = old), the stop lead is `executor.stop_lead_table` (speed -> metres; sim N=1 defaults 0.30/0.13, 0.40/0.14, 0.50/0.28) and the task
  succeeds only after the pose settled (`settle_speed_mps` 0.05 for `settle_s` 1.0, `settle_timeout_s` 3.0). `slow_segment_mps` (default 0,
  off) allows a slow final segment below the floor. Day-1 sheet: overwrite stop_lead_table from the A3 stopwatch-and-tape test.
  Gait medians (Isaac, N=2-3): stop_lead_table 0.30/0.084, 0.40/0.131, 0.50/0.187; speed_gain_table 0.77/0.85/0.92 (ETAs). In-place turns
  are closed loop on the localizer heading (turn_tol_rad 5 deg, creep accepted within 10 deg, 20 s timeout) and re-checked before every
  leg (leg_heading_tol_rad); heading_bias_rad (default 0) feeds the measured straight-walk drift forward (day-1 A6). Arc legs: NOT implemented.
* **SONIC walk modes.** Planner speed ranges (localmotion_kplanner.hpp l.80-82): mode 1 SLOW_WALK 0.1-0.8 m/s, mode 2 WALK 0.8-2.5,
  mode 3 RUN 2.5-7.5; a speed outside its mode's range does not walk (the robot ran mode 2 at 0.03-0.86 m/s and stood). `groot.walk_mode`
  (robot_runtime.yaml): 1 (default; refused at start with a vx cap above 0.8), 2 (refused with a vx cap below 0.8), or `auto` (1 below
  0.8, 2 from 0.8 m/s; up at >= 0.85, down at <= 0.75, >= 1 s between switches; never 3). The sent speed is kept inside the mode's range.
* **STAND HOLD.** Every way out of ARMED (STOP, disarm, deadman, tilt trip, fault, controller or tick exception, stalled loop, damp) streams
  the IDLE planner message at ~20 Hz with no upper-body / hand fields until re-arm (`groot.stand_on_disarm: stream`, default; `burst` =
  1 s then silence). The deploy's stop control is never sent (allow_control_stop is ignored). status() carries `stand_hold` /
  `stand_message`; the UI shows "STAND HOLD". If the process dies, the deploy falls back to IDLE after 1 s.
* Perception is ground-referenced (body origin on the floor), the arm pelvis-referenced; `pelvis_height_m` converts.

## Try it in simulation (no GPU, no Isaac)

    python3 scripts/demo_cpusim.py --out demo.mp4 --seed 0       # video: map, down camera, live status
    python3 -m pytest tests/cpusim -q                            # 17 end-to-end tests (~20 s)

The CPU simulator (`humanoid_arc_bme/cpusim`) ray-casts a down camera, runs the real stack and the real GR00T controller
(wire format, S1 clamp, rate limit) against a kinematic robot. It checks the logic and the wiring. It does **not** check
grasp physics: use the Isaac Lab pick-place task (`scripts/pick_place/`) for that.

Measured in it (seeded, with 5 mm localizer noise, random table height 0.68-0.76 m, cup positions and colours): 30 of 30
pick-and-place episodes succeeded. A single hand-tuned scene had hidden failures that randomisation found; keep
randomising when you change anything.

## Try it in Isaac Sim (the simulated G1, its sensors, the robot's own interfaces)

`humanoid_arc_bme/isaac/` puts the same stack on Unitree's G1 asset in Isaac Sim 5.0 (CPU PhysX, 200 Hz). Nothing in `onboard/` is
subclassed or changed for it: the simulator supplies the five objects the robot supplies (a `RobotIO`, a camera source, a lidar
source, a localizer, a hand feed) and a transport for the planner messages, and `isaac/session.py` wires `OperatorRuntime`,
`AutonomyLoop`, `SensorHub` and `GrootPlannerController` exactly as `runtime/cli.py` does.

    planner messages (ZMQ wire format) -> deploy STAND-IN (isaac/standin.py) -> rt/lowcmd -> motor model -> PhysX
    rt/lowstate + Dex3 state <- simulated robot;  D435 (down) + head RGB-D + Mid-360-like lidar + IMU <- isaac/sensors.py

| piece | file | state |
|---|---|---|
| motor order, motor model | `onboard/g1_layout.py`, `isaac/g1_model.py`, `isaac/robot.py` | motor order from Unitree's SDK example and simulator (OPENED); every joint name checked against the asset in the simulator |
| rt/lowcmd, rt/lowstate, Dex3 on DDS | `isaac/dds.py`, `isaac/lowlevel.py` | loopback only, own discovery tag, free domain; a controller in another process drives the robot through it (`scripts/isaac/g1_dds_gate.py`) |
| the deploy | `isaac/standin.py`, `isaac/standin_main.py` | **STAND-IN**: the SONIC binary and ONNX files are not on the development machine. Same topics and documented behaviour (message used once, 1000 ms planner timeout, stop-control exits); the policy inside is NVIDIA AGILE |
| sensors | `isaac/sensors.py`, `config/sensor_mounts.yaml`, `isaac/lidar_profiles/` | mounts equal the asset's frames (checked); lidar is a 40-line approximation of the Mid-360 rosette; depth noise is the stack's `DepthNoise` with guessed values |
| scenes | `isaac/scene.py` | any folder with a `scene.json` manifest and its USD file; this package does not generate scenes |
| scenarios | `isaac/scenarios.py`, `scripts/isaac/run_scenarios.py` | S1-S7 with reset by pose restore, the FastAPI gateway through an in-process HTTP client, the Jev fake |

    ISAAC=<isaac-sim 5.0>/python.sh                       # scripts are run by path; Kit must start before numpy is imported
    $ISAAC scripts/isaac/g1_loco_gate.py --out loco.json            # stand, walk, turn, stop, planner timeout, controller exit
    $ISAAC scripts/isaac/g1_sensor_gate.py --out sensors.json       # each sensor against known geometry, mounts against the asset
    python3 scripts/isaac/dds_loopback_check.py                     # DDS stays on loopback (no Kit)
    $ISAAC scripts/isaac/g1_dds_gate.py --out dds.json --python <python with cyclonedds, unitree_sdk2py, torch, zmq>
    $ISAAC scripts/isaac/run_scenarios.py --scene <scene dir> --out report.json

Extra packages (not installed with the repository): `cyclonedds`, `unitree_sdk2py`, `pyzmq`, `httpx`; folders outside
site-packages go in `$HUMANOID_ARC_DDS_PATHS`. Kit logs go to `$HUMANOID_ARC_KIT_LOGS`.

What the simulator found that the CPU simulator could not (2026-11-14):
* **The down camera sees the robot.** Feet, shins and hands fill about 14 % of the D435 image; the guard took them for obstacles
  0.1-0.3 m ahead and the robot never moved. `RunnerConfig.camera_self_radius_m` (default 0 = off, as before) masks depth points
  inside a body cylinder, like the lidar's mask; the simulated robot uses 0.40 m for both. UNMEASURED on the robot, and an arm that
  reaches forward for a pick is outside any such cylinder.
* **The guard cannot pass a door.** Corridor half width 0.35 m plus costmap inflation 0.30 m stop the robot for anything within
  0.65 m of its path: it stops beside walls and in front of every 0.9 m door. With numbers sized to the body (0.27 m + 0.10 m,
  a guess) it walks across rooms but still stops in front of doors. Door passage needs its own behaviour, not a parameter.
* **The head lidar is blind near the floor (UPRIGHT mount only; the real one is INVERTED).** Upright and 2.3 degrees down at 1.2 m,
  its nearest floor return is about 5-7 m away and `near_observed` stays false. The user reported (2026-11-26) that the real Mid-360
  is mounted upside down: sensor_mounts.yaml `mid360.robot.roll_deg: 180`, autonomy.yaml `lidar.mount: sensor_mounts`. Inverted, the body
  sees -52..+7 deg: the floor from ~0.9 m ahead / ~1.06 m behind, a 0.3 m box from ~0.7-0.8 m, a 0.1 m box from ~0.8-1.0 m; the blind
  zones are the ring under the torso within ~0.8 m, and OVERHEAD (a door frame top or a shelf at head height). It also looks down on
  the robot's own shoulders and hands (runner `lidar_arm_radius_m`, arm skeleton from the measured joints), and the floor it now sees
  far out makes the waist pose matter (`lidar_waist_correct`). The near-field band is `lidar_near_x: [0.95, 1.65]`. The exact tilt, sign
  and height are UNMEASURED: LivoxSource withholds every scan until a standing-scan floor fit agrees with the configured extrinsic
  within 3 deg / 8 cm (sensors/lidar_mount_check.py; `lidar.mount_check`).
* **Objects on furniture are out of the down camera's view beyond about 0.6 m.** "Pick up the cup" from a metre away ends in "I do
  not see any cup". The head camera sees them; the stack does not use it yet.
* **Arm rest pose matters to perception.** At the joints' zero the forearms point forward into the camera's view. How SONIC carries
  the arms decides what the D435 sees on the robot.
* **A planner with a speed floor.** The stand-in policy ignores commands under about 0.15 m/s and 0.9 rad/s (learned). The stand-in
  hides that with closed-loop bursts; SONIC's documented slow-walk range also starts at 0.2 m/s, the top of S1's limit. The adapter's
  `min_walk_speed` would RAISE a capped speed to the floor: do not use it as it is.
* A second stack tick with the same time stamp latches `bad_stamp` (by design). Anything that steps the stack outside the loop
  must not do so at the loop's stamp.

## Running on the robot: in stages, never skipping one

1. `python3 -m pytest tests -q` on the Jetson. `python3 scripts/export/check_onnx.py <pack>` for the detector.
2. Observe only: `python3 -m humanoid_arc_bme.onboard.runtime observe --io unitree --iface <if>`. (RUNSHEET D4-D5.)
3. Record real data with the robot supported (RGB-D, Livox, DLIO): measure the mounts, tune the detector, replay DLIO.
4. `serve --io unitree --iface <if> --groot --autonomy config/autonomy.yaml` with the robot on the gantry, rope taut, the
   vendor remote's stop in hand. The runtime starts DISARMED. First: velocity commands only (no arm tasks).
5. Arm tasks last, after the GR00T upper-body field order has been confirmed (below).

## Calibration: what is a placeholder (`config/autonomy.yaml`, `config/g1_limits.yaml`)

| item | where | why it matters |
|---|---|---|
| camera mount (position, pitch) | sensor_mounts.yaml (asset values) / autonomy.yaml | sets every distance the guard and the grasp use |
| body self-view radius (camera and lidar) | sensor_mounts.yaml, autonomy.yaml `runner` | without it the guard stops on the robot's own feet and hands |
| `pelvis_height_m` | autonomy.yaml | ground-referenced perception vs pelvis-referenced arm |
| Livox mount: roll (inverted = 180), tilt, height | sensor_mounts.yaml `mid360.robot`, autonomy.yaml `lidar` | floor check refuses the lidar if wrong; coverage, self-hits and the DLIO -> pelvis conversion depend on it |
| Dex3 palm-to-pinch offset, open/closed presets, tool offset | kinematics.py, dex3.py | where the fingers actually are |
| Dex3 joint order and the 17-DoF upper-body order | g1_layout.py | **unverified**: confirm in the deploy's MuJoCo sim before any arm motion |
| depth noise, hand dimensions | sensing.py, grasp_analytic.py | grasp precision |
| S1 limits | g1_limits.yaml | `validated_on_robot: false` until signed off |

## Limitations found (so far)

* **No rear sensor:** the robot never reverses. Next to a table it cannot back away, and turning in place beside the table
  is stopped by the guard (correctly: the torso would sweep within ~0.13 m of the edge). Reposition with the vendor remote.
* **Reach:** a standing pick needs the object near pelvis height and ~0.25 m ahead on the arm's side (IK sweep of the URDF).
  A crouch (GR00T height command) would extend it; not implemented.
* **Close range:** at table distance the whole floor strip is inside the camera's blind zone. The guard has a narrow
  close-range mode (raw 0.12 m clearance, 0.06 m/s, remembered floor plane, camera over memory). Its clearance must be
  confirmed against the real body before use.
* **YOLO:** COCO-class detection of your real objects is untested here (no weights, no real images). Fine-tune on your cups.
  Ultralytics code and weights are AGPL-3.0.
* **Grasp physics, contact, friction:** only in Isaac Lab, not in the CPU simulator.

## Overriding a part (the advanced repository)

| replace | by implementing | where |
|---|---|---|
| detector / semantics (e.g. DAVE's model) | `SemanticsModel.detect(rgb, depth) -> [Detection]` | onboard/pipeline/interfaces.py |
| grasp proposer | `GraspProposer.propose(points, obstacles) -> [GraspCandidate]` | same |
| localizer | `Localizer.estimate(stamp)` | same |
| command parsing | `IntentClassifier.classify(...)` plugged into `CompositeParser` | onboard/command/composite.py |
| sensors | any object with `latest()` / `estimate()` given to `SensorHub` | onboard/sensors/hub.py |

## Doors and object grasps (skills/door.py, skills/pick_object.py) - not run on hardware

* "open the door" / "pull the door open" / "push the door open" parse to `OpenDoor` and go through the usual Confirm step. The
  executor runs the door skill on the operator's door description (`config/door_task.yaml`: push or pull, hinge side, width, backset,
  handle height) and the handle found in the newest depth frame (`perception/handle_detect.py`, numpy only). The door angle is
  estimated from the hand (forward kinematics of the measured joints), never read from a simulator. Aborts end in a fallback (base 0,
  hand open, hand backed out, arm to SONIC's default); STOP opens the hand and holds the arm; releasing HOLD pauses the task.
* Shipped as `door.dry_run: true` (config/autonomy.yaml): commands are computed and logged, none is sent. With the shipped S1 limits
  the skill refuses to walk (0.2 m/s is below SONIC's ~0.3 m/s minimum) and a pull needs reverse walking, which is refused.
  Staged hardware protocol, preflight and the blockers: docs/door_robot_protocol.md.
* `skills/pick_object.py`: a one-hand palm-first side grasp of a cup/bottle and a two-hand box lift, from the object's pose and size,
  with the same abort pattern (a held object is held, not dropped, on a failure). Tested only against a kinematic stand-in; not yet
  wired to the "pick up" command (the existing Pick path, task/arm_task.py, is unchanged).

## Tests

`python3 -m pytest tests -q` (needs numpy, pyyaml, pytest; onnxruntime, fastapi, httpx, torch, onnx enable the export,
gateway and detector tests; the rest skip). About 1,900 tests, ~2 minutes.

## Day-1 robot session (2026-11-27)

Today's run uses `config/g1_limits_day1.yaml` (`serve --groot --limits g1_limits_day1.yaml`; NOT validated on hardware). Forward only,
0.5 m/s at most; no sideways and no backwards; turns up to 0.5 rad/s; start acceleration 1.5 m/s^2 (3.0 rad/s^2); deadman 0.3 s.
robot_runtime.yaml: `groot.walk_mode: 1` (SONIC SLOW_WALK, 0.1-0.8 m/s). The controller refuses to start, and arming is then refused,
when walk_mode 1 meets a vx cap above 0.8 m/s or walk_mode 2 a cap below 0.8. `groot.min_walk_speed: 0.3`: a command below 0.3 m/s is sent as IDLE
(dead band, never raised: the real robot does not step below 0.3, and raising would override the guard's caps). `groot.stand_on_disarm: stream`. Releasing a key brakes at once: the next planner message
is IDLE.

### DAY1 operator cheat sheet

| Action | How | What happens |
|---|---|---|
| ARM | Preflight all green, slide to arm, type the code | The robot stays standing (IDLE). Nothing moves until you HOLD. Release every input once first (neutral). |
| HOLD / drive | Hold the walk button or a drive key (W/A/S/D) | Moves while held; below 0.3 m/s nothing walks (IDLE). Expect ~0.8 s before the first step. |
| Release | Let go of the key/button | Brake: IDLE at once. SONIC stops in ~0.5-0.6 s and 8-19 cm (sim). |
| Turn in place | A / D only | Blocked when something is within 0.45 m ahead or behind (arms/body sweep). W + A/D: turn only at 0.45-0.5 m. |
| Deploy restarted / `O` | after any deploy restart | Restart serve with `--deploy-restarted` (ARM is refused otherwise: the facing frame belongs to the old deploy). |
| Rope rule | always | If the control process dies or freezes while walking, the deploy keeps walking up to 1 s (~0.5 m at 0.5 m/s): rope + remote in hand. |
| STOP | Red STOP (or POST /api/stop) | Latched. The robot keeps STANDING (STAND HOLD: IDLE streamed). Arms are released and every command is inhibited. |
| Reset | "Reset STOP" (disarmed only), then arm again | Same preflight as the first arm. |
| Deadman | The UI tab loses focus / the link drops for > 0.3 s | `deadman_action: inhibit` (day-1 package): stays ARMED and standing, "NO HEARTBEAT: motion inhibited", IDLE at once; release every key once, then drive. (`disarm` = the old behaviour: disarm + STAND HOLD.) |

UI readouts: **STAND HOLD** = disarmed, the robot is held standing with IDLE and commands are inhibited. **Command round trip** = the
browser's request -> reply time for drive/heartbeat frames (ms, average): above ~100 ms the link is slow. **Last accepted command** = how
long ago the server last accepted a drive frame ("(zero)" = it carried no motion); red above 0.25 s, when the deadman (0.3 s) is about to
disarm. If the robot misbehaves, use STOP. The remote / power are the last resort: SONIC cannot get up after a fall, so prefer STOP.

### Day-1 findings on the robot (2026-11-27) and the settings they changed

- **Deadman.** All 8 armed->disarmed transitions were deadman_timeout with heartbeat_age 0.30-0.32 s while the robot STOOD, not held, and
  state_age ~0. The browser stopped sending; it was not a safety event in motion. `robot_runtime.yaml deadman_action: inhibit` keeps the
  robot armed and standing, and events.jsonl logs `heartbeat_lost` / `heartbeat_back` with the gap. `deadman_timeout_s` (limits file,
  operator section, 0.3 s) is the documented key to raise it. status() carries `heartbeat_age_ms`, `heartbeat_max_gap_ms` (10 s window,
  server clock = arrival time) and `deadman_timeout_s`; a gap > 0.2 s while armed logs `heartbeat_gap`.
- **Loop rate.** The loop ran at 44-49 Hz (dt median 20.7 ms, p95 33, p99 37) and the old 45 Hz preflight / UI threshold produced "No
  control loop". `min_loop_hz` (default 30, operator decision) is now the threshold. A heartbeat is refused (503) only when the loop is STALLED (no good tick
  for tick_deadline_s 0.2 s), and it waits for the control lock up to that long. The loop now sleeps to absolute deadlines (the old
  `sleep(dt - tick)` lost the wake-up latency every tick).
- **Guard + dead band.** The lidar guard caps the speed to about distance - 0.4 m (0.52 m -> 0.12 m/s, 0.765 m -> 0.40). With the 0.3 m/s dead
  band, the robot therefore stops (IDLE) about 0.65 m from an obstacle and cannot creep closer under teleop. This is accepted.
- **Turning near an obstacle.** The one 'blocked' event was 0.408 m ahead with a turn command: below the 0.45 m turn clearance, so it was
  correctly blocked (probably the gantry frame). ObstacleStage now keeps the yaw rate (<= 0.25 rad/s, translation zero, reason
  `turn_only`) when the blocking reading is >= 0.45 m away. Below 0.45 m everything stays zero, as before.

### Next robot session: guard process and walk hysteresis (operator decisions 2026-11-27)

- **Obstacle guard in its own process** (`onboard/nav/guard_process.py`): `python -m humanoid_arc_bme.onboard.nav.guard_process` reads the
  Livox scans and sends one JSON summary per tick over a UNIX datagram socket (`/tmp/g1/guard.sock`, directory 0700 owned by the user, socket 0600): seq, monotonic stamp, pid, ok,
  forward/rear corridor distance (same rule and defaults as the inline LidarDistance). In the control process `GuardClient(path,
  max_age_s=0.3)` is ObstacleStage's `distance`. It FAILS CLOSED, returning None, so the command is zero and a pure turn too, in any of
  these cases: no message, stale > 0.3 s, garbage, ok = false (no fresh scan), a restart (pid change or seq backwards, held 1 s), or a
  stuck seq. State changes go to `GuardClient.events` and `status()`. The caps and rules are unchanged. Wiring in serve (robot cli):
  `autonomy.yaml obstacle.process: separate` -> `rt.obstacle.distance = GuardClient(...)` instead of LidarDistance. The default stays
  `inline` until it is validated on the robot. Fake-stack CPU: the guard process is about 6 % of one core with 20k-point scans at 10 Hz;
  the client is a non-blocking recv per tick.
- **Walk-start hysteresis** (`groot.walk_hysteresis`, opt-in, default off): from standing the command must reach `start_speed` (0.3); once
  walking it follows down to `continue_speed` (0.1, SONIC SLOW_WALK floor), below that IDLE, and after IDLE `start_speed` again. While it
  is on it replaces the 0.3 dead band. Interplay with the guard: the guard caps the speed to about distance - 0.4 m; with the hysteresis a
  walking robot keeps creeping (>= 0.1) toward an obstacle down to ~0.5 m, while the dead band stops it at ~0.65 m. Isaac: walking at 0.2
  still moved (~0.10 m/s), <= 0.15 stood. The gantry test decides.

### Package safety review fixes (2026-11-27)

- **Facing reference (BLOCKER-1).** The deploy's facing is absolute in the frame it fixed when the policy first started, and we never
  stop the policy. The controller therefore never resets the facing on re-arm. On ARM it sets the facing to the robot's CURRENT heading
  in that frame (IMU yaw - yaw0), so the first message after ARM does not turn the robot. yaw0 is kept in `groot.facing_state_path`
  (~/g1_runs/facing_state.json) across serve restarts. **Without that file serve refuses to arm**: restart the SONIC deploy, then start
  `serve --groot --deploy-restarted`. Also restart the deploy whenever the file is deleted or the deploy was restarted by anyone. While
  turning, the facing target leads the measured heading by at most 0.5 rad.
- **Obstacle memory (HIGH-2).** The inverted lidar loses low objects up close (a 0.4 m box is seen only beyond ~0.6 m). ObstacleStage
  keeps a reading under 1.0 m and reduces it by the commanded travel. It forgets it after 5 s, after backing away 0.3 m, or after turning
  0.8 rad; a farther reading never replaces it. Board tests still need a full-height board.
- **Implausible scans (HIGH-3).** A scan with fewer than 200 points or fewer than 20 floor returns at 0.8-3 m is NO reading (stop), never
  "clear" (guard process). The inline LidarDistance of the robot branch needs the same rule (requests_for_robot_code.md).
- **Heartbeat seq (MEDIUM-1).** The page sends a monotonic `seq`. The server drops an older held=true frame (it neither feeds the deadman
  nor moves the robot); a late release still zeroes the target. A client without seq is accepted and logged once.
- **Diagonals (MEDIUM-2).** The guard process publishes the corridor turned to -45..45 deg; ObstacleStage asks for the travel heading
  atan2(vy, vx).
- **Pure turns (MEDIUM-3).** A turn in place is blocked when a reading ahead OR behind is closer than `turn_clearance_m` (0.45 m).
  W + turn: 0.45-0.5 m turns only, closer nothing moves.
- **Rope rule (MEDIUM-4).** If the control process dies or freezes while walking, the deploy keeps the last walking command until its 1 s
  planner timeout: about 0.5 m more travel at 0.5 m/s. Keep the rope (and the remote) in hand.
- **Bad limits file (MEDIUM-5).** `serve --groot` stops at start (SystemExit with the reason) when the limits file and walk_mode disagree.
  The vendor controller is not registered with --groot.
- LOW: the walk hysteresis restarts from standing after a re-arm or stand hold. walk_mode auto with a vx cap above 0.8 needs
  `allow_walk_mode_2`. The guard's scan age is checked by the client, so the worst case is 0.3 s, not 0.6. The guard socket sits in a 0700
  directory with mode 0600. The gateway token goes to <run dir>/gateway_token (0600), not to the console.

### Review P4 fixes (2026-11-27)

- **The facing frame is bound to the deploy process (BLOCKER-A).** facing_state.json and memory hold yaw0 together with the deploy's pid and
  /proc start time (`groot.deploy_identity: proc`; the runtime container runs with --pid host). ARM is refused when:
  - the running deploy is a different process ('O' exits the deploy; any restart);
  - no deploy is found;
  - `--deploy-restarted` was given but the deploy is still the same process as before;
  - the IMU is missing or older than 0.5 s.
  A facing lead that stays saturated for 1 s with no turn command faults into stand hold. With no turn command the facing target is never
  dragged, so a wrong frame gives one bounded turn, never a spin. `--deploy-restarted` clears the file at once.
- **RULE (INSTALL / cheat sheet): after `O` in the deploy terminal, or ANY deploy restart, also restart serve with `--deploy-restarted`.**
  Use the flag only right after a deploy restart.
- **STOP before the first ARM (HIGH-B).** A serve process that has not armed yet sends NOTHING in stand hold. A STOP, a fault or the
  unauthenticated /api/stop can no longer stream a stale facing.
- **Obstacle memory (HIGH-A, MEDIUM-A).** The memory counts only travel the robot can perform: hypot(vx, vy) at or above
  `walk_min_mps` (0.3, the dead band). Turning counts as the signed net rotation. The 5 s expiry starts only once the robot has moved
  >= 0.1 m. Holding S below the dead band, waiting, or A then D no longer release it.
- **Pure turns and the escape (MEDIUM-B).** The pure-turn clearance checks the FRONT only (a spotter or a post behind does not block
  turns). With something 0.40-0.45 m ahead the robot cannot turn, walk forward, or walk back under the day-1 limits (no reverse). It stands
  (fail safe, nothing latched). Escape: a limits file with vx_min <= -0.3 lets S walk back when the rear reading is clear. Otherwise move
  it back by hand or with the remote, then continue.
- **Partly covered lidar (MEDIUM-C).** A corridor with no hits counts as clear only if its own +-45 deg sector shows >= 10 floor returns.
  Otherwise that direction is "no reading" and the robot stops.
- LOW: a client that stops sending seq is logged once (`heartbeat_seq_dropped`) and is then unchecked, but it still feeds the deadman.
  The guard socket directory must be a real directory owned by the user with mode 0700.

### Sim P4 follow-up (2026-11-27 evening)

- **Obstacle memory escape (d4 deadlock).**
  - Why the turn rule did not help: with the memory at 0.3 m, the FRONT reading the pure-turn check used was the memory itself (below the
    0.45 m clearance), so turns were blocked too. Walking stayed blocked, reverse is not allowed, and the memory expires only after the
    robot has moved.
  - Now a pure turn is allowed slowly (<= turn_wz_max 0.25 rad/s, reason `turn_memory`) when the CURRENT front reading is observed and
    clear (>= 0.45 m) and only the memory is closer. A signed net turn of 0.8 rad then releases that direction's memory. Walking toward the
    remembered obstacle stays blocked.
  - There is also a deliberate operator release: POST /api/obstacle/clear_memory {"confirm": "CLEAR MEMORY"} (token, logged as
    `obstacle_memory_cleared`). It is never automatic: not on STOP, reset or re-arm.
  - Rejected: releasing on a sustained "clear" reading. A low box in the blind zone also reads clear with the floor beyond visible.
  - The HIGH-A cases still hold: S below the dead band, waiting, and A then D release nothing.
- **Self obstacle (click-to-go).** The camera clearance and the costmap now ignore depth points inside `runner.camera_self_box` (autonomy.yaml
  [0.0, 0.45, 0.40, 0.40, 0.90]: 0-0.45 m ahead, |y| <= 0.40, 0.4-0.9 m above the floor), where SONIC's hanging hands are. A real object
  INSIDE this box is not seen by the camera; an object just outside it, or a low one under the band, still stops the robot.
  - The lidar guard path needs no change. The robot's LidarDistance drops returns closer than its min_range 0.4 m, which removes the hands
    at 0.22-0.33 m. The runner's lidar path has the arm skeleton mask (lidar_arm_radius_m).
  - The real robot today: the go.sh teleop path uses only the lidar guard, so it is not affected. The autonomy / click-to-go path used to
    mask the hands only with camera_arm_radius_m (the joint skeleton, needs joints in the frame) and robot_runtime self_view_radius_m 0;
    it now also has the box.

- **Own-body model (2026-12-11) replaces the self filters above for the camera and the lidar of the runner and for the footprint guard.**
  `sensors/own_body.py`: capsules fitted to the G1 USD link meshes and the Dex3 palm and finger meshes
  (`robots/g1/own_body_capsules.json`, from `scripts/export_own_body_geometry.py`), posed with the MEASURED joints by URDF forward kinematics
  (the pelvis link, as in Unitree's USD), grown by hand speed x `latency_s` (capped), plus `margin_m`; links whose joints are not all measured
  are not masked. A held object (`RobotStack.set_held_object("cylinder", (radius, height), hand, offset)` / `clear_held_object()`) is a
  cylinder or box at the tool point. Values (`margin_m`, `latency_s`, `max_dilation_m`): `config/sensor_mounts.yaml own_body:`, the same in
  the simulator and on the robot. `self_view_radius_m` (sim 0.40 / robot 0) is gone. Now IGNORED by the runner (still in autonomy.yaml
  and read by runtime/autonomy_main.py, so the keys load): `camera_self_box`, `lidar_self_bands`, `camera_arm_radius_m`, `lidar_arm_radius_m`.
  `camera_self_radius_m` / `lidar_self_radius_m` (cylinders round the body axis) apply only on a tick without joints.
  The teleop lidar guard process (`nav/guard_process.py`, no joints) keeps its own `min_range` and `self_bands`.

## Obstacle guard mode `stopdist` (2026-11-28, NOT the default)

Default (no `obstacle_stage:` block in robot_runtime.yaml): the `ramp` mode as before, translation capped to
`sqrt(2 a_stop (d - d_margin))`, turn-in-place clearance 0.45 m. Optional `stopdist` mode (example: `config/obstacle_stopdist_example.yaml`,
copy the block into robot_runtime.yaml; unknown keys or bad values stop the start-up):

- the translation passes **unchanged** while the corridor reading `d >= d_stop(v)` and is zeroed at once below it (reason `stopdist`),
  with no gradual slow-down. `d_stop(v) = stop_table(v) + reaction_s * v + stop_margin_m`. The table is linear between the rows,
  clamped above the last row and scaled to 0 below the first. Seeded with Isaac medians, this gives 0.354 m at 0.3 m/s and 0.537 m at 0.5 m/s.
- `reaction_s` (0.4 = guard staleness 0.3 + a tick). With a source that reports its scan age (the separate guard's `GuardClient.scan_age()`),
  the stage uses `max(reaction_s, scan_age + 0.1)`. Because the guard refuses scans older than 0.3 s, this only matters when `reaction_s` is set lower.
- Turning in place while translation is blocked follows the same rule as before: the turn is kept, clamped to `turn_wz_max`, while the front reading
  is `>= turn_clearance_m`. `turn_clearance_away_m` (default = `turn_clearance_m`) applies to a turn AWAY from the nearer front sector.
  The direction is decided from the +-45 deg corridors of a heading-aware source (the separate guard): if left < right, the obstacle is on the left,
  so a CW turn (wz < 0) is away. A straight-only source (in-process lidar) cannot tell left from right, so it always uses the stricter `turn_clearance_m`.
- A source with `turn_sides()` (the footprint guard, and since 2026-12-15 the pipeline runner's `RunnerClearance` of the camera + lidar cost map) lets
  the turn use the RADIAL distance from the body axis (nav/turn_sides.py, swept circle) instead of the forward corridor x: a cell at (0.275, -0.325)
  is 0.43 m off the axis and no longer refuses the turn. A cell inside `turn_clearance_m` of the axis, on the raw cost map or in the obstacle memory, still does.
- `stop_detail` (runner) lists only measured sources as `limiting`: a camera term is `null` when `camera_obstacles` is false or the floor fit failed
  (the fail-closed 0.0 is no drop), with `camera_used` and `ground_ok` in the event.
- Status / log: `obstacle` in the status gains `mode: stopdist` and `d_stop` next to `distance` (the reading) and `reason`. The start-up
  logs the `obstacle_stage_config` event. The ramp mode's status dict is unchanged.
- The memory (blind zone, walk-dead-band travel, turn_memory slow turn, CLEAR MEMORY) works the same way in both modes.

**Example values (config/obstacle_stopdist_example.yaml, Isaac numbers from obstacle_measured_sim.md, confirm on the real robot Monday):**
stop_table 0.30 -> 0.162, 0.40 -> 0.196, 0.50 -> 0.337 m. These are the worst of 5 stops per speed, taking the worse of IDLE and the
guard-style ramp stop, because the runtime ramps the command down before SONIC goes IDLE. With reaction_s 0.4, stop_margin_m 0.15 and
turn_clearance_m 0.50, **d_stop is 0.432 m at 0.3 m/s, 0.506 m at 0.4 m/s and 0.687 m at 0.5 m/s.** The ramp rule stops these speeds at
readings of 0.65 / 0.77 / 0.92 m. `turn_clearance_away_m` stays unset: the sim found no toward/away difference, and 0.45 m left zero margin for
180 deg side turns with pelvis drift, so the earlier 0.30 "away" guess is not supported.
Swing radius facts (Isaac + URDF): the HANDS (palm and fingers, then wrist/forearm) sweep the largest radius, up to 0.39 m past the
pelvis axis including drift. The Mid-360 sits on the turning axis (x = -0.004 m), so a lidar reading is the distance from the axis.
The D435 sits 0.054 m ahead of the axis, so a camera reading is about 5 cm short of the axis distance.

**Measure on Monday before using it:** (1) A3 braking: from a steady 0.3 and 0.5 m/s, IDLE at once; tape the stop distance, 3 runs each,
and put the results in `stop_table`. (2) Scan age at the robot (status guard `age_s`, lidar frame age), which sets `reaction_s`. (3) Turn swing clearance:
how close a side obstacle may be when turning slowly toward and away from it (tape), which sets `turn_clearance_m` (example 0.50). Set `turn_clearance_away_m` only if the real robot shows a difference.

**WARNING:** a smaller margin does NOT improve the head lidar's low-obstacle blind zone (a low box is seen only beyond about 0.6 m).
At close range, only the obstacle memory protects against it, in both modes.


## Runner clearance: fail-closed is "no reading" with a reason (2026-11-28, sim c2g f1/f2)

`PipelineRunner.clearance_ahead()` feeds the runtime ObstacleStage on the camera path (sim, camera-only robot). On a fail-closed tick
(no/stale depth, ground not found, costmap unhealthy right after a reset, no pose, an exception), it used to return 0.0 as if measured.
The stage's obstacle memory then latched 0.0. That memory only re-arms with a nearer reading and expires only after walking,
so in 6 of 7 click-to-go trials that reached 'go' forward motion stayed blocked (`blocked` / `turn_memory` at distance 0.0)
while the stack was 'ok' with no reason.
Now such a tick returns **None** (still a stop: the stage reports `no_reading`). `clearance_why(now)` gives the reason
(e.g. "fail-closed: costmap_unhealthy"). The autonomy loop logs it once per change as the event `clearance_state` {state, why}.
With `RunnerClearance(runner, clock)` as the distance source, the status `obstacle.warning` carries the same text.
A MEASURED obstacle at the body (costmap/camera) still reads 0.0 and stops. The memory deliberately keeps latching a measured 0.0.
The robot's lidar sources (`LidarDistance`, the separate guard's `GuardClient`) never produced a fail-closed 0.0: they return None
(GuardClient with a reason), and LidarDistance never reports below its 0.4 m min_range, so this path could not happen there.

Camera self box (autonomy.yaml `camera_self_box`): the lower edge went from 0.40 to **0.15 m** (upper edge stays 0.9) for the sim's residual
hand/forearm points at z 0.20-0.37. The box now tests the same height the costmap uses: min(fitted floor, IMU-aligned).
Before, 14 hand points at costmap height 0.84-0.86 were kept because their fitted-floor height was above 0.9.
TRADE-OFF: something floating 0.15-0.9 m above the floor within 0.45 m ahead (a shelf, a table edge) is not seen by the camera.
A box standing on the floor still stops the robot via its 0.12-0.15 m strip, and so does a low 0.3 m box 0.5-0.6 m ahead. The lidar is separate.
Validation: z_lo >= 0.15 and above `costmap_min_obstacle_z_m`.

## Review P6 fixes (2026-11-28)

- **HIGH-1 facing file without a deploy identity:** with `groot.deploy_identity proc`, if the file has a `yaw0` but no deploy identity (a file from
  an older package, or one written under `deploy_identity none`), the reference is UNKNOWN and ARM is refused: "facing state file has no SONIC
  deploy identity ...: restart the SONIC deploy, then serve --deploy-restarted, then ARM". The saturation fault only bounds the turn to the
  clamp lead (0.5 rad) when the frame is CORRECT. With a wrong frame the deploy may still complete the offset (up to pi), which is why every
  unchecked reference is refused. Install step: `rm -f ~/g1_runs/facing_state.json` before the first session of this package.
- **HIGH-3 two deploys:** `find_deploys()` lists every match. `find_deploy()` raises `MultipleDeploys` for more than one, and ARM is refused
  with "2 SONIC deploys are running (pids A, B) ...".
- **MEDIUM-3 young deploy after --deploy-restarted:** at the ARM after the flag, the deploy process must be under 10 min old
  (`max_restart_age_s`, from /proc/uptime + its start ticks) and must have started after the previous facing file's `wall` stamp.
  If its start time cannot be read, ARM is refused.
- **HIGH-2 obstacle memory and turning:** a turn releases a direction's memory only when the MEASURED net turn (IMU yaw, fed by the runtime as
  `measured_yaw`) has taken the remembered point out of the corridor: |turn| >= pi/2, or rem * sin|turn| > 0.45 m (`memory_clear_lateral_m`).
  A memory at 0.32 m therefore needs a quarter turn, and one at 0.65 m about 0.77 rad. With no fresh IMU yaw there is no turn release at all.
  Commanded turning never counts. The turn_memory slow turn is allowed only when the remembered distance is >= 0.40 m
  (`turn_memory_min_m`). Closer than that, turning is blocked, and the status warning says how to get out: back away (S), CLEAR MEMORY while
  standing, or move the robot by hand / with the remote. Pre-existing limit (spotter rule): the live lidar reading drops x < 0.4 m (min_range),
  so with NO memory a pure turn next to a post / person closer than 0.4 m passes.
- **MEDIUM-2 travel counting:** travel TOWARD a remembered obstacle shrinks it at any commanded speed > 0.02 m/s. This is conservative, and it
  covers `walk_hysteresis`, where SONIC really walks at 0.1-0.3 m/s. Releases by motion (backing away, the walked-then-expired timer) count
  only walking speeds. The CLI sets `walk_min_mps = max(0.3, groot.min_walk_speed, walk_hysteresis.start_speed if enabled)`.
  The review probe (memory 0.62 m, 0.2 m/s held 10 s) now stops at the stop distance.
- **MEDIUM-1 CLEAR MEMORY:** refused (HTTP 409) while armed with a non-zero target / ramp / command or a held key.
  After a clear while armed, a released heartbeat is needed before motion, like after STOP.
- **MEDIUM-4:** the camera self box is NOT applied in approach mode (pick docking); there the arm-skeleton mask (measured joints) applies.
- **LOW-1:** `obstacle_stage.mode: stopdist` needs an explicit `stop_table`. Above the last table speed the brake distance is extrapolated
  (the larger of the last segment's slope and v^2 scaling), never clamped.
- **LOW-3:** `groot.deploy_identity none` (bench only) prints a WARNING at start, logs `deploy_identity_off`, and shows
  "DEPLOY IDENTITY CHECK OFF" in the controller preflight text and `deploy_identity: off` in the controller status.
- **LOW-4 gantry note:** on the gantry the robot cannot turn, so the facing lead stays saturated after a turn key is released. The saturation
  fault then fires after 1 s (stand hold). This is fail safe; expect it in gantry tests.
- **LOW-5:** status `heartbeat_seq_dropped` lists the clients that stopped sending `seq`. They are still accepted and logged, but not rejected.
- **LOW-9:** `RunnerClearance` is not wired on the robot path. The robot's runtime stage uses the lidar sources (`LidarDistance` /
  `GuardClient`); the runner clearance is the stage's source only in the sim.

## Lidar self-hits of the hands and the floor-fit flapping (2026-11-28, sim c2g g1-g3)

**What the sim showed.** Under SONIC the arms hang forward, and the lidar sees the robot's OWN hands: lidar hits at 0.30-0.38 m ahead,
|y| 0.14-0.27 m, z 0.6-1.36 m, within a Dex3 hand extent (~0.16 m) of the index-finger links. The runner's 0.10 m arm mask is smaller
than the hand.
- C1#0: a constant 0.46-0.53 m reading gives a cap of 0.139 m/s, which is below SONIC's 0.3 dead band, so the robot stood IDLE for 45 s.
  The reading came from the runner's clearance (camera / costmap / lidar / memory). The per-tick source was not logged then; it is now (below).
- C5#1: a 0.07 m reading blocked a turn.

**Self-hit mask (`nav/self_bands.py`).** Body-frame side bands `(x_min, x_max, y_inner, y_outer, z_min, z_max)`, applied to |y| on both sides,
lidar points only. Default hand band: x 0-0.55, |y| 0.12-0.35, z 0.45-1.40. Validation refuses any band with y_inner < 0.10, so a wall or a pole
on the centre line is always seen.
**TRADE-OFF:** something at |y| 0.12-0.35 within 0.55 m ahead and 0.45-1.4 m high is invisible to the lidar while it is inside the band:
a thin pole beside the path, a table corner, or a person's leg. On the real head lidar the part of a leg below 0.45 m is in the blind
zone at 0.5 m, so a leg there is hidden too. It is seen once farther than 0.55 m, and the obstacle memory then keeps it.
- **Runner lidar path (autonomy / click-to-go, sim and robot):** ON in autonomy.yaml (`runner.lidar_self_bands`). The runner has no 0.4 m
  min_range, so the Isaac hits at 0.30-0.38 m reach it.
- **Teleop path on the robot (go.sh `--sensors`: inline LidarDistance or the separate guard):** shipped default = OFF (`Corridor.self_bands = ()`).
  What it does today: points closer than 0.4 m (`min_range`) are dropped, which removes every hand hit Isaac saw (x <= 0.38).
  A real hand return at x 0.4-0.55 m would read 0.40-0.55 m. Ramp mode caps that to 0-0.18 m/s, below the 0.3 dead band, so W would not
  walk. I did not turn the mask on for teleop, because nothing shows real returns there and the mask would hide a leg or pole beside the
  robot. Monday step 1 decides.

**Monday step 1 ("guard shows clear with nothing ahead") now catches a self-hit.**
- Status `obstacle_source` (separate guard: `GuardClient.peek()`) shows:
  - `nearest` {distance, heading_deg}: the nearest corridor reading over the -45..45 deg bins;
  - `near_point` [x, y, z]: the point behind the straight-ahead reading;
  - `near_side`: left / right / centre (|y| < 0.12);
  - `self_masked`: points removed by the bands.
- With the robot standing in open space (arms in the SONIC pose), the guard must read `inf`. A finite reading with `near_point` at x 0.4-0.55,
  |y| 0.12-0.35, z 0.45-1.4 and `near_side` left/right is the robot's own hand. Then set `obstacle.self_bands: [[0.0, 0.55, 0.12, 0.35, 0.45, 1.40]]`
  for the guard (snippet in requests_for_robot_code.md) and repeat step 1.
- Runner path: `obstacle_source.parts` lists camera_obstacle / camera_drop / costmap / lidar / result / lidar_hit / grace every tick.

**Floor fit `ground_not_ok` flapping.** Root cause in the sim: `sensor_mounts.yaml pelvis_height_m.sim` is 0.72, measured under the
STAND-IN policy, but SONIC stands at 0.788. The ground-referenced perception therefore puts the floor 0.068 m off its prior. The fit allows
`max_plane_offset` 0.05 plus tilt * x_near.
- Synthetic check with the down camera: offsets of 0.00-0.05 m never fail; 0.06 m fails 55 of 60 ticks with 10 flips (the sim's pattern);
  0.068 m always fails.
- Fix (1), the cause: a new `pelvis_height_m.sim_sonic: 0.788`. The sim must call `mounts.autonomy_overrides("sim_sonic")` for SONIC sessions
  (request filed).
- Fix (2), robustness: a floor-fit hysteresis (`runner.ground_fail_ticks` / `ground_recover_ticks`, 3 / 3 in autonomy.yaml, class default 1 / 1).
  It fails closed after 3 bad fits in a row and recovers after 3 good ones. A bad tick inside the grace uses the last good distance,
  shrunk at 0.5 m/s, and never larger. The fit thresholds are unchanged.
- **Real robot:** `pelvis_height_m.robot` 0.78 is an UNMEASURED placeholder. If the real SONIC stands at ~0.79 the margin is fine (0.01 m),
  but a 0.06 m error gives the same flapping. Note also that the lidar guard's plausibility uses floor returns |z| <= 0.08, so the same error
  can make the guard fail closed. **Measure the standing pelvis height on Monday** (tape to the floor; or the deploy's base height)
  and put it into `pelvis_height_m.robot`.
