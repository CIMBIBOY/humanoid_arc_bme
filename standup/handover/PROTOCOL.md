# Hand-over protocol: get-up controller -> GR00T SONIC deploy (G1 29 DoF + Dex3)

Status: SIMULATION ONLY (Isaac physics, the real deploy binary). Nothing here has been tried on the robot. Numbers marked
"measured" come from standup_overnight/handover/results and experiments.md hf1-hf3; everything else is reasoning.

## 0. Why the stock deploy cannot take over a standing robot (measured)

- The stock INIT ramp (`g1_deploy_onnx_ref.cpp` InitControl) recomputes its target from the joint angle measured at EVERY tick:
  target = q_now*(1-r) + default*r. The stiffness is therefore r*kp: about zero at the start, full only after 3 s.
  A robot hanging on a gantry does not care. A standing robot folds at the knees.
- Measured: 0 of 18 valid trials survived (default pose, knees +0.1 rad, 3 deg lean, 0.2 rad/s joint speed). Each robot had been
  held perfectly until the deploy's first command. The robot fell 1.0-2.7 s after that command, before Init Done (3 s).
- Measured: a joint PD hold with SONIC's own gains, root free, also falls (1.4 s). The physics behind this is simple.
  - SONIC's ankle stiffness is 28.5 N m/rad per ankle.
  - Gravity's toppling stiffness about the ankles is about 240 N m/rad.
  - So no phase of PD hold alone (the INIT ramp or WAIT_FOR_CONTROL) can keep a free robot up for more than about 1 s.
  - The SONIC policy must be running within about 1 s of the get-up controller letting go.
- Measured: stock deploy with the root HELD until Init Done and the start message sent at Init Done survived 4 of 4 valid trials.
  This is a rigid hold, i.e. a gantry. A person's hold is softer and was not simulated.

## 1. Order of events (patched deploy, `sonic_standing_start_v3.patch`, fail-closed)

| t | who | what |
|---|---|---|
| before | operator | Robot lying, power on. The get-up process owns rt/lowcmd. The vendor sport mode is released (MotionSwitcher ReleaseMode) by the get-up process, so the deploy's ReleaseMode loop does nothing (no 5 s sleep). |
| -60 s or earlier | orchestrator | `rm -f $GATE`, then start the deploy with `SONIC_START_GATE_FILE=$GATE SONIC_STANDING_START_RAMP_S=0.5` (zmq_manager input). At once (before DDS, before the model load) it prints `[standing-start] config: ...` (the three SONIC_* values) and `[standing-start] mode: standing start, INIT ramp 0.500000 s, gated`. A missing or invalid value prints `[standing-start] ERROR: ...` and exits with code 2, nothing sent. Then it loads the models and prints `[start-gate] loaded; NO rt/lowcmd until ... AFTER this line`. It sends NOTHING while it waits. While waiting it checks the pose continuously and writes `pose-ok` / `pose-bad: ...` to stdout and to `$GATE.status`. Model load: about 25 s on the workstation (measured), Jetson UNKNOWN: measure it. |
| | orchestrator | Do not run the get-up until the `loaded` line is seen, so the deploy is ready before the robot stands. |
| 0 | get-up | Get-up runs. On finishing it holds the stand (its own balance). |
| G | orchestrator | "Get-up finished" check (section 2) holds continuously for 0.5 s AND the LAST line of `$GATE.status` is `pose-ok` (every joint within 1 rad of SONIC's default angles, rt/lowstate younger than 50 ms). |
| G+0 | get-up | Stops publishing rt/lowcmd. Its last command stays in the motors (UNVERIFIED on the G1: in the simulator it is held 0.1 s, then passive). |
| G+<=10 ms | orchestrator | `touch $GATE`. The deploy re-checks the newest sample (a stale one is retried for at most 20 ms; a joint more than 1 rad off is never retried). Bad: `[standing-start] ERROR: pose at the start: ...`, `refused: ...` in `$GATE.status`, exit code 3, NOTHING sent: the get-up must resume holding at once (section 4). Good: it captures the angles, computes the first INIT command before any thread exists, then starts the threads; the first rt/lowcmd follows within one 2 ms writer period. Then `[start-gate] open: control threads started` and `open` in `$GATE.status`. |
| G+first cmd | deploy | `[standing-start] pose captured, largest distance from default X rad (joint J): INIT ramp 0.5 s from these angles`: full SONIC gains, ramp from the captured angles to the default angles. |
| at once | orchestrator | ZMQ `command {start:1, stop:0, planner:1}`, re-sent at 10 Hz for 1 s; planner `IDLE`, movement 0, facing (1,0,0) at 20 Hz. The deploy enables and initialises its planner during the ramp. |
| +0.5 s | deploy | `Init Done`, and the latched start moves it to CONTROL on the next tick: `transitioning to CONTROL state`. The SONIC policy balances from here. |
| +0.5..10 s | orchestrator | Stand/idle. Watch the abort conditions (section 4). After 10 s stable the normal stack may arm. |

The order matters, for two reasons.
- Two processes must never publish rt/lowcmd at the same time. With the gate, the get-up stops first and the deploy starts second, at a moment the orchestrator chooses.
- Without the gate, the deploy starts publishing at a moment you cannot predict (end of model loading), so the get-up controller would have to watch rt/lowcmd for a foreign publisher.

## 2. "Get-up finished": the signal and the thresholds

The get-up process may also announce "done, holding" (for example a file or ZMQ message), but the orchestrator decides from rt/lowstate alone.
- These are signals the robot really has: joint angles and speeds, and the pelvis IMU quaternion and gyro.
- There is no ground truth on the robot.
- Implemented in `handover_common.FinishedCheck`. All of the following must hold continuously for 0.5 s:

<!-- gate-table:begin (generated by runner/gate_spec.py --update-docs; do not edit) -->
| signal | limit | why |
|---|---|---|
| IMU tilt (pelvis z axis from vertical) | <= 3 deg | measured, patched deploy, forward lean at the hand-over: 3 deg 4/4 survive; 4.5 deg swings to 22-28 deg; 6 deg 0/3 (hf2, hf5) |
| gyro norm | <= 0.25 rad/s | the robot is not swinging |
| largest joint speed, EMA 0.2 per 50 Hz tick (about 0.09 s), legs + waist | <= 0.3 rad/s | measured with the patched deploy, all joints moving at the hand-over: 0.2 rad/s 4/4, 0.6 rad/s 3/3 (hf2, hf5). Raw (unfiltered) |dq| is not the definition: a still, pinned robot shows 0.1-0.38 rad/s of encoder jitter and a raw 0.25 never passed |
| largest joint speed, the same EMA, arms | <= 0.6 rad/s | as above |
| pelvis height from FK (joint angles + IMU, feet assumed flat; `getup_runner.estimate_height`) | >= 0.70 m | SONIC's default angles read 0.757 m, knees +0.1 rad 0.746 m, all joints zero 0.792 m. Within 7 mm below the MuJoCo collision geometry's true height for legs within +-0.15 rad (the old harness FK read up to 39 mm too low) |
| largest leg joint distance from SONIC's default angles | <= 0.15 rad | = dq limit x ramp 0.5 s: the deploy's ramp moves a joint this far away no faster than the gate lets it move already |
| largest waist joint distance from SONIC's default angles | <= 0.15 rad | same rule (legs + waist dq limit) |
| largest arm joint distance from SONIC's default angles | <= 0.3 rad | same rule (arm dq limit 0.6 x 0.5 s). MuJoCo v9, 184 gate-reaching episodes: arms at most 0.058 rad, waist 0.018, legs 0.052 |
| all of the above held continuously for | 0.5 s | then the next 50 Hz tick opens the gate |
| silence limit after the touch | 80 ms after the runner's LAST command (= 60 ms after the touch) | if the deploy has not written by then the runner takes back over; the simulator's motors go passive 0.1 s after the last command |
<!-- gate-table:end -->

## 3. What the orchestrator checks before opening the gate

1. The deploy is alive and its log shows, in this order: `[standing-start] config: SONIC_START_GATE_FILE=$GATE SONIC_STANDING_START_RAMP_S=0.5 ...`, `[standing-start] mode: standing start, INIT ramp 0.500000 s, gated`, and `[start-gate] loaded`. The gate file did not exist before that line (`rm -f $GATE $GATE.status` first).
   - Treat a MISSING `mode: standing start` line as a failure. With none of the variables set, the deploy runs the stock ramp, which collapses a standing robot (measured 0/18).
2. The deploy was started with both variables. The v3 patch refuses (exit 2) a gate without a valid ramp. Still check `/proc/<pid>/environ`, because sudo or deploy.sh can drop variables.
2b. The LAST line of `$GATE.status` is `pose-ok`. It flips to `pose-bad` on a joint more than 1 rad off or a lowstate gap of 50 ms or more. Read the last line, not "ever saw pose-ok". `pose-ok` checks ONLY the joint distance and the lowstate age. It also shows while the robot lies flat, so it never replaces the section-2 check. Measured in Isaac with v3 (hs_v3_test): 5/5 hand-overs PASS; r7's twisted stance gave pose-bad before the gate and exit 3 at the gate, with nothing sent.
3. The section 2 check is true for 0.5 s.
4. No foreign rt/lowcmd publisher.
5. The ZMQ link to the deploy is connected. The planner messages are already flowing (IDLE) before the gate opens.
6. The get-up process confirms it has stopped publishing.
7. A person stands ready (rope or gantry for the first real trials, section 5).

## 4. Abort conditions and what happens on abort

| when | condition | action |
|---|---|---|
| before the gate | get-up not finished in 60 s, or the check flickers | Do NOT open the gate. The get-up controller stays in charge (retry or lie down by its own logic). |
| before the gate | deploy exited (code 2 = configuration error: `[standing-start] ERROR` in the log, `config-error` in `$GATE.status`), or no `loaded` line | Do not open the gate; get-up stays in charge. Fix the variables and restart the deploy. |
| before the gate | last `$GATE.status` line is `pose-bad: ...` | Do not open the gate. The stance is too far from SONIC's default (for example r7's twisted hip, -2.4 rad); the get-up must stand properly first. |
| 80 ms after the runner's LAST command (= 60 ms after the touch) | no rt/lowcmd from the deploy | The deploy is dead: nobody is commanding the robot. The get-up controller must take back over at once. |
| at once (the runner reads the log every tick in the window) | deploy exited with code 3 (`refused: ...` in `$GATE.status`) | The pose went bad between `pose-ok` and the gate (a race). The deploy sent NOTHING. The get-up must resume holding at once: it is the same situation as "no rt/lowcmd" above. v3 no longer falls back to the stock ramp in any case. Chosen on purpose: sending a damping command instead would drop a standing robot (hf4). |
| before the gate | rt/lowstate had a gap > 20 ms in the last 0.5 s (S4) | Do not touch the gate yet; the deploy refuses a sample older than 50 ms and is then gone. The get-up keeps balancing; the gate waits until the gap has left the 0.5 s window. |
| before the gate | a writer appears on rt/lowcmd although the gate was never touched (S3: a deploy started by hand) | The runner stops publishing (never fights a writer), exit 4, alarm `unexpected_writer`. It is NOT a hand-over. Only with no gate file at all (stock deploy, path B, section 5) is the first foreign writer the expected hand-over. |
| ramp time + 0.10 s (0.60 s) after SONIC's first command | no `transitioning to CONTROL state` in the log (the old "gate + 1.5 s" is gone: the deploy's ramp is read from its own `mode:` line, CONTROL follows `Init Done` at the next tick) | Alarm `no_control` (exit 5). The runner sends nothing; see "after the release" below. |
| from the release, every tick | IMU tilt > 20 deg or FK height < 0.6 m for 3 ticks (60 ms) | Alarm `post_release_fall` (exit 5). Read only, see "after the release" below. |
| from the release | no new rt/lowcmd for 0.5 s; no rt/lowstate; `[ERROR] Safety check failed` in the deploy log; no `pose captured` line before SONIC's first command (the writer is not our gated deploy) | Alarms `writer_stalled`, `no_lowstate`, `deploy_safety_stop`, `writer_not_gated_deploy`. Read only. |

**After the release (S2).** The one-writer invariant: from the first foreign rt/lowcmd the runner NEVER publishes again (`send()` drops everything in RELEASED and counts it in `sent_after_release`; a test spies on the publisher). The runner may only have commanded again if SONIC had provably never sent, which is the take-back inside the 80 ms window and nowhere else. After the release the runner keeps watching, read only: the deploy's log (`Init Done`, CONTROL line, safety stop), rt/lowcmd arrival, rt/lowstate. A violation sets exit code 5 and a loud alarm (status file `alarms`) for the operator, who has the frame. The only action on the robot is the deploy's OWN stop (ZMQ `stop=1`, sent once, through the starter we started), and only when the robot is DOWN (tilt > 60 deg or height < 0.4 m for 0.5 s) and only for a deploy whose gate we touched: it is the same stop `O` would give, on a robot that is already on the floor. An upright or tilting robot is never given a stop: the stop is damping, damping is a fall.

**On a fall during the hand-over:**
- Recommended: do NOT press `O` (damping) while the robot is still upright or merely tilting. Leave the SONIC policy running.
  - It is the only balancing controller active.
  - In the simulator SONIC recovers from tilts of 5-25 deg after the hand-over (measured: max tilt 5.6-24 deg among surviving runs).
  - Damping (kp 0, kd 8 on every joint) makes a standing robot fold at once from full height. Nothing then slows the fall except the damping. The hands and arms (Dex3) are not protected. Damping is a fall, not a recovery.
- Use damping (or the vendor L2+B) only once the robot is down: IMU tilt > 60 deg or height < 0.4 m, for 0.5 s. That stops the policy from flailing on the floor, which loads hot motors and the hands.
- Then decide: lie it flat and run the get-up again (one retry; watch motor temperatures).
- For the first real trials the right abort is mechanical: a slack rope or gantry that catches the robot at > 15 deg.
- Measured in the simulator (experiments.md hf4, N=3): the deploy's stop (= `O`) given to a robot SONIC was holding still makes it
  topple like a plank. Tilt passes 30 deg at 0.65 s, the pelvis is on the floor at 1.1-1.25 s, and it lands on its back or front
  at 93-130 deg. Damping therefore does not lower the robot; it drops it. What the real motors do after the deploy exits is UNVERIFIED.

## 5. Without the patch (stock deploy): the only safe hand-over

- The robot must be HELD (gantry, or rope plus a person on the shoulder handle) from the moment the get-up controller stops until Init Done. That is about 3 s plus the model load, if the deploy is started only after the get-up.
- Send the ZMQ start message during INIT. It is latched, and the planner initialises meanwhile. The policy then starts on the tick after Init Done, with no wait.
- Measured with a rigid hold until Init Done: 4 of 4 valid trials survived. No balance exists before that point: release the hold only after `transitioning to CONTROL state`.

## 6. Where it runs: the runner and the deploy on the SAME host (the Jetson)

This is a hard requirement (SWITCH_REVIEW B1), not a preference. The gate is a file (`touch`) and the status file and the deploy log are read from disk, the deploy's `/proc/<pid>/environ` and command line are checked, and the take-back window is 80 ms: none of that works across machines (a network file system adds latency and caching; a remote deploy cannot be inspected).
* Run the runner in `tmux` on the Jetson (`ssh unitree@<jetson>`, `tmux`), `--iface` = the robot's own network port there (eth0 on the PC2/Jetson, to be confirmed on the day with `ip a`), not a laptop link.
* The deploy is started on the same Jetson with `--zmq-host 127.0.0.1 --zmq-port 5556`. The runner's ZMQ start sender binds 127.0.0.1 only (`--sonic-zmq-bind`), and refuses a non-loopback bind, a gate file on a network file system (nfs, cifs, sshfs...), a deploy whose command line has another `--zmq-host` or port, and a deploy that exits before its `loaded` line (no 600 s wait). The refusal text says "the runner and the deploy must run on the SAME host" and the wait-timeout message names this host.
* Assumed on the Jetson (JetPack, aarch64, Python 3.10.12; measured in `runner/tests/test_topology.py`): only stdlib, numpy, pyyaml, pyzmq and unitree_sdk2py are imported by the scripted runner (onnxruntime only for the RL runner); all runner files parse as Python 3.10; one control tick costs 0.37 ms median / 0.49 ms max on the workstation, and the test requires that even 8x slower would stay below 40 ms. NOT measured on the Jetson itself: do `getup_scripted.py ... dry-run` there first and read `compute_ms` in the summary.

## 7. Build on the robot (Jetson, the deploy's own build)

The deploy on the robot is NVIDIA's `gear_sonic_deploy`, built with `just build` (that is what `deploy.sh` runs; CMake, TensorRT, CUDA from JetPack). See day1/INSTALL_CHECKLIST.md for the paths (`SONIC` = the gear_sonic_deploy folder on the Jetson).

```bash
cd $SONIC
cp src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp ~/g1_deploy_onnx_ref.cpp.orig      # keep the original
cp target/release/g1_deploy_onnx_ref ~/g1_deploy_onnx_ref.orig                            # and the original binary
cd ..   # the folder that CONTAINS gear_sonic_deploy (the patch paths start with gear_sonic_deploy/)
patch -p1 --dry-run < sonic_standing_start_v3.patch && patch -p1 < sonic_standing_start_v3.patch
cd $SONIC && just build                       # or: cmake --build build -j4 (same as deploy.sh step 3)
strings target/release/g1_deploy_onnx_ref | grep -c "pose-ok"            # >= 1: the v3 (fail-closed) binary
# dry rehearsal, robot lying and held by nothing that matters, NO gate touch:
SONIC_START_GATE_FILE=/tmp/sonic_gate bash deploy.sh ...     # must print [standing-start] ERROR ... exit code 2 within 1 s
```

- v3 replaces `sonic_standing_start.patch` (v1). It has 143 added lines and was reviewed twice by Sonnet (no blocker in the second review). What it does:
  - parses and validates all SONIC_* variables first, and echoes them;
  - exits 2 on any configuration error and 3 on a refused pose, never sending a command;
  - checks the pose continuously at the gate;
  - computes the first INIT command before the threads start.
- Exit codes for the runner: 2 = configuration error or gate timeout, 3 = pose refused at the gate. In both cases nothing was sent.
- `_Exit` skips the keyboard handler's terminal restore: run `reset` in that terminal if the echo is off.
- MotionSwitcher `ReleaseMode` still runs before the gate. That is harmless when the holder is our lowcmd runner, which already needs the vendor modes released, because `CheckMode` then reports no mode. Do NOT use the patched deploy while a vendor mode (sport or locomotion) holds the robot.

- The patch is made against the upstream file at GR00T-WholeBodyControl commit 1e1ec4f.
- If the robot's tree has local changes, `--dry-run` tells you. The hunks touch only the includes, one member block, InitControl and the lines before `// create threads`.
- No SONIC_* variable set = stock behaviour, so the normal hanging start is unchanged. With the gate set, the ramp variable is mandatory.
- To run with the patch, add the env vars to the deploy start, for example:
  `SONIC_START_GATE_FILE=/tmp/sonic_gate SONIC_STANDING_START_RAMP_S=0.5 bash deploy.sh --input-type zmq_manager --zmq-host 127.0.0.1 real`.
  - Check that deploy.sh passes the environment through to `just run`. It does unless it uses `env -i` or sudo; with sudo use `sudo -E` or `sudo env VAR=...`. UNVERIFIED on the robot.
- Optional `SONIC_START_GATE_TIMEOUT_S=<s>`: the deploy exits with code 2 (having sent nothing) if the gate is not opened in time.
- Gate pitfalls (from the Sonnet review):
  - A touch BEFORE the `loaded` line is ignored. Touch only after it.
  - A file with a future mtime opens the gate early: delete it first.
  - Ctrl-C during the wait is safe: nothing has been sent.

## 8. Files (standup_overnight/handover/)

| file | what |
|---|---|
| `sonic_standing_start_v3.patch` | The CURRENT deploy patch (fail-closed, 143 added lines, Sonnet-reviewed twice, generator `../deploy_copy/patch_work/apply_standing_start_v3.py`). The deploy copy is built from it. |
| `sonic_standing_start.patch` | OLD v1 (falls back to the stock ramp on errors): do not use. Diff against upstream 1e1ec4f. Reviewed twice by Sonnet; the review findings are fixed. |
| `../deploy_copy/` | Patched COPY of gear_sonic_deploy (`build_copy.sh`, `patch_work/apply_standing_start.py`). The original tree is untouched. |
| `free_start_sim.py` | Task-1 experiment. The robot is placed standing (variants default/knee/lean/vel, `--scale`) and held until the deploy's first command, then free. `--ramp`, `--pin`, `--start-at`, `--stop-at` options. |
| `handover_sim.py` | The harness: lying -> get-up plug-in -> finished check -> gate -> SONIC idle -> PASS/FAIL. Plug-ins: `getup_teleport.py:make` (stand-in), `getup_onnx.py:make` (agent 1's policy, env GETUP_POLICY). |
| `getup_v3test.py`, `getup_r7stance.py` | Stand-ins: 5 teleport trials then r7's twisted stance (the v3 refusal test); r7's final stance from its eval. |
| handover_sim.py options | `--check-override JSON`, `--match-policy` (USD PhysX collision variant + the policy's armature/effort/self-collision), `--dc-motor`, `--effort-limits`. Each trial records `deploy_exit`, `gate_status`, `status_before_gate`, `deploy_standing_start`. |
| `handover_common.py` | Gains, default angles, FK height (runner scale), FinishedCheck thresholds. |
| `run.sh NAME SCRIPT "args"` | Guarded launcher. Env: MEM, CORES, TMO, WAIT, DEPLOY. Results go to results/NAME.json. |
| `summ.py`, `plot_runs.py` | Per-trial summary with a validity flag (real-time check), and the height/tilt plots in plots/. |

Run the harness with the real policy (guarded, one Kit process):

```bash
cd /var/lib/sim-cache/work/standup_overnight/handover
MEM=12 CORES=6 WAIT=5400 DEPLOY=/var/lib/sim-cache/work/standup_overnight/deploy_copy/gear_sonic_deploy \
GETUP_POLICY=/var/lib/sim-cache/work/standup_overnight/policy/onnx/standup.onnx \
./run.sh hs_policy_back handover_sim.py "--n 5 --pose back --getup $PWD/getup_onnx.py:make --getup-timeout 20 --stand 10"
```
