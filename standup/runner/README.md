# Get-up runner (robot side)

`getup_runner.py` runs an ONNX get-up policy on the real G1 over the same DDS path as the repo's `runtime/io/unitree.py`
(`rt/lowstate` in, `rt/lowcmd` out, unitree_sdk2py, MotionSwitcher release like the SONIC deploy). It stops sending the
moment SONIC's deploy starts writing `rt/lowcmd`. **Nothing here has run on a robot.** For the order of use on 2026-12-12,
see `ROBOT_TEST_PLAN.md`. Aligned at 04:30 with agent 2's final `handover/PROTOCOL.md` (finished check, no damping of an
upright robot) and agent 1's EMA 0.4.

**The current policy (`policy/onnx/standup.onnx`, r2 iteration 693) is PROVISIONAL and fails the full simulated chain 0/9;
`run` refuses it except with `--ramp-only` (it reads `standup_meta.json`).**

| file | what |
|---|---|
| `getup_runner.py` | the runner (one file, numpy + yaml; onnxruntime for the policy; unitree_sdk2py only for the robot modes) |
| `getup_scripted.py` | SCRIPTED mode: the scripted agent's keyframe player (`../scripted/player_core.py`, imported) on this runner; replaces `scripted/getup_runner_scripted.py` and its stale base |
| `layout_scripted_g1.yaml` | layout for the scripted get-up; pins `getup_v9.npz` by sha256 (v8 hash in a comment) |
| `sonic_start.py` | gate-triggered ZMQ start sender for the SONIC deploy, and the deploy environment check |
| `sim_closed_loop.py` | MuJoCo closed loop of the scripted mode (scripted agent's simulator; run guarded) |
| `layout_standup_g1.yaml` | layout for agent 1's policy, copied from their training code (`policy/standup/robot_params.py`, `env_cfg.py`, `mdp.py`) |
| `tests/` | 193 pytest tests (scripted mode and ZMQ sender included): layout, limits, watchdog, e-stop decisions, finished check, full replay flow, gate, ONNX loading, CLI, policy refusal |
| `ROBOT_TEST_PLAN.md` | staged plan for the robot day, with go/no-go criteria |
| `STATUS.md` | progress log |

Run the tests: `/var/lib/sim-cache/work/venvs/bme_test312/bin/python -m pytest -q tests` (193 pass; with the system
python3 the tests that need onnxruntime or pyzmq are skipped: 186 pass, 7 skipped).

## Modes

```
getup_runner.py check   --layout L.yaml                                # load the policy, check its size, time inference
getup_runner.py record  --iface eth0 --seconds 10 --out ls.npz         # READ ONLY: save lowstate (500 Hz) for replay
getup_runner.py dry-run --layout L.yaml --iface eth0 [--seconds 20]    # READ ONLY: everything except sending (no publisher exists)
getup_runner.py replay  --layout L.yaml --replay ls.npz [--keys 3:x]   # no robot: open-loop replay; the robot does not react
getup_runner.py run     --layout L.yaml --iface eth0 --allow-lowcmd [--ramp-only | --no-handover]
                        [--sonic-gate-file G --sonic-log sonic.log] [--status-file status.json]
getup_runner.py summary --log run.npz                                  # what happened, torques, clamps, temperatures
```

`run` refuses unless: lowstate arrives at 100/s or faster, ankle mode PR, every joint inside its range (+0.1 rad), motor
temperature below 75 C, no motor error bits, the robot lies (tilt > 60 deg) face up (`start.orientation`), remote B not
held, no SONIC process on this machine, and no other `rt/lowcmd` writer once the vendor mode is released. Without
`--ramp-only` it also refuses a policy whose `<name>_meta.json` is missing, unreadable or marks it provisional, a layout
without `policy_sha256:`, and any file whose sha256 differs from it. `check` prints the hash and "robot use: allowed /
REFUSED". Then you type `getup`.
It releases the vendor motion mode (as the SONIC deploy does), checks again for 0.5 s, and starts.

Every run writes `getup_<mode>_<time>.npz` (or `--log`): per tick the lowstate (q, dq, tau_est, quat, gyro, acc, tick,
temperature, remote buttons, sample age), estimated height, feet difference, tilt, policy target, action, the command (q, kp, kd,
whether it was sent), predicted torque, compute time, the count of other `rt/lowcmd` messages; `meta` holds the events,
the fault, the exit code and how often each clamp hit. A log is also a valid `--replay` file.

Exit codes: 0 handed over (also after an operator stop in a standing hold), or a planned stop (--ramp-only, --no-handover), or a dry run without a fault, 1 refused before start, 2 e-stop, 3 exception
in the loop, 4 another program wrote `rt/lowcmd` before the get-up was done.

## Safety behaviour (for review)

**Phases.** PRECHECK -> RAMP (2 s: targets = the pose measured at start, kp 0 -> layout kp, kd 8 -> layout kd, so nothing
should move) -> POLICY -> (done) HOLD_FOR_SONIC (the get-up policy keeps balancing) -> GATE_OPEN (protocol gate check
held: stop sending, touch SONIC's start gate) -> RELEASED (SONIC's first `rt/lowcmd`; keep logging lowstate 10 s) -> exit.
If SONIC sends nothing within 0.1 s of the gate, back to HOLD_FOR_SONIC with the policy.
With `--no-handover` the runner goes to POLICY_HOLD at done (policy keeps balancing, no gate, waits for the operator).
There is no stiff "statue" hold of a standing robot: agent 2 measured in Isaac (STATUS 01:10) that a PD hold at the default
pose with SONIC's gains lets a free G1 fall in about 1.4 s, so only a balancing policy keeps a standing robot up.

**What is sent.** Only q, kp, kd per motor (dq = 0, tau = 0, mode 1, mode_pr 0, mode_machine copied from lowstate, CRC),
29 body motors. The Dex3 hands are never commanded.

**Per-step clamps, in order:** raw action clip (layout, 5.0) -> EMA smoothing as in training (0.4, agent 1's r2 on) -> joint range minus
0.02 rad -> target rate 10 rad/s (0.2 rad per 50 Hz tick) -> predicted torque `kp (q_t - q) - kd dq` within the effort limit
(the target is moved so that it is exactly at the limit) -> joint range again -> finite check (else: damping). Range and
effort tables are SONIC's `g1_29dof.xml` (a test checks them against the file); the repo URDF differs on the waist ranges
and the hip roll effort, see Open questions.

**Watchdog (each tick, before anything is sent):**

| trigger | threshold |
|---|---|
| lowstate stale | newest sample older than 0.1 s |
| lowstate tick frozen | `tick` unchanged for 0.1 s |
| loop overrun | one period > 3 x dt (60 ms), or three in a row > 2 x dt (40 ms), or a tick's compute time > 2 x dt (one scheduler hiccup must not drop a half-risen robot). The log stays in memory and is written at the end, so saving cannot stall the loop. |
| joint out of range | measured q beyond the range +- 0.1 rad |
| joint speed | > 0.9 x the motor's speed limit on two ticks in a row (one raw encoder sample does not trip; non-finite trips at once) |
| IMU | quaternion or gyro non-finite, or quaternion norm outside 0.5-1.5 -> `nonfinite` (before: a NaN read as tilt 0) |
| motor temperature / error bits | >= 75 C / any bit set (meaning of the bits unknown; same rule as the repo runtime) |
| tilt | > 30 deg, only once the robot has been classified standing (upright: only noted, see below) |
| down | after it has stood: tilt > 60 deg or FK height < 0.40 m continuously for 0.5 s (PROTOCOL section 4) -> damping |
| get-up timeout | POLICY phase > 60 s without done (PROTOCOL section 4); upright: only noted |
| policy output | non-finite or wrong length |
| operator | any key, Ctrl-C or SIGTERM = stop (in damping: quit); 'd' = damping now; remote B = stop (counted on the press, not while held); remote L2+B = damping now; SIGHUP or the terminal closing = one operator stop, the runner keeps running. Only 'd' and L2+B damp an upright robot. `run` refuses without a terminal on stdin. Printing to a lost terminal can no longer raise. |
| another `rt/lowcmd` writer | any message whose CRC is not one of ours |

**What an e-stop does.** The rule (PROTOCOL section 4): **the runner never damps an upright robot by itself.** Damping a
standing G1 (kp 0, kd 8) drops it like a plank, pelvis on the floor at 1.1-1.25 s (agent 2, Isaac, hf4, N=3), and a frozen
PD pose falls too (about 1.4 s, hf1). So an upright robot keeps its balancing policy whenever the policy can run; it is
frozen only when the policy cannot run; it is damped only on the operator's explicit 'd' / L2+B, or once it is down.
Two exceptions, both after a freeze that cannot have held it (it falls in about 1.4 s): no lowstate for 2 s, and a loop
that keeps failing for 2 s; then the runner damps (it cannot see whether the robot is down; a robot on a gantry or carried
by a catcher would be damped too). Postures: lying = tilt > 60 deg; standing = tilt < 20 deg and FK height > 0.60 m;
otherwise half-risen. **Upright** = standing now, or tilt < 20 deg and height > 0.50 m (crouched), or has stood and has
not been down for 0.5 s (a tilting robot after standing stays upright until it is down).

| situation | action | why |
|---|---|---|
| another program writes `rt/lowcmd` | stop sending at once | two controllers on the same motors fight. After done (HOLD_FOR_SONIC, GATE_OPEN or POLICY_HOLD) this is the hand-over itself (exit 0); before done it is exit 4. |
| 'd' key or remote L2+B | damping (kp 0, kd 8, every motor) | explicit operator choice, any phase. On an upright robot only when a person or frame carries it. |
| lying or half-risen (has not stood yet), any fault or stop | damping | on or near the floor; damping cannot throw it far and needs no state. UNMEASURED: how hard a landing from a half-risen pose is |
| upright, a fault after which the policy can still run (tilt > 30 deg, overrun, joint range/speed, temperature, error bits, get-up timeout) | noted (printed once per reason, all in the log's `notes`); the phase does not change, so done and the hand-over stay possible | the only thing that keeps a free standing G1 up is a balancing controller, and the stock path to SONIC needs the hand-over |
| upright, operator stop (key, Ctrl-C, SIGTERM, B, `--seconds` in POLICY) | POLICY_HOLD: the policy keeps balancing, no hand-over, gate not touched; later stops and faults are only noted. The way out is 'd' / L2+B with a catcher or frame carrying the robot (then 'q'); Ctrl-C and SIGTERM cannot end it, `kill -9` leaves the motors on the last command | a deliberate stop must not start SONIC; a free standing G1 has nothing else that holds it |
| upright, the policy cannot run (stale lowstate, frozen tick, mode_pr wrong, non-finite policy output, exception in the step) | ESTOP_HOLD: freeze the last command (the policy's gains and target) | the least bad choice: it may hold a moment and the cause may clear. When lowstate is fresh and ticking again and the policy gives 3 good outputs in a row (computed, not sent; observation history restarted), the policy takes over again (POLICY_HOLD, no hand-over). Damping after 2 s without lowstate (a frozen robot is down by then), once down, or on 'd' / L2+B; other keys only noted |
| POLICY, HOLD_FOR_SONIC or POLICY_HOLD and the robot is down after standing (tilt > 60 deg or height < 0.4 m for 0.5 s) | damping, fault `down`, exit 2 | stops the policy flailing on the floor (hot motors, hands) |
| planned `--ramp-only` stop (lying) | freeze the start pose at full gains | the S2 test itself; any key, remote B or L2+B -> damping, also a joint out of range or no lowstate for 2 s |
| exception in the loop (outside the policy step) | lying / half-risen: DAMP, sent every tick, exit 3 after 50 failing ticks (1 s); upright: freeze the last command for 100 failing ticks (2 s), then 1 s of damping, exit 3 | nothing sent if SONIC already writes `rt/lowcmd`, nor inside the 80 ms gate window |
| `--seconds` limit, live | ends only POLICY (and RAMP); never a wait for SONIC (HOLD_FOR_SONIC, GATE_OPEN) or a hold | a standing robot waits for SONIC or the operator |
| in DAMP | damping is sent every tick until 'q' (or Ctrl-C) plus 1 s more, or until another `rt/lowcmd` writer appears | what the motors do when commands stop is UNVERIFIED, so the runner keeps sending |

**Done criterion = PROTOCOL section 2's "get-up finished" check** (the same rule as `handover_common.FinishedCheck`), all
continuously for 0.5 s: IMU tilt <= 3 deg, |gyro| <= 0.25 rad/s, largest low-passed joint speed (EMA 0.2 per 50 Hz tick,
about 0.1 s) <= 0.3 rad/s over legs + waist (motors 0-14) and <= 0.6 rad/s over the arms (15-28), FK pelvis height
>= 0.70 m, every leg joint within 0.15 rad of SONIC's default angles. Why these numbers (agent 2, patched deploy, Isaac): a
3 deg lean at the hand-over survived 4/4, 4.5 deg 3/3 but swung to 22-28 deg, 6 deg 0/3; a raw joint-speed limit never
passed (0.1-0.38 rad/s jitter on a still robot), hence the low-pass. The check is reset whenever lowstate is stale.
The runner prints once a second which values block it (and the status file has them).

**Pelvis height without a height sensor.** Forward kinematics of each leg from the 12 leg joint angles (the `g1_29dof.xml`
chain, checked against the file by a test), rotated by the IMU's roll and pitch (yaw does not change height); the height is
the pelvis origin above the lowest of the 8 sole contact points (+5 mm sphere radius). Checks: all joints zero upright reads
0.792 m (the model's spawn height 0.793 m); SONIC's default pose reads 0.757 m. It assumes a sole point touches the floor, so:
lying it reads about 0.05 m (meaningless; posture uses tilt then), and **a robot held up in the air by a person reads as
standing** - the catch person must not carry weight when done is reached (ROBOT_TEST_PLAN.md). Real-robot error: UNMEASURED
(stage S1 compares it with a tape measure).

## Hand-over to SONIC: follows agent 2's `handover/PROTOCOL.md` (final version, read 04:12)

The runner implements the get-up side of the protocol. The stock deploy cannot take over a free standing robot (agent 2,
Isaac: 0 of 18). So the deploy must be agent 2's patched build (`sonic_standing_start.patch`), started with
`SONIC_START_GATE_FILE` and `SONIC_STANDING_START_RAMP_S=0.5` that really reach the process (`/proc/<pid>/environ`), and
the gate file must not exist before (`rm -f`; the runner refuses otherwise). The only alternative is the stock deploy with
the robot held rigidly (gantry) until Init Done (PROTOCOL section 5; ROBOT_TEST_PLAN.md S4 B).

1. After done the get-up policy keeps balancing (HOLD_FOR_SONIC), until the gate.
2. Gate: the finished check above (the same object as done, so it has already held 0.5 s when done is declared). Height
   scale: agent 2's FK now uses this runner's scale (SONIC's default angles 0.757 m). The deploy's output file
   (`--sonic-log`, required with the gate) must also show a `[start-gate] loaded` line written AFTER the runner started (an
   old line in an appended log does not count; read incrementally once a second).
3. Then, in the same tick: the runner sends nothing more (GATE_OPEN) and touches the gate file. If the touch fails, it keeps
   balancing (the touch-failed tick still sends) and says why.
4. SONIC's first `rt/lowcmd` -> RELEASED (exit 0, logs 10 s more). If none has come 80 ms after the runner's LAST command
   (PROTOCOL section 4 says 0.1 s after the gate; the simulator's motors go passive after 0.1 s without commands), the runner
   takes back over with the policy, says so every 5 s, and never touches the gate again. A key or fault inside that window is
   held back (sending anything would make two writers while SONIC starts) and acts only if SONIC does not take over.
   If SONIC starts late anyway, the runner stops at its first message.
5. `--status-file F`: JSON with phase, publishing, done, fault, gate_touched, gate_failed, upright, the finished-check
   values, wall_time; rewritten on every phase
   change and once a second (a stale wall_time means the runner is gone). It shows `publishing: false` before the touch.
6. With `--sonic-gate-file` the runner refuses to start unless a SONIC deploy runs on this machine, the gate file does not
   exist, its folder is writable, and `--sonic-log` is given. Without the gate it refuses if a SONIC deploy runs.

Not in the runner (orchestrator duties in PROTOCOL sections 1 and 3): checking the deploy's environment variables, the ZMQ
link and the IDLE planner messages before the gate, sending the ZMQ start command right after the gate, watching for
`transitioning to CONTROL state`. On the robot day these need agent 2's orchestrator or a person at the deploy terminal.
Without the patched deploy, the protocol (section 5) says the robot must be held rigidly (gantry) from the moment the
runner stops until SONIC's Init Done; the runner then simply stops at SONIC's first message.

## Review (Sonnet, 2026-12-11 ~01:30) and what was done

Reviewed the version before the hand-over redesign. Its blocker (a stiff hold cannot keep a free G1 standing; agent 2's
measurement) had already been fixed by the redesign above. Fixed after the review: periodic compressed log save inside the
control loop (measured by the reviewer at 10-41 ms per save on this PC, enough to trip the overrun check: now saved only at
the end); overrun needs one 60 ms period or three 40 ms periods in a row; no damping burst into SONIC's stream after an
exception; SIGTERM/SIGHUP handlers; `run` refuses without a terminal; a dying key reader counts as an operator stop;
typeahead flushed after the confirmation; exit code 3 is real; 'q' keeps damping 1 s; precheck refuses a lowstate tick that
does not advance; a test of the own-message filter with a fake DDS echo. Not changed, known gaps:
* No fall detection while rising (tilt is checked only after the robot has stood): a robot that falls back during the
  get-up is caught by the 20 s get-up timeout, the operator, or the catch person.
* The policy ONNX does not exist yet; agent 1 must confirm the observation normaliser is inside the exported model (S0).
* Replay is open loop: the effect of the rate and torque clamps on a real get-up is not tested; the clamp counts in the
  log/summary show how often they acted.
* DdsLink against the real SDK is untested (no robot, no DDS run here).

## Second review (Sonnet, on the redesign) and what was done

Found and fixed: remote B was read while held, so one press on a standing robot went "keep balancing" then "damping" a
tick later (now counted on the press; test with B held 200 ms); `--seconds` damped a standing robot (now an operator stop);
signal handlers could deadlock on the key queue's lock (now `queue.SimpleQueue`, handlers only put); a lost terminal
made `print` raise into the loop (now caught; verbose off); SIGHUP plus the key reader's death counted as two stops (now
one); an exception sent 10 damping messages and exited (now the normal DAMP state, which keeps sending, exit 3 after 1 s of
failing ticks); SIGTERM in damping did nothing (now quits with 1 s more damping); the 1 s damping after 'q' did not check
for SONIC (now stops if SONIC writes); `run` refuses if the SONIC gate file already exists, and warns loudly if a fault
happens after the gate was touched (SONIC will still start); exit 0 when SONIC takes over after a standing operator stop;
a reminder every 30 s in a standing hold. Tests added for each (102 total); a mutation check confirms the B test fails on
the old behaviour. At that time a stale lowstate of just over 100 ms damped a standing robot; since the
PROTOCOL alignment it freezes it and the policy takes back over when lowstate returns.

## Third review (Sonnet, the gate hand-over only) and what was done

Found and fixed: `run` refused whenever a SONIC deploy ran, but the gated flow needs it running (now required with the gate);
a fault or key in the gate window made the runner publish while SONIC started (now held back); the silence could reach
about 0.14 s (now at most 80 ms from our last command); a failed gate touch ended in damping a standing robot (now keeps
balancing); the gate could be touched without the log check, or because of an old `loaded` line (now `--sonic-log` is
required and only new lines count); the status file showed a fault after a good hand-over and had no heartbeat. The
gate height moved from 0.69 to 0.70 m (the FK offset is not constant). Tests added for each.

## Scripted mode, ZMQ start, start order (after the Opus review, 2026-12-11 ~10:00)

* `getup_scripted.py --traj FILE <mode> ... --layout layout_scripted_g1.yaml`: `ScriptedRunner` subclasses this
  runner's `Runner`; everything but the controller is shared (watchdog, e-stop table, finished check, gate, logging), so
  all tests of the runner apply. Controller = `player_core.Player` (trajectory row + balancer, row gains, retry). Rules:
  * the trajectory must pass `player_core.validate` with a real envelope (the old `--no-envelope-ok` is refused), and
    its sha256 must equal `scripted.traj_sha256` in the layout (`run` refuses otherwise, also `--ramp-only`);
  * fall check over the whole plan: stance rows use the trajectory's envelope; floor rows (envelope 180) use
    `scripted.floor_tilt_max_deg` (110 deg in the layout: lying is 90 and the v8 plan itself leans back to 90.5 deg at 12.5 s in the MuJoCo closed loop, so it catches a roll well past flat). Up to the end of the plan's retry window, while a retry is left, `floor_tilt_max_retry_deg` (135) applies instead: failed pushes lie curled at 113-128 deg in Isaac and must reach the retry; it is given only while lying on the back (pelvis x axis z > retry_fwd_z - 0.2), not after a freeze, and is latched after a retry fires until the robot first comes below 110 deg, so the last retry is not damped (ROBOT_TEST_PLAN.md, "Floor tilt limit and the retry"). A fall back onto the seat is
    left to the player's retry and the operator (a tilt limit there would also stop the retry);
  * a plan deviation (envelope, leg tracking 0.6 rad for 0.5 s) -> not upright: e-stop `plan_deviation` (damping, it is
    low); upright: only noted, the balancer keeps going; bad gains or a non-finite target -> `nonfinite` (upright: freeze);
  * done = plan ended and the PROTOCOL finished check held 0.5 s.
* Wrist end stop: kept as a fault (0.10 rad past the range -> joint_range; on the floor = damping). Reason in
  ROBOT_TEST_PLAN.md ("Wrist end stop").
* ZMQ start (`sonic_start.py`): nothing else on the robot would start SONIC after the gate, and its WAIT_FOR_CONTROL hold
  cannot keep a free robot up for more than about 1 s. With `--sonic-gate-file` the runner binds a PUB socket (port
  5556), sends planner IDLE at 20 Hz from the start, and at the gate touch `command start=1 stop=0 planner=1` at once and
  at 10 Hz for 1 s; it stops repeating if SONIC does not take over in 80 ms; it never sends stop=1. The gate also waits
  for a connected ZMQ peer. Message bytes are tested equal to the repo's `groot_controller` builders (which the Isaac
  harness used against the real deploy binary). `--sonic-zmq-start` without the gate (stock deploy, held robot) sends
  the start at SONIC's first rt/lowcmd. UNTESTED against the deploy on the robot and in Isaac with this runner.
* Start order: with the gate the runner must start BEFORE the deploy (it refuses if one runs); after its precheck it
  waits for the deploy's `loaded` line (written after the runner started), confirms the deploy's environment from
  `/proc/<pid>/environ` (gate path, ramp 0.5-3 s; unreadable = refused) and the ZMQ peer, and only then asks for `getup`.
* Deploy patch v3 (fail-closed, `handover/sonic_standing_start_v3.patch`), aligned 10:40:
  * the gate needs, in the deploy's NEW log lines: `[standing-start] config: ...`, then `[standing-start] mode: standing
    start, INIT ramp X s, gated` (X 0.5-3), then `[start-gate] loaded`. A `loaded` line without them (old binary, stock
    ramp) or a stock / ungated mode line = refused;
  * the LAST line of `<gate>.status` must be `pose-ok` when the gate is touched (read fresh each time); `pose-ok` never
    replaces the finished check; the runner refuses to start if `<gate>.status` already exists;
  * deploy exit 2 (`ERROR ... exiting (2)` / `config-error`): before the gate the wait stops ("fix the variables"); while
    the robot stands, the gate is not touched and the get-up keeps balancing;
  * deploy exit 3 (`refused:` / `exiting (3)`, nothing sent): in the gate window the log and status are read every tick
    and the get-up takes back over at once with its own command (test with a fake deploy that refuses right after the
    touch: back within 40 ms, the get-up's gains, gate never touched again);
  * `/proc/<pid>/environ` is still checked.
  * Sonnet review of this part: no blocker. Fixed: on a take-back the get-up's own command goes out first and a fault held
    back in the window acts one tick later through the normal table (never a damping by the take-back itself); the
    deploy's pid (from the wait) must still exist at the touch; `run` refuses a non-empty `--sonic-log` (a truncated log
    could be read from the middle); a malformed ramp value cannot raise; the "fix the variables" hint also for a
    `config-error` status line. Tests added (exit 3 only in the log, a held-back key plus exit 3, a line split across
    reads, a vanished deploy pid).
* MuJoCo closed loop of the scripted mode on this runner: see STATUS.md.
* Fifth review (Sonnet, this port): no blocker. Fixed: the starter's thread and the runner could send on the ZMQ socket
  at the same time (now one lock around decide and send, so a cancel is never followed by a start); every stop now
  cancels the start (SONIC is never started into a stopped or damped robot); a freeze now stops the plan clock (a
  resume continues at the fault row); the deploy's environment is checked again after `getup` is typed; a relative gate
  path in the deploy's environment is refused; the trajectory is hashed and loaded from the same bytes; a frozen robot
  with an invalid IMU prints a reminder every 5 s. Not changed: `connected()` counts any ZMQ peer (PUB/SUB has nothing
  better); only the trajectory is pinned, the player code's hash is printed.

## Fourth review (Sonnet, the PROTOCOL alignment) and what was done

Reviewed the alignment above (04:30). No unsafe action found; fixed: (1) any transient fault on an upright robot (one overrun,
a temperature spike, the get-up timeout) used to end the hand-over for good, now only noted, and the timeout is 60 s as in
PROTOCOL; (2) one bad policy output froze an upright robot for good, now the policy resumes after 3 good outputs, and an
exception always sets the hold reason; (3) a fall after done was reported as success, now fault `down`, exit 2; (4) the
provisional refusal was easy to bypass, now a missing/odd meta file refuses and `policy_sha256` is required; (5) the "never
damps" rule now states its two exceptions; (6) a crouched upright robot (height > 0.5 m, tilt < 20 deg) counts as upright;
(7) the time limit and a loop exception could send inside the gate window, no longer; (9) 'down' needs fresh samples and
the held 0.5 s. Documented, not changed: (8) Ctrl-C/SIGTERM cannot end a hold of an upright robot. Checked: the patched
deploy polls the gate every 2 ms, so the 80 ms silence limit is not shorter than its reaction. Added tests, including a
cross-check of the finished check against agent 2's `handover_common.FinishedCheck` on the same samples.

## Proposed place in the repo (not copied there; no repo file edited)

* `humanoid_arc_bme/deploy/scripts/getup_runner.py` - next to `vendor_posture.py`: an operator tool, not imported by the runtime.
* `humanoid_arc_bme/deploy/config/getup/standup_g1.yaml` - the layout (with the policy ONNX next to it or in the policy pack).
* `humanoid_arc_bme/tests/deploy/test_getup_runner_*.py` - the tests (conftest helpers included).
* A line in `docs/STAND_UP_PLAN.md` section 7 pointing to it, and `ROBOT_TEST_PLAN.md` as `docs/GETUP_TEST_PLAN.md`.

## Open questions (yours to decide)

1. Catch person or frame for the free get-up (you said no rope / spotter). See ROBOT_TEST_PLAN.md.
2. Dex3 hands: fit, remove, or protect for the first get-ups (the vendor manual warns against lying starts with dexterous hands).
3. Hip roll effort: SONIC's model says 88 Nm, the repo URDF and SONIC's comments say the new hip motors are 7520-22 (139 Nm).
   The runner clamps at 88 Nm, as the policy was trained (agent 1's EFFORT). Raise only if agent 1 trains with 139.
4. Waist ranges: SONIC's model allows roll/pitch +-0.52 rad, the repo URDF +-0.26. If this robot's waist is locked or
   limited, set `limits:` in the layout before the first live run (the dry run shows the measured waist angles).
