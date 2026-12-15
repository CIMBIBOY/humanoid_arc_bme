# Robot test plan, 2026-12-12: our own get-up policy, then hand-over to SONIC

Written 2026-12-11 night, aligned with agent 2's final `handover/PROTOCOL.md` at 04:30. Nothing here has run on a robot.
Tool: `getup_runner.py` (README.md in this folder). Every stage needs your OK before it starts. Stop the day at the first
stage that fails its go criterion; do not skip ahead.

> **BLOCKER for S3, S4 and S5: there is no get-up policy cleared for the robot.**
> `policy/onnx/standup.onnx` (agent 1's r2 iteration 693, exported 03:13) is marked PROVISIONAL by its exporter. It fails
> the full simulated chain 0 of 9 (agent 2, `handover/POLICY_HARNESS_RESULTS.md`: back 0/6 stand at 1.2 s then fall
> backward; front 0/3 never rise) and failed MuJoCo sim-to-sim as well. Agent 1 found it was trained without collision on
> thighs and arms. **S3 and later must not start with it.** The runner enforces this: `run` without `--ramp-only` refuses a
> policy whose `<name>_meta.json` says provisional (`check` prints "robot use: REFUSED"). S0 below says what clears a policy.
> S0-S2 do not run the policy and may go ahead.

## Update 2026-12-11 ~10:00: the scripted get-up and the independent Opus review (`standup_overnight/OPUS_REVIEW.md`)

The candidate for tomorrow is the scripted agent's keyframe get-up **v9** (`scripted/traj/getup_v9.npz`; there is no `getup.npz` alias,
sha256 8000e3d2...; v8 + a retry threshold `retry_fwd_z 0.0`, same rows and gains), not the RL policy. The layout pins v9.
v8 (d37309ee...) stays documented: Isaac with THIS runner 8/10 (scripted/README.md); to run it, put its hash in the layout.
It now runs on THIS runner: `getup_scripted.py --traj ../scripted/traj/getup_v9.npz <mode> --layout layout_scripted_g1.yaml`
(same modes and safety as `getup_runner.py`). **Do not use `scripted/getup_runner_scripted.py`**: its base is a stale copy
of the runner that damps an upright robot on single faults and uses another gate (Opus review section 2).
What the port adds: the trajectory is pinned by sha256 in the layout (`run` refuses any other file); a fall check on the
floor rows too (tilt > 110 deg; the plan itself reaches 90.5 deg at 12.5 s; before, no check for 0-15.5 s); single-sample joint-speed spikes no longer trip (two
ticks needed); a broken IMU reading is a fault instead of "tilt 0"; the built-in ZMQ start sender; start order "runner
first, then the deploy" enforced.

| stage | decision (Opus review section 4, adopted) | notes |
|---|---|---|
| S0, S1, S2 | **GO** | S1 also: measure the patched deploy's load time on the Jetson with the gate closed (start it, robot lying, never touch the gate, Ctrl-C: nothing is sent). S2 with the scripted runner ramps to the trajectory's row-0 gains (waist 4x, arms 3x SONIC kp). |
| S3 | **GO only with a frame/gantry. A catch person alone is not acceptable.** A catch person in addition to the frame (for lowering) is fine. | First attempt S3a: stop after the sit-up (key at about 9-10 s runner time, hands planted; the robot is low: damping). Dex3 off or padded; rubber mat under the hands (hand-slide test first: slip angle with tan > 0.8); battery > 80 %; motors < 45 C at start. Then S3b (full get-up, `--no-handover`) after a clean S3a, at most 3 attempts, 5+ min apart, wrist/elbow < 60 C. Nobody at the foot end or in front during the arm swing (9-16.5 s). |
| S4 | **NO-GO until an Isaac run of the hand-over with THIS runner code** (gate, ZMQ start sender, scripted mode) has passed. The code fixes the review asked for are done (port, pin, fall check, ZMQ start, start order); the Isaac run is not. | If that run passes: GO with a frame only, patched deploy, env confirmed by the runner, runner started before the deploy. Two clean runs needed. |
| S5 | **NO-GO tomorrow** | needs S4 twice. |

Known risks that stay (review section 5): the floor phase is the least likely part to work on the robot (Isaac passed one
plan variant; MuJoCo 90 % on fresh seeds, failures at low hand friction); no torque margin on elbows and wrist pitch
(saturated in every sim trial); the wrist end stop (below); after the hand-over SONIC swayed to 7.5-10.6 deg and drifted
0.6-0.7 m in Isaac, and one robot fell at 6.5 s (keep 2 m clear and the frame on through the idle).

**Floor tilt limit and the retry (decision, 11:30).** In Isaac (30 randomised v8 trials) every pass peaked at 86-91 deg
on the floor and every failed push lay curled on its back at 113-128 deg from plan row ~545. The plan's retry (rows
734-784) restarts the get-up from there; v9 rescued 4 of 5 such failures in Isaac. A single 110 deg limit damped them
before the retry. Now: 135 deg on the floor rows up to the end of the retry window while a retry is left, 110 deg
otherwise (no retry left, or a plan without a retry). Beyond the limit on the floor = damping (the robot is low). Reason:
a curled robot on its back is low-energy, and the retry is the plan's own recovery; past 135 deg it is rolling over, and
damping it is the safe choice. Cost: for up to about 4 s (rows 545-734) the plan keeps moving a robot that lies curled;
watch it, and stop with a key if a limb heads for a person (any key damps a robot that has not stood).

Isaac run_v9 diagnosis (k5, k8 damped at row 543)
From the runner logs scripted/isaac/run_v9_runner_k5.npz, _k8.npz: the 135 deg limit was correctly withheld because the orientation condition was false (pelvis x-axis z -0.93 at the damping tick). Row 543 <= 784, 0 retries used, plan not frozen: those three were true. The layout was right too: handover_runner.py loads runner/layout_scripted_g1.yaml. Both failures (torso +2.8 kg, PD 0.94-0.96) rolled sideways during the push (y-axis z up to +0.99 at 9.5-12 s after the start, rows ~375-500), then over onto the front (x-axis z -0.90 at 13.0 s), with gyro up to 4.6 rad/s. The 8 passes peaked at 87-91 deg tilt. The player's retry needs x-axis z > 0.0; after damping both lay still with x-axis z -0.52/-0.47, so no retry would have fired. These are the scripted README's "rolled past flat" kind (like rand_v9 1:6), not the curled fall-back that the 135 limit is for. No code change; a regression test with the two logged quaternions was added (205 venv / 198+7 system).


Review fixes (11:30): the 135 deg limit is given only while the plan can still retry (row <= retry_row+50, retries left, plan not frozen) OR right after a retry fired (latched until the robot first comes below 110 deg, so the LAST retry is not damped on the tick it fires), AND only when the pelvis x axis z > retry_fwd_z - 0.2 (lying curled on the back, as the retry needs). A robot rolled onto its front gets 110 at once. MuJoCo v9 under the runner (seed 7, N=5, 70 s): 4/5 stood (done 24.52 s); trial 4 was restarted by the player and ended with the player's own abort at 47 s (tilt 88 > 49 in phase rise), damped lying at 118 deg, gyro 0.001 rad/s - no runner floor fault.


**Wrist end stop (decision).** The push loads wrist pitch at its 5 N m limit for seconds. If the hand is bent more than
0.10 rad past the joint range, the runner's joint-range fault fires; on the floor the robot is not upright, so it is
damped. I keep that: in the push the robot is at most at sitting height (a low-energy drop), and damping unloads the
overbent wrist at once, which protects the wrist and the Dex3 more than pushing on. MuJoCo reached 0.05 rad past, so a
trip means the real contact differs from the sim: stop and inspect, do not widen the margin. A test pins both sides
(0.08 rad past: no fault; 0.12: fault).

## Decisions that are yours (open)

1. **Catch person or frame for the free get-up (stages S3-S5).** Recommendation since the Opus review: a frame/gantry,
   required for S3 and S4 (the plan below no longer allows a catch person alone). You said no rope and no spotter. This plan cannot make the
   first free get-ups of an untested policy safe without one of: (a) a person whose only job is to catch or steady the robot,
   or (b) a frame/gantry with slack straps that only take weight in a fall. The published get-up policies needed tens of real
   attempts with a gantry, and a policy trained only in simulation has failed every real attempt before (STAND_UP_PLAN.md
   section 7). If neither (a) nor (b) is allowed, the honest plan ends at S2, and S3 becomes "robot may fall from up to its
   full height onto a hard floor, Dex3 hands included". **This plan does not decide it.** What each option means:
   * Catch person: G1 with hands is about 35 kg. Catching a falling robot can hurt the catcher (arms and legs swing during
     the get-up, a falling robot does not stop where you expect). If you choose this: gloves, closed shoes, stands at the
     head end 1.2 m away during the floor phase (the legs swing at the foot end), steps in only when the robot is upright or
     is clearly falling backwards, holds the shoulder handle, never puts hands between limbs or under the robot. A second
     person is needed to lower a damped robot (35 kg) safely.
   * Frame: straps slack by about 10 cm at full standing height, so they take no weight while standing (the done check
     cannot tell a held robot from a standing one, see S3), check that the straps cannot catch the arms during the get-up.
2. **Dex3 hands** (below): fitted, removed, or protected for S3.
3. **Hip roll effort and waist range** (README Open questions 3-4): leave as is unless agent 1 says otherwise.

## People and places (all stages with motion)

Run the runner inside `tmux` ON THE JETSON, the same host as the deploy (PROTOCOL section 6, SWITCH_REVIEW B1): `ssh <robot user>@<jetson>`, then `tmux`. A dropped ssh session then does not kill it; if the terminal
is lost anyway, the runner treats it as an operator stop. Running it on a laptop is not possible for the hand-over (it refuses a non-loopback ZMQ bind, a gate file on a network file system and a remote deploy).

* **Operator** at the laptop, 3 m from the robot, clear view of the whole robot, hands on the keyboard. Any key (and
  Ctrl-C) = stop. What a stop does depends on the robot:
  * lying or part way up (it has not stood yet): damping at once;
  * upright (standing, crouched with tilt < 20 deg and height > 0.5 m, or has stood and is not down): the policy keeps
    balancing and the sequence stops (no hand-over). More key presses are only noted. Faults while upright (tilt, an
    overrun, a hot motor) are only noted and the get-up and hand-over go on. **The runner does not damp an upright robot
    by itself**: damping (kp 0) drops a standing G1 like a plank, floor at 1.1-1.25 s (agent 2, simulated, PROTOCOL
    section 4), and freezing it falls in about 1.4 s. Exceptions: no lowstate for 2 s, or the program failing for 2 s
    (it cannot see the robot then): damping;
  * after an operator stop on an upright robot, the only way out is `d` (with a catcher or frame carrying the robot)
    and then `q`; Ctrl-C does not end it;
  * down (tilt > 60 deg or FK pelvis height < 0.4 m for 0.5 s, after it had stood): the runner damps by itself.
  * `d` = damping now, in any state. Press it on an upright robot only when the frame carries it.
  * `q` = quit (only from damping).
* **Remote person**, 2 m away, opposite side from the operator, vendor remote in hand. While the runner drives: **B** =
  e-stop, **L2+B** = damping (same combination as the vendor damping). After the runner has handed over to SONIC, the
  remote belongs to SONIC / the vendor again (whatever the SONIC procedure says). A B press counts once however long it is
  held. B follows the same rules as a key (upright: stop, keep balancing; more presses only noted); L2+B = `d`.
* **Catch person** only if you decide so (above).
* Everyone else: outside 3 m. Nobody in the line of the legs (foot end) during the floor phase.
* Area: hard flat floor (concrete, tiles, hard wood; not a mat, carpet or a polished wet floor: the policy was trained on
  flat rigid ground), 2 m clear around the robot in every direction, nothing under it, cable to the laptop routed so the
  robot cannot step on it.

## Dex3 risk

The robot lies face up with the arms along the body and the hands beside the hips. The get-up policy pushes on the floor
with the arms; the Dex3 fingers can end up under the hand or under the body (the vendor manual warns against lying starts
with dexterous hands). The runner never commands the hands: they stay as they are after power-up. My recommendation: for
S3, take the Dex3 off if that is a quick job, or else pad them (a glove or foam over the fingers), and look at every finger
after every attempt. Note per attempt: which hand touched the floor, any finger bent or clicking.

## Power-up and the bag

The robot comes out of a bag; it may be packed face down or folded. Motors may be in zero torque or damping after power-on.
1. Robot OFF. Two people lift it out and lay it **face up, legs straight, arms along the body**, in the middle of the
   cleared area. Not face down, not on its side (the runner refuses those: it checks the IMU).
2. Laptop cable to the robot. Power on. Wait about 1 minute. Do not touch the vendor remote buttons.
3. Battery: check the level in the vendor app or on the battery; below about 50 %: charge first (a get-up draws high current).

## Stages

Log names: `--log logs/<stage>_<n>.npz`. After every run: `getup_runner.py summary --log <file>` and write one line in a
notebook: time, stage, outcome, what you saw, max motor temperature from the summary.

### The finished check = the hand-over gate (generated from `runner/gate_spec.py`)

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

### Demo path (scripted v9) as of the 2026-12-11 review fixes: what each stage is now, and what changed

The robot is placed on its back by people; the runner moves the limbs to the plan's row 0 (REPOSITION), plays the get-up, and at
the gate hands over to the patched SONIC deploy. Everything runs ON THE JETSON (PROTOCOL section 6). Exit codes: 0 done / hand-over,
2 fault, 3 deploy refused, 4 foreign writer not a hand-over, 5 post-release alarm (read the status file `alarms`).

| stage | command (from `runner/`, on the Jetson) | what changed | go / no-go |
|---|---|---|---|
| S0 desk | `pytest -q runner/tests handover/tests bc/tests`; `python3 runner/gate_spec.py --update-docs` must leave `git diff` empty; `sha256sum scripted/traj/getup_v9.npz` = layout `traj_sha256`; `python3 -c "import numpy, yaml, zmq, unitree_sdk2py"` and `python3 --version` (3.10) on the Jetson | one gate definition (`gate_spec.py`), new tests (topology, post-release, reposition); no `getup.npz` alias exists: the name is `getup_v9.npz` everywhere | all pass; imports work on the Jetson |
| S1 read only | `getup_scripted.py --traj ../scripted/traj/getup_v9.npz dry-run --layout layout_scripted_g1.yaml --iface <robot port> --seconds 30` | the precheck now says FRONT / LEFT SIDE / RIGHT SIDE / upright in words when the robot is not on its back (cone 25 deg); summary shows `compute_ms` (budget: 20 ms tick, desk 0.5 ms) | precheck passes on the back and REFUSES with the right words when the robot is turned (try it on the front and a side: nothing moves in dry-run) |
| S2 ramp only | `... run --allow-lowcmd --ramp-only` | unchanged (plain gains ramp, no reposition) | as before |
| S2b reposition only (NEW) | `... run --allow-lowcmd --reposition-only` | NEW: ramp, then every joint moves from the measured pose to row 0 at <= 0.5 rad/s peak with half gains, then holds at the row-0 gains; `d` ends | ends "REPOSITION done" in <= 15 s, largest joint error < 0.25 rad, body roll < 10 deg, no abort; watch both hands and the elbows (floor contact); two clean runs. An abort says why and damps (lying: safe) |
| S3a sit-up only, WITH FRAME | `... run --allow-lowcmd --no-handover`, key `x` | the plan clock now starts after REPOSITION, so the key goes at 7-8 s AFTER the `-> POLICY` line (the sit-up ends at plan time 7 s), not at "9-10 s runner time" | as in the table above; frame mandatory |
| S3b full get-up, WITH FRAME | `... run --allow-lowcmd --no-handover` | soft faults on the floor (joint speed, overrun, leg tracking) are noted within a finite budget instead of damping at once (S6); hard faults still damp; the retry window (rows 734-784) can now run | as in the table above |
| S4 hand-over, WITH FRAME | `... run --allow-lowcmd --sonic-gate-file /tmp/sonic_gate --sonic-log sonic.log --status-file status.json` then the deploy (`--zmq-host 127.0.0.1`) | same host enforced (B1); gate also needs arm and waist within 0.30 / 0.15 rad of SONIC default; the gate waits while rt/lowstate had a > 20 ms gap (S4); a hand-started deploy is no hand-over (S3); the runner watches read-only after the release (S2) and alarms | exit 0 and NO alarm; any alarm (exit 5) is a finding even if the robot stands |

**Reposition, MuJoCo evidence (`handover/reposition_eval.py`, N=200 = seeds 7 and 11, 100 each; the real ScriptedRunner closed loop; random limb
configurations on the back, 1.35 rad median / 2.03 max from row 0, damped for 1.5 s, cone-checked; the same 200 conditions in every mode):**

| mode | v9 stood | not stood | notes |
|---|---|---|---|
| nominal start (as `scripted/evaluate.py`) | 189/200 | 11 plan deviations | the reference (the plan's own 183/200 is `evaluate.py`'s harness; the closed loop here gives 189) |
| random supine, NO reposition (default: the plan's 1 s blend from the measured pose) | 183/200 | 15 plan_deviation, 2 joint_range | |
| random supine, WITH reposition (`--reposition`; off by default since 2026-12-11) | 176/200 | 18 plan_deviation, 1 joint_range, 5 REPOSITION ABORTS | reposition reached row 0 within 0.25 rad in 183/200 (195/200 within the 0.35 hard limit; end error median 0.18, p95 0.26, max 0.32; never within 0.10: the shoulders rest on the floor 0.15-0.19 rad off row 0); body roll median 4.2, p95 12.6, max 18.9 deg; time median 4.8, max 9.0 s |

The honest reading: reposition does NOT raise the v9 success rate in simulation (paired: 8 starts stood without it and not with it, 1 the other way; 4 of the 8 are the
5 aborts, where an arm is blocked [shoulder roll / elbow, joints 18-27 off by 0.5-1.1 rad]: the robot is damped on the floor and the operator frees the arm, which is a refusal, not a
fall; without reposition the blend forced it through in 4 of 5). Excluding the refusals, 176/195 = 90 % against 183/200 = 92 %. What it buys is the motion
itself: at most 0.5 rad/s per joint at half gains, aborting on body roll, instead of the plan's blend that moves a limb 1.35 rad (median) in 1 s at row-0 gains, which
simulation cannot judge for hands, Dex3 and people. Decision 2026-12-11: reposition is OFF by default (`--reposition` turns it on; `--reposition-only` = S2b). Limits chosen from these runs: roll abort 25 deg, gyro 1.5 rad/s (completed runs peaked at 12.6 / 1.06).

**Alarms after the release** (all read only, loud, status file `alarms`; the runner sends nothing): `no_control` (no CONTROL line within 0.60 s of SONIC's
first command), `post_release_fall` (tilt > 20 deg or height < 0.6 m for 60 ms), `writer_stalled`, `no_lowstate`, `deploy_safety_stop`,
`writer_not_gated_deploy`, `unexpected_writer`. Only when the robot is DOWN (tilt > 60 or height < 0.4 for 0.5 s) does the runner send the deploy's own stop
once. The frame is therefore mandatory: the alarm tells the operator, the frame catches.

### S0 - Software check at the desk (no robot)
`getup_runner.py check --layout layout_standup_g1.yaml` with agent 1's ONNX and the layout updated from agent 1's
layout doc; `pytest -q tests` in this folder.
* **Go for S1-S2:** check prints the obs and action sizes without error; inference p99 below 6 ms on the machine that will
  run it (measured on the workstation with the r2 export: median 0.02 ms, p99 0.03 ms); all tests pass; agent 1's doc
  agrees with the layout (joint order, default pose, gains, scale 0.5, clip 5, EMA 0.4, history 5, term order; a test
  compares the layout with agent 1's `robot_params.py`).
* **Policy cleared for S3+ (all of these; none holds for the r2 export):**
  1. the exporter's meta file does not say provisional, and `check` prints "robot use (run without --ramp-only): allowed";
  2. it passes agent 2's full simulated chain (lying -> get-up -> PROTOCOL check -> gate -> SONIC idle 10 s,
     `handover/handover_sim.py`, rerun automatically by agent 2's queue12 when the ONNX changes): at least 4 of 5 from the
     back, viewed plots, with the policy balancing the robot until the gate (not just reaching height);
  3. it passes agent 1's MuJoCo sim-to-sim check;
  4. agent 1 confirms the observation normaliser is inside the ONNX (one observation through torch and through the ONNX
     gives the same action);
  5. its sha256 (printed by `check`) is written into the layout as `policy_sha256:`; `run` refuses a layout without it
     and any other file (enforced).
  Face-down starts stay out until a front result passes the same way.

### S1 - Read only, robot lying (no command can be sent: no publisher exists in this mode)
1. `getup_runner.py record --iface <if> --seconds 10 --out logs/S1_lying.npz`
2. `getup_runner.py dry-run --layout ... --iface <if> --seconds 30 --log logs/S1_dry.npz`: let it run the 30 s untouched
   (it goes through RAMP and POLICY on paper and ends on the get-up timeout or the time limit; the robot does not move).
   Then two more short dry runs: in the first the remote person presses **B** at about 5 s (expect "remote_B" and
   "-> DAMP": the robot is lying), in the second the operator presses a key at about 5 s (expect "key" and "-> DAMP").
   A dry run that is in DAMP ends with `q`.
3. Optional but useful: lift the arms and legs by hand slowly while recording (another `record`), to see that the joint
   readings follow and keep the sign you expect.
4. Height check (needs the robot standing or hanging, so do it whenever the robot stands under the vendor controller or
   SONIC later in the day, read only): `dry-run --force-precheck --seconds 15`; compare the printed "FK pelvis height"
   with a tape measure from the floor to the pelvis (hip joint height + about 0.1 m; measure the same point twice).
* **Go:** precheck passes (lowstate 400/s or more, tilt about 90 deg, "gravity in body" x about -1, no joint outside its
  range, temperatures below 50 C at rest, no error bits); no watchdog fault in the 30 s except the two you caused; the B
  press is seen (this proves the remote reaches us through lowstate while we run - UNVERIFIED until then); compute time
  below 5 ms; "other rt/lowcmd messages" noted (expected: the vendor service may write while it is active - note the
  number). Height check: within 3 cm.
* **No-go:** B is not seen -> the remote is not an e-stop for the runner; the operator's keyboard is then the only one:
  decide before S2 whether that is enough (my recommendation: not enough for S3).

### S2 - Gains ramp on the lying robot (first commands; the floor supports the robot)
`getup_runner.py run --layout ... --iface <if> --allow-lowcmd --ramp-only --log logs/S2_ramp_<n>.npz`
The runner releases the vendor mode, ramps from damping to the policy gains in 2 s with the targets at the measured pose,
then freezes. Wait 10 s, then `d` (damping). Twice. Then once with the remote: L2+B instead of `d`.
* **Go:** no joint moved more than 0.05 rad during the ramp (summary: compare start and end; by eye: nothing moved);
  predicted torques below 20 % of the limits; after `d` the limbs are soft when pushed gently by hand (only after the
  operator says "damped"); L2+B damps; motor temperature rise below 5 C. **Also:** what the vendor release did (did
  anything twitch at release? note it).
* **No-go:** any limb moves at the ramp (the joint readings and commands disagree: stop the day for the runner, read the log).

### S3 - Free get-up, policy, no hand-over (needs your decision 1 AND a cleared policy, S0)
`getup_runner.py run --layout ... --iface <if> --allow-lowcmd --no-handover --log logs/S3_<n>.npz`
The runner refuses to start with the current provisional ONNX. "Done" is the finished check of `runner/gate_spec.py` (the table below, PROTOCOL section 2) held 0.5 s. At done the policy keeps balancing
(POLICY_HOLD); nothing is handed over. Then: the frame takes the robot's weight (a person may steady it by the shoulder handle),
and only then the operator presses `d` (damping); two people lower it to the floor face up. Without a frame:
do not run S3. A key, B or a fault while the robot is upright does NOT damp it (it keeps balancing; see People). If it
falls, the runner damps it 0.5 s after it is down (fault `down`, exit 2). While it is on the floor or half up (lower than
0.5 m or tilted more than 20 deg, before it has stood), any key damps it at once: from a crouch that is still a drop, so
the catch person stays close once the robot is above knee height.
Up to 3 attempts, at least 5 minutes between them (arm motors heat), temperature from the summary below 60 C before the next.
* **Abort at once (key):** a limb is about to hit a person or the robot heads out of the cleared area; the hands are being
  crushed under the body (watch the fingers).
* **Go to S4:** 2 of 3 attempts reach "DONE" without a fault, the robot is upright and still at done, the catch person did
  NOT carry weight when done was reached (done cannot tell a held robot from a standing one: if the catcher carried it, the
  attempt does not count), no Dex3 damage.
* **Measure and keep:** time to done, highest torque per joint vs limit and how often the torque/rate clamps hit (from the
  summary: many torque-clamp hits mean the policy wants more than the motors give), max tilt, max joint speed, temperatures,
  which hand touched the floor. If it fails: the phase and fault at failure, the height curve (did it fall back, or never
  push up?), and send the npz to agent 1 (replay mode reproduces the observations the policy saw).

### S4 - Get-up and hand-over to SONIC idle (NO-GO until the Isaac run with this runner code passed; then: frame, S3 passed, and for the RL policy a cleared policy)
Follows agent 2's `standup_overnight/handover/PROTOCOL.md` (it wins where this differs).

**The stock deploy cannot take over a free standing robot** (agent 2, simulated: 0 of 18; its INIT ramp starts from
near-zero stiffness and the robot folds 1.0-2.7 s after its first command). S4 needs ONE of these two; nothing else:
* **A. The patched deploy, patch v3 (fail-closed; recommended).** Build it on the Jetson per PROTOCOL section 7
  (`handover/sonic_standing_start_v3.patch`; the older `sonic_standing_start.patch` is not enough: the runner needs v3's
  log lines and status file,
  `patch --dry-run` first, `just build`). Before S4, all of these:
  * `strings target/release/g1_deploy_onnx_ref | grep -c standing-start` prints 1 or more (the patched binary is the one
    that runs);
  * the deploy is started with both env vars and they REACH the process: `tr '\0' '\n' < /proc/<deploy pid>/environ |
    grep SONIC_` shows `SONIC_START_GATE_FILE=/tmp/sonic_gate` and `SONIC_STANDING_START_RAMP_S=0.5`. With sudo use
    `sudo -E` or `sudo env VAR=... `; deploy.sh passing them through is UNVERIFIED on the robot. Unset or invalid = the
    stock ramp = the robot folds;
  * its log shows `[start-gate] loaded`, and after the gate `[standing-start] INIT ramp 0.5 s` (not `REFUSED`/`invalid`).
* **B. Fallback, stock deploy, robot HELD until Init Done** (PROTOCOL section 5): only with a gantry or frame that holds the
  robot rigidly. Simulated with a rigid hold: 4 of 4 survive; a person's hold was not simulated: not a person. Order:
  runner `run` WITHOUT `--sonic-gate-file` (it refuses to start while a deploy runs, so start the deploy after the get-up);
  get-up -> done -> the policy keeps balancing (HOLD_FOR_SONIC); the gantry takes the weight; start the stock deploy; its
  first rt/lowcmd makes the runner stop (exit 0); with `--sonic-zmq-start` the runner sends the ZMQ start at that moment
  (as the Isaac harness did; the deploy latches it during INIT); release the hold only after
  `transitioning to CONTROL state`. The runner waits in HOLD_FOR_SONIC without a time limit while the deploy loads
  (about 25 s or more); a fault in that time is only noted while the robot is upright.

Steps with A (order: the RUNNER first, then the deploy; the runner enforces it):
1. `rm -f /tmp/sonic_gate /tmp/sonic_gate.status sonic.log`. No deploy running (the runner refuses if the gate or status
   file exists or the log has content).
2. `getup_scripted.py --traj ../scripted/traj/getup_v9.npz run --layout layout_scripted_g1.yaml --iface <if>
   --allow-lowcmd --sonic-gate-file /tmp/sonic_gate --sonic-log sonic.log --status-file status.json --log logs/S4_<n>.npz`
   (or `getup_runner.py run --layout layout_standup_g1.yaml ...` with a cleared policy). It refuses if a deploy already
   runs, or pyzmq is missing. It binds the ZMQ start sender on port 5556 (planner IDLE at 20 Hz), runs the precheck,
   then prints "NOW start the patched deploy" and waits (Ctrl-C aborts, nothing sent).
3. Start the patched deploy with `SONIC_START_GATE_FILE=/tmp/sonic_gate SONIC_STANDING_START_RAMP_S=0.5`,
   `--input-type zmq_manager --zmq-host 127.0.0.1 --zmq-port 5556` (the runner is on the same Jetson; any other host is refused), output to the file given as `--sonic-log`
   (`... 2>&1 | tee sonic.log`). The runner waits until (a) the log has, written after the runner started and in this
   order, `[standing-start] config: ...`, `[standing-start] mode: standing start, INIT ramp 0.5... s, gated` and
   `[start-gate] loaded` (a missing or stock `mode:` line = refused: that is the stock ramp), (b) it can read the deploy's `/proc/<pid>/environ` and both variables are right (gate path; ramp 0.5-3 s;
   if the deploy runs as root, run the runner as root too, else it cannot read it and refuses), (c) the deploy's ZMQ
   socket has connected to the sender. Only then does it ask you to type `getup`. If the deploy exits with code 2
   (`[standing-start] ERROR ... exiting (2)`, `config-error` in `/tmp/sonic_gate.status`): the runner stops waiting and
   says so; nothing was sent; fix the SONIC_* variables, `rm -f` both files, start again. Still do the `strings` check above
   once per build.
4. The runner gets up; the policy keeps balancing until the gate. When PROTOCOL section 2's check has held 0.5 s (the same check as done, table below) and the deploy's log has a `loaded` line written after the runner
   started, it stops sending, touches the gate, and must see SONIC's first command within 80 ms of its own last command;
   It also needs the LAST line of `/tmp/sonic_gate.status` to be `pose-ok` at that moment (read fresh every time; it
   flickers; `pose-ok` also shows while lying, so it never replaces the finished check). If the deploy refuses the pose
   at the gate (exit 3: `refused: ...` in the status, `ERROR ... exiting (3)` in the log; it sent nothing), the get-up
   takes back over at once (within one or two ticks) and the gate is never touched again: restart the deploy to retry.
   Otherwise, if SONIC does not write within 80 ms, it takes back over with the policy and prints why (the patched deploy checks the gate every 2 ms and sends
   within one 20 ms tick, so 80 ms is enough). At the gate touch the sender sends `command start=1 stop=0 planner=1` at
   once and at 10 Hz for 1 s (never stop=1); if SONIC does not take over in 80 ms it stops repeating it. The gate also
   waits for a connected ZMQ peer. It keeps logging 10 s after the hand-over.
5. SONIC: `Init Done` after 0.5 s, `transitioning to CONTROL state`, then idle standing 30 s.
* **Abort (PROTOCOL section 4):** do NOT damp a robot that is upright or only tilting, before or after the hand-over:
  never press `O` at the deploy (its stop = damping: plank fall, floor at 1.1-1.25 s, simulated), never `d` / L2+B unless
  the frame carries it. Before the hand-over the get-up policy balances, after it SONIC does. Damp only
  once it is down (tilt > 60 deg or height < 0.4 m, 0.5 s); the runner does this by itself before the hand-over.
* **Go:** runner exit 0 ("SONIC took over"), tilt below 10 deg and pelvis height drop below 5 cm in the 3 s after the
  release (runner log, post-release part), SONIC idle 30 s, then the normal pre-flight and a 2 m walk (STAND_UP_PLAN.md S5).
  (Simulated with the patched deploy, a 3 deg lean at the gate reached 5.5-13.5 deg before SONIC caught it; above 10 deg
  here is a finding to report, not a failure to retry.)
  Two clean runs.
* **Measure:** time from the gate touch to SONIC's first command (runner log: `foreign_lowcmd` rises), sag and tilt after
  release, the deploy's load time on the Jetson, SONIC's own log. If the gate check never holds, the runner log (and the
  status file) shows which value blocks it: report to agent 1/2, do not loosen thresholds on the day (4.5 deg at the
  hand-over swung to 22-28 deg in simulation, 6 deg fell).

### S5 - Full rehearsal from the bag
NO-GO tomorrow (needs S4 twice). Later: power-up procedure above, S1 dry run (shortened: 10 s), S4 (same requirements).
Two clean runs in a row = ready for demos.

## What is NOT covered
* Start face down, on the side, folded, or on a soft floor (refused / untrained).
* Getting up after a fall during a SONIC walk (a different start pose; untested).
* The vendor service's state after the runner (the runner releases it; getting it back needs a power cycle or the vendor
  procedure; UNVERIFIED).
* What the motors do if commands stop (the runner keeps sending damping until you quit for that reason). In agent 2's
  simulator the last command is held 0.1 s, then the motors go passive; on the G1 this is UNVERIFIED.
* No fall detection while rising (before the robot has stood): a fall then is caught only by the operator, the joint
  limits and the get-up timeout.
