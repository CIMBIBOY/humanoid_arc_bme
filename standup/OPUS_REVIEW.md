# Independent review (Opus) of the overnight stand-up work, 2026-12-11 09:20-10:30

Scope: scripted get-up v8 + hand-over to SONIC, for robot tests on 2026-12-12. Method: re-derived numbers from the raw
JSON files, viewed plots, read the code, ran the runner tests, ran a small MuJoCo stress test of v8 myself
(authors' harness, unchanged, guarded, 2 cores), and had a Sonnet sub-reviewer drive the runner state machine with
synthetic inputs (scripts and outputs: /tmp/claude-1001/s/947624054338/scratchpad/runner_review/). No Isaac, no robot,
no edits to existing files.

## Bottom line

* **S0, S1, S2: GO.** They are safe with the precautions in ROBOT_TEST_PLAN.md.
* **S3 (free get-up, no hand-over): GO only with a frame or gantry. Do not use a catch person alone.**
  - Run the first attempt as S3a: stop at the end of the sit-up.
  - Remove the Dex3 hands or pad them.
  - Put a rubber mat under the hands.
* **S4 and S5 (hand-over to SONIC): NO-GO for tomorrow as the code stands.** Three reasons, and each one is enough:
  1. The scripted runner that will be used tomorrow runs on a stale copy of the runner. That copy damps an upright
     robot on many single faults, and it uses a different gate than the one simulated (details below).
  2. Nothing on the robot sends SONIC's ZMQ start at the gate. SONIC needs it within about 1 s.
  3. The patched deploy falls back to the stock ramp (the robot folds) if one environment variable is missing.
  S4 becomes possible only after these are fixed and rerun in the Isaac harness with the runner code itself. That has
  not happened yet: the Isaac hand-overs used the harness's own gate, not the runner's.
* The floor phase (sit-up to crouch) is the part least likely to work on the robot. In Isaac, 36 trials of earlier
  plans failed. v8 is the one variant out of 10 that passed there, and its 10 repeats were near-identical.

## 1. Claims vs raw data

| claim | what the raw files show | verdict |
|---|---|---|
| v8 MuJoCo 184/200 | Recounted: seed 7 89/100 and seed 11 95/100 (`runs/eval_v8_s7/s11.json`, traj field `mf1w` = md5-identical to getup_v8.npz). All 16 failures are falls back in the rise phase; 15 of the 16 are at friction 0.30-0.36. Pads (friction >= 1.2 on the hands) 99/100. | The numbers are right. **They are not held out.** Seeds 7 and 11 were used to choose among at least 12 variants (v5, v6, v6ref, v7/wb13, wb08, wb13b, v_slowA/C, r1_g23, c_f2_g28, c_f3_g45, mf1). v8 vs v7 (184 vs 181) is within noise. My fresh-seed result is in section 1a. |
| Torque | Peak torque reaches 100 % of the limit in **every** v8 trial on both elbows and both wrist pitches, and in 95-100 % of trials on shoulder pitch. Wrist yaw reaches it in about 60 %. | The plan has **no torque margin on the arms**. The docs underplay this. |
| Wrist speed 0/200 above 0.9x | Recounted: the maximum vel ratio is 0.84 (s7) and 0.86 (s11). The fault trips at 0.90. | True, but the margin is 4-6 % on a single raw sample. |
| Isaac 10/10 stood | True for `x_f1` (`isaac/ho_xf1.json`, `ho_xf1b.json`). x_f1 has q_ref, kp and kd identical to v8 (I checked). v8 adds the retry and the tilt envelope; those were checked only offline on the logs. All 10 trials: getup 22.0-22.1 s, finished-check tilt 1.42-1.46 deg, height 0.756 m. | **This is effectively one sample, repeated.** x_f1 was also *selected* in Isaac (batch b4: 1 of 10 variants, after about 36 failed trials of earlier plans). A one-parameter change moved Isaac from 0 % to 100 %, which suggests a knife edge. A randomised Isaac run (`sc_rand_v8`, N=23) started at 09:25. I have not seen its result. |
| hand-over "7/7 valid" | 10 trials. 7 PASS: max tilt 7.5-10.6 deg after SONIC's start, drift 0.62-0.72 m. In 2 trials the deploy crashed (port 5557 in use); excluding those is fair. In 1 trial (ho_xf1 k1) the robot **fell 6.5 s after SONIC's start while standing still**. It was excluded as INVALID because the sim ran at 0.73x real time. | Excluding that fall is weaker than the other exclusions (0.15-0.2x). **Report it as 7 of 8**, plus one fall whose cause is unknown. The S4 go criterion "tilt < 10 deg after release" fails in some of these simulated passes (max 10.2-10.6). The robot would pass or fail it by chance. |
| stock deploy 0/18 | Raw: 1 of 20 survived (hf_def_a 0/2, hf_stock_default 0/3, knee 0/5, lean 0/5, vel 1/5). The survivor ran at rtf 0.19, and one failure ran at rtf 0.15. | 0/18 valid is fair. The stock deploy cannot take over a free robot. |
| patched deploy | Valid trials survived: default 5/5; knee +0.2/+0.3/+0.4 rad 3/3 each; lean 3 deg 4/4; lean 4.5 deg 3/3 but swinging to 22-28 deg; lean 6 deg 0/3; joint speed 0.6 and 1.0 rad/s 3/3 each. | Roughly fair. **The excluded first trials (rtf 0.15-0.2) fell in 5 of 6 cases.** The harness flagged 3 of them "valid", and STATUS dropped them anyway. In those trials the 0.5 s INIT ramp passed in about 0 s of sim time. So a stall of the deploy on the Jetson right after the gate is a real failure mode. |
| runner tests 141 pass | Re-run: **141 passed** (8.4 s). | True. **The tests cover runner/getup_runner.py, not the code that runs tomorrow** (next section). scripted/ has no unit tests. |

Plots viewed by me: getup_v8_nominal.png, isaac_b4.png, isaac_ho_xf1b.png, isaac_ho_xf1(_b)_after.png,
stock_free_start.png, patched_sweep_hf5.png. They agree with the numbers above. In ho_xf1_after.png the k1 fall is a
clean topple at 6.5 s, after 6 s of quiet standing.

### 1a. My MuJoCo stress test of v8 (fresh seeds, authors' harness and randomisation, self-collision on)
Script: /tmp/claude-1001/s/947624054338/scratchpad/stress/stress.py (results in *_s10x.json there).

| condition | N | stood (authors' success rule) | max wrist/joint speed ratio |
|---|---|---|---|
| baseline, fresh seed 101 | 60 | 54 (90 %) | 0.80 |
| shoulders, elbows and wrists at 80 % torque | 40 | 38 | 0.76 |
| command delay 20-30 ms (authors used 0-10) | 40 | 35 | 0.83 |
| friction 0.5-0.8 (no pads) | 40 | 40 | 0.71 |

Every failure except one is a fall back in the push, and all but two of them are at friction below 0.45.
- The selection-set numbers hold on a fresh seed: there is no sign of overfitting to seeds 7/11 *inside MuJoCo*.
- v8 is robust to the torque and latency changes tested, *in MuJoCo*.
- MuJoCo is therefore not where the doubt lies. The doubt is the MuJoCo-to-Isaac gap in the floor phase (0/36 before
  v8), which these tests cannot address.

## 2. The code that runs tomorrow is not the code that was reviewed and tested

`scripted/getup_runner_scripted.py` subclasses `scripted/getup_runner_base.py`. That file is a frozen copy of the
runner from 03:53 (md5 f6c2c3eb...). runner/getup_runner.py has changed since (md5 4c781191..., 1798 vs 1627 lines).
scripted/README.md still calls the copy "byte-identical", which is false. ROBOT_TEST_PLAN.md and PROTOCOL.md describe
the *new* runner. The differences that matter:

* **An upright robot is damped (plank fall) on a single fault.** The sub-reviewer drove the copy with synthetic
  inputs; every case below damped a standing robot:
  - lowstate stale 0.16 s once;
  - lowstate tick frozen 0.16 s;
  - one-sample dq spike;
  - tilt 35 deg once;
  - tilt above the plan's last envelope (17.3 deg) -> plan_deviation;
  - NaN quaternion -> exception;
  - two key presses within one tick (held key, double Ctrl-C);
  - SIGTERM;
  - a second Ctrl-C in POLICY_HOLD.

  The plan says "faults while upright are only noted". In this copy they are not.
* **The gate differs from what was simulated.** The copy uses tilt <= **5 deg** (PROTOCOL: 3; at 4.5 deg the simulated
  robot swung to 22-28 deg, at 6 deg it fell) and **raw** max |dq| over all 29 joints <= 0.25 rad/s (PROTOCOL: a raw
  0.25 "never passed in the simulator"). On a real robot with encoder noise the gate may never open. That is safe: the
  balancer holds indefinitely. But S4 cannot happen, and there is no way to force it.
* **The sonic.log order is reversed.** The runner counts only a `[start-gate] loaded` line written *after the runner
  started*. The documents say to start the deploy first and wait for `loaded`, then start the runner. Followed as
  written, the gate is never touched. Verified in code (base lines 865-870) and by the sub-reviewer's run.
* **No fall detection in the floor phase.** The tilt envelope is 180 deg (off) for rows 0-773 (0-15.5 s). The tilt
  fault needs `has_stood`. In a synthetic run, a robot tipped to 88 deg in the tuck phase kept receiving stiff commands
  (arm kp up to 3x, waist up to 4x SONIC) with no fault. Only the 0.6 rad leg-tracking abort, joint range or speed, or
  the operator stops it.
* **No trajectory pin.** 22 of the 87 npz files in traj/ pass every check (v4, v6, v7...). `--no-envelope-ok` bypasses
  the envelope check. Compare `sha256sum traj/getup_v8.npz` by hand.
* **Smaller items:**
  - A quaternion containing inf reads as tilt 0 (`min(1, nan)`).
  - Ctrl-Z or Ctrl-\ suspends or kills the runner without damping (cbreak keeps ISIG).
  - The 80 ms take-back window can produce one or two interleaved messages from two writers if SONIC is late. Bounded,
    but SONIC's latency on the Jetson is unmeasured.
* **Checked and correct:**
  - dry-run, check, record and replay create no lowcmd publisher.
  - On a lying robot, every key and the remote's B and L2+B damp within 2 ticks.
  - The precheck refuses face-down starts and out-of-range starts.
  - A pre-existing gate file is refused.
  - A stale sonic.log line is ignored.

**Fix before S4 (my recommendation): port ScriptedRunner onto the current runner/getup_runner.py.** It is not a
drop-in swap: the done/gate API changed (`FinishedCheck.update(t, s, height, tilt)`), and `main` calls
`policy_refusal`. After the port:
1. Rerun the 141 tests, the replay and the MuJoCo closed loop (sim_runner_test).
2. Add a trajectory sha256 to the layout.
3. Make the floor-phase envelope finite (for example 100 deg).
4. Change the order in the documents to "runner first, then deploy", or accept a `loaded` line newer than the runner's
   start time.

If the port is not done today, S3 is still acceptable *with a frame*, because the frame catches the plank fall. S4 is not.

## 3. Hand-over: what is missing for the robot

1. **Nobody sends the ZMQ start.** The runner does not, and the README lists it as "orchestrator duties". In Isaac the
   harness sent it 5-10 ms after SONIC's first command. On the robot nothing does it automatically. The physics:
   - Init Done comes at +0.5 s;
   - SONIC's WAIT_FOR_CONTROL PD hold cannot hold a free robot (falls in about 1.4 s, hf_smoke);
   - so the start must arrive within about 1 s of the gate.

   A person typing a command is not reliable enough for that. Needed: a small script that sends start + IDLE planner
   messages automatically when the runner touches the gate (it can watch the gate file), tested in the Isaac harness
   together with the real runner code.
2. **The patch fails unsafe.** `SONIC_STANDING_START_RAMP_S` is read only at the first INIT tick, after the gate.
   - If it is unset or invalid, or the pose is more than 1 rad from default, the patch prints a line and runs the
     **stock** ramp. That was measured as 0/18: the robot folds.
   - The runner checks only the `loaded` line, which needs only the gate variable.

   Fix: validate RAMP_S before the gate wait and `_Exit(2)` if it is bad. Make REFUSED at INIT exit instead of ramping
   stock. Until then, the `/proc/<pid>/environ` check in ROBOT_TEST_PLAN is mandatory, and someone must do it every
   time, including under sudo.
3. **The deploy load time on the Jetson and SONIC's first-command latency are unknown.** The take-back window is 80 ms.
   Measure the load time in S1 (start the patched deploy with the gate, robot lying, never touch the gate, then Ctrl-C:
   nothing is sent).
4. **After the hand-over:** in Isaac the robot drifted 0.6-0.7 m in 10 s of "idle", and one robot fell at 6.5 s. Whether
   the drift is one recovery step or a slow creep is not in the logs (no x/y logged). Keep 2 m clear and the frame on
   through the idle.

## 4. Stage-by-stage, tomorrow

| stage | decision | conditions |
|---|---|---|
| S0 desk | **GO** | Run scripted `check` and both `replay` commands. `sha256sum traj/getup_v9.npz` must equal the `traj_sha256` in `layout_scripted_g1.yaml` (the runner refuses any other file; since S8 there is no `getup.npz` alias). `pytest` in runner/ (141 pass). Note that this does not test the scripted base. |
| S1 read-only | **GO** | As planned. Must see: the B press in lowstate; lowstate >= 400/s; runner compute time; the FK height check against a tape measure. Also measure the patched deploy's load time on the Jetson with the gate closed. If B is not seen: S3 needs the frame *and* two people on stop. |
| S2 ramp-only, lying | **GO** | The scripted ramp goes to the trajectory's row-0 gains (waist 4x, arms 3x SONIC kp) with targets at the measured pose. Expect no motion. Do it twice, plus once with L2+B. Check that the limbs are soft after damping and that temperatures rise less than 5 C. |
| S3a sit-up only | **GO with a frame** (straps slack about 10 cm at standing height, and checked so they cannot catch the arms) | Dex3 removed, or padded and inspected. Thin rubber mat under the hands; hand-slide test first. Battery > 80 %. Motors < 45 C at start. The operator presses a key when the hands are planted and the robot is propped (about 9-10 s runner time): a lying or half-up robot is damped from about sitting height. Then inspect the wrists, hands and temperatures, and compare the log with MuJoCo (pelvis tilt about 26-31 deg when propped). |
| S3b full get-up, `--no-handover` | **GO with a frame, after a clean S3a** | At most 3 attempts, 5+ min apart, wrist and elbow temperature < 60 C before each. Nobody at the foot end or in front during the arm swing (9-16.5 s). Expect failures in the push; a fall back from sitting is low-energy. Once standing, the frame takes the weight before anyone presses `d`. With the current base, any fault while standing also damps: the frame must be there. |
| S4 hand-over | **NO-GO** until section 2 (port) and section 3 items 1-2 are done and rerun in Isaac with the real runner | If they are done today: GO with a frame only, patched deploy, environ checked, runner started before the deploy (or the log fix). Two clean runs needed. |
| S5 rehearsal from the bag | **NO-GO tomorrow** | Depends on S4 twice. |

On the catch person: I would not accept a catch person instead of a frame for S3 or S4. Reasons:
- The arm swing is fast and passes through the space in front of the robot.
- A damped 35 kg robot falls like a plank (floor at 1.1-1.25 s in sim).
- The stale base can trigger that plank fall from a single fault.

A catch person *in addition to* the frame, for lowering the robot, is fine.

## 5. Top 10 risks (ranked), with mitigation and check

1. **The floor phase fails on the real robot** (sim-to-sim already failed until one Isaac-selected variant; Isaac was
   not randomised).
   - Mitigation: frame, S3a then S3b, mat, at most 3 tries.
   - Check: compare the logged pelvis tilt and height in the push with the MuJoCo and Isaac traces. Report the phase
     where it fails.
2. **The stale runner base damps an upright robot on a single fault, and its gate is 5 deg / raw dq.**
   - Mitigation: port onto the current runner before S4; frame for S3.
   - Check: after the port, replay with an injected stale tick, a key pair and a dq spike while upright, and confirm
     POLICY_HOLD, not DAMP.
3. **No automatic ZMQ start: SONIC never enters CONTROL and the robot falls 1-2 s after the gate.**
   - Mitigation: a gate-triggered start sender, tested in Isaac with the runner.
   - Check: the deploy log shows `transitioning to CONTROL state` within 1 s of the gate.
4. **The patched deploy silently runs the stock ramp** (missing or invalid RAMP_S, or a pose more than 1 rad off).
   - Mitigation: patch it to exit instead; read `/proc/<pid>/environ` each run.
   - Check: the log shows `[standing-start] INIT ramp 0.5 s`. In a dry rehearsal, start the deploy with RAMP_S unset
     and the robot hanging or lying: the deploy should refuse.
5. **Wrist pitch on its end stop at 5 Nm saturated for several seconds, with Dex3 between the robot and the floor.**
   Wrist or finger damage is possible. If the wrist is pushed more than 0.10 rad past its range, a joint_range fault
   damps the robot mid-push (MuJoCo reached 0.05 past).
   - Mitigation: Dex3 off or padded; S3a stop after the sit-up; inspect.
   - Check: the logged wrist pitch angle and torque, and the fingers after every attempt.
6. **No arm torque margin** (elbows and wrist pitch saturated in 100 % of sim trials). Heat and battery sag lower the
   real limits. At 80 % arm torque MuJoCo still stood 38/40 (section 1a), so this matters less than I first thought.
   - Mitigation: battery > 80 %, cold motors, 5+ min between tries.
   - Check: per-joint temperatures and torque-clamp counts from `summary`.
7. **The joint_velocity fault trips on one raw sample at 0.9x the limit.** The sim maximum is 0.84-0.86x, at the moment
   the hands leave the floor. If it trips, the robot is damped from the crouch, and an encoder glitch does the same.
   - Mitigation: accept it for tomorrow (it fails low).
   - Check: the logged max |dq|/limit per joint; if it is near 0.9, filter it in the floor phase before the next try.
8. **Hand-to-floor friction.** MuJoCo success is 42/57 below friction 0.6. The Dex3 surface and the rubber mat are
   unmeasured.
   - Mitigation: mat, and a hand-slide test (tilt a mat with a hand on it and note the slip angle; tan of the angle >
     0.8 is wanted).
   - Check: watch for hands sliding back in the push.
9. **SONIC after the hand-over:** in Isaac the robot swayed to 7.5-10.6 deg, drifted 0.6-0.7 m, and fell once at 6.5 s
   (excluded as INVALID).
   - Mitigation: frame through the idle, 2 m clear; treat over 10 deg as a finding, not a failure.
   - Check: the runner's post-release log and SONIC's log.
10. **Timing on the real hardware** is unmeasured: the runner's 20 ms tick on the laptop, DDS latency, the Jetson
    deploy load and first command (80 ms take-back window). The sim's command delay was 0-10 ms. At 20-30 ms MuJoCo
    stood 35/40 (section 1a), and all 5 failures were at friction 0.30-0.37.
    - Mitigation: measure in S1 (compute time, lowstate rate, deploy load time).
    - Check: overrun counts in `summary`.

Also uncovered and low-ranked:
- Face-down start (no plan; the runner refuses it).
- Getting up after a SONIC fall (different start pose).
- What the G1 motors do when commands stop (sim: hold 0.1 s, then passive).
- The vendor mode after ReleaseMode (power cycle?).
- Hip roll is clamped at 88 Nm while the robot may have 139 Nm. That is conservative, so it is low risk.
- Hip yaw was not separately exercised (the plan keeps it near 0).
- Real floor and real IMU.
- The RL policy: no cleared policy exists (r14 is still training), so all policy S3+ stays blocked, as the plan already
  says.

## 6. Unverified (plainly)

Nothing in this work has run on a G1. Not verified:
- Any real friction, torque, temperature or latency.
- Dex3 contact.
- Whether the robot's B and L2+B reach the runner.
- The patched deploy built on the Jetson, and deploy.sh passing the environment through.
- The runner's gate and take-back code against the real deploy binary (Isaac used the harness's own gate).
- v8's retry and envelope in Isaac (offline replay only).
- The randomised Isaac v8 run (running; result not seen by me).
- Whether the 0.6-0.7 m drift is a step or a creep.
