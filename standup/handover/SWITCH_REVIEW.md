# Switch review: scripted get-up -> SONIC hand-over (2026-12-11, branch standup-switch)

Scope: the hand-over only (gate, silence, touch, deploy ramp, ZMQ start, CONTROL). Method: read the code, state each invariant, test it.
Nothing here ran on a robot, in Isaac, or with the deploy binary. Evidence is `file:line` in this tree, or a test that you can run:

* `standup/runner/tests/test_switch_invariants.py` (this review; 17 tests, 2 are `xfail(strict)` = known gaps)
* `standup/handover/tests/test_patch_config_cpp.py` (compiles the patch's own config block with g++ and runs 27 environments)
* `standup/handover/tests/test_switch_mujoco_smoke.py` and `standup/handover/switch_mujoco.py` (MuJoCo model of the switch)
* upstream: GR00T-WholeBodyControl 1e1ec4f, `gear_sonic_deploy/...g1_deploy_onnx_ref.cpp` (4535 lines). `git apply --check -p1` and
  `patch -p1 --dry-run` of `sonic_standing_start_v3.patch` on that file: **applies cleanly**.

Test results: `runner/tests` 210 passed, 9 skipped, 2 xfailed (the skips need onnxruntime, the policy ONNX or the robot tree). Before this
review: 2 failed. Cause of both: this import has no `policy/onnx/standup.onnx` (test_current_policy_is_refused_for_s3) and
`handover_common.py` imported `humanoid_arc_bme` from a hard-coded the dev host path. Fixed: env `ARC_BME_DIR`, and the ONNX test skips.

## 1. Invariant table

| # | invariant | status | where enforced / evidence |
|---|---|---|---|
| a1 | the runner will not start while a deploy runs | holds, with a false-positive | `getup_runner.py:1916,1925` refuse when `sonic_running()` (`:1759`) is not False (pgrep failed = refuse). Test: `test_sonic_running_*`. Same-host only, see B1. False positive: a `--sonic-log` path with `gear_sonic`/`g1_deploy` in it makes the scripted runner refuse itself (its cmdline has no `getup_runner`). |
| a2 | after the gate the runner sends nothing | holds | `maybe_open_gate` returns before `send` (`getup_runner.py:1325-1377`, scripted `getup_scripted.py:129`), phase GATE_OPEN sends nothing (`:1379-1415`). Test `test_gate_protocol_order_stop_then_touch` (existing) and MuJoCo mode A: 213/213 released, 0 commands after the touch. |
| a3 | take-back if the deploy refuses (exit 3) or is silent | holds | `deploy_failed()` read every tick in the window (`:1390-1392`), take-back in the same tick (`:1403-1415`); silence limit 80 ms from the LAST command (`:1396`, `HandoverCfg.sonic_wait_s` `:221`). Tests: `test_v3_deploy.py`, `test_silence_window_is_four_ticks`. |
| a4 | at most a bounded overlap if SONIC is late | holds (bounded) | SONIC at gate+120 ms: 4 runner commands overlap, then RELEASED and silence. Test `test_late_sonic_after_takeback_*`. |
| a5 | after RELEASED somebody commands the robot | **broken** (by design) | `RELEASED` is terminal (`getup_runner.py:1150-1154`): no watchdog, no take-back, no fault if SONIC dies or the robot falls (test `test_after_release_the_runner_is_silent_whatever_happens`). See S2. |
| b1 | gate values equal in runner, layout, harness, docs | holds (7 values) | tilt 3, gyro 0.25, dq legs+waist 0.3, arms 0.6 (EMA 0.2/tick), height 0.70, leg err 0.15, hold 0.5: `getup_runner.py:202-213`, `layout_scripted_g1.yaml:39-47`, `handover_common.py:THRESH`, PROTOCOL section 2, ROBOT_TEST_PLAN S4. Test `test_gate_values_*`. |
| b2 | gate = patch's pose check | **broken** | runner: legs only, 0.15 rad (`getup_runner.py:644`); patch: all 29 joints within 1.0 rad (`patch:51`). Arms/waist angles are never gated: a shoulder 0.9 rad off passes both (xfail test `test_gate_refuses_arm_far_from_sonic_default`). See S1. |
| b3 | silence limit the same in code and docs | mismatch (note) | code 0.08 s from our last command (`:221`); PROTOCOL section 4 "gate + 0.1 s"; ROBOT_TEST_PLAN "80 ms". xfail test `test_silence_limit_matches_protocol_text`. |
| b4 | FK height the same in runner and harness | mismatch (note) | runner `estimate_height` (sole points) reads higher than `handover_common.fk_pelvis_height` (ankle link): +0.2..+21 mm at legs +-0.05 rad, up to +42 mm at +-0.15 rad. Gate margin at the default pose is 57 mm, so no hole, but the Isaac-validated gate was stricter than the runner's. |
| c | SONIC in CONTROL within about 1 s | holds on paper, margin unmeasured | section 2. |
| d1 | missing / invalid SONIC_* variable -> no command | holds | patch `:71-86`; 27 environments through g++ (`test_config_fail_closed`): gate without ramp, empty gate, ramp <0.5, >3, nan, inf, negative, trailing junk, timeout <=0 / nan / 1e999 all exit 2. Runner side `deploy_env_check` + log lines (`sonic_start.py:198`, `getup_runner.py:1249`). |
| d2 | refused pose -> nothing sent | holds | patch `:154-160` exit 3 before any thread exists; runner takes back within a tick. |
| d3 | stale gate file | holds | runner refuses an existing gate and `.status` (`getup_runner.py:1893-1897`); patch ignores a touch before `loaded` (t0 - 10 ms, patch `:129`); a future mtime up to +1 s is accepted (patch `:131`), covered by the runner's refusal. |
| d4 | dead deploy before the gate | holds | pid check at the touch (`:1352`), `deploy_failed()`. Safe state: the get-up keeps balancing, indefinitely. |
| d5 | dead deploy after the touch, before its first command | holds | 80 ms take-back. |
| d6 | dead deploy after its first command / lost ZMQ peer after the gate | **broken** | nobody detects it (S2). Deploy-side: lowstate lost >0.5 s -> `Stop()` -> damping kp 0 kd 8 (upstream `CheckSafety`, `LOW_STATE_ABSENT_THRESHOLD` 500 ms) = a plank fall of a standing robot (hf4). |
| d7 | never the stock ramp on a free robot | holds for the sanctioned path | stock only if no SONIC_* variable is set; the runner requires config + gated mode + loaded lines and the /proc environ (`getup_runner.py:1249-1282`). Hole: an UNGATED deploy started later by hand while the runner waits is accepted as "SONIC took over" (S3). |
| e | traj hash pin | holds | sha256(`getup_v9.npz`) = layout pin `8000e3d2...982c`; `getup_v8.npz` = `d37309ee...3296` (comment in the layout). `traj/getup.npz` does NOT exist in this import (docs and `handover_plugin.py:56` default to it), see S8. Test `test_trajectory_hashes_*`. |
| f1 | default pose, joint order, kp, kd | holds | equal to upstream `policy_parameters.hpp` in runner, both layouts (yaml values rounded: 0.002), `policy/standup/robot_params.py`, `handover_common.py`, `gsim.py` (via robot_params). Test `test_default_pose_kp_kd_order_equal_upstream_everywhere`. |
| f2 | joint ranges | one deliberate mismatch | runner = upstream `g1_29dof.xml` (max diff 0). `player_core.JOINT_RANGE` (`player_core.py:22-27`) has waist roll/pitch +-0.2618 instead of +-0.52 (narrower, the safe direction). |
| f3 | effort / velocity | holds | runner = robot_params. Hip roll 88 Nm (runner/robot_params) vs the real motor 139 (conservative; known). |
| g | every fault that can fire while a retry is possible must not pre-empt the retry, and a real fault must still damp | partly | section 4. |

## 2. Timing: gate -> CONTROL (code, worst case)

| step | time | source |
|---|---|---|
| check holds 0.5 s, next runner tick decides, touch, ZMQ start sent in the same tick | 0 .. 20 ms after the check turns true; start goes out before the tick ends | `getup_runner.py:1360-1374`, `sonic_start.py:119-123` |
| deploy sees the file | poll 2 ms | patch `:145` |
| pose re-check, stale sample retry | 0 normally, up to 10 x 2 ms = 20 ms | patch `:154-159` |
| `InitControl()` + thread creation + first `rt/lowcmd` | writer 2 ms period + Jetson thread start + DDS: **unmeasured** | patch `:164`, upstream `:2750-2754, :2835` |
| runner take-back deadline | 80 ms after OUR last command = **60 ms after the touch** (the last command was one tick earlier) | `:1396` |
| ramp | 24 ticks (time_ = 0.02 .. 0.48), `Init Done` at the 25th increment (0.5000000000000001 >= 0.5), CONTROL on the next tick: **0.50 s (+-20 ms thread phase)** after the first command | upstream `InitControl` `:2903-2933`, `Control` `:3989-4010`; MuJoCo model `t_control_s` 0.50-0.51 |
| ZMQ start | latched in `operator_state.start` by the input thread (10 ms) long before Init Done; planner init (up to 5 s wait) runs in the INPUT thread, not the control thread | `zmq_manager.hpp:527-560` |
| first SONIC policy command after CONTROL entry | TensorRT inference + planner readiness on the Jetson: **unmeasured** | |

Worst case in code: about 0.5 s + 24 ms (+ unmeasured Jetson/DDS/inference). The budget is how long the robot lasts without a policy.
MuJoCo (this review, 501 randomised switches, ramp + PD hold only): **tilt passes 20 deg or the pelvis falls below 0.6 m at
0.72-1.06 s after the gate (median 0.86)**; the same model gives 0.96 s / 1.16 s for a free default-pose PD hold at rest (Isaac measured 1.4 s).
So after CONTROL entry the SONIC policy has about **0.2-0.5 s** to take over, and the real chain on the Jetson has never been timed.
Measure in S1/S4: gate touch -> first `rt/lowcmd` (runner log), `Init Done` -> `transitioning to CONTROL state`, and the first policy
command, from the deploy's own timestamps.

## 3. Findings

### Blockers (for S4 as the plan is written)
* **B1. The deployment topology cannot work as written.** Every check the runner does is same-host: `pgrep` (`getup_runner.py:1759`), the
  gate `touch` (`:1368`), the deploy's log file, `/proc/<pid>/environ` and the process list (`sonic_start.py:183-222`). PROTOCOL.md section 6
  builds and runs the deploy on the Jetson; ROBOT_TEST_PLAN.md (lines 84, 87, 124) puts the runner and the operator on "the machine wired to
  the robot" / the laptop. With the runner on the laptop the deploy is never found (`wait_for_deploy` waits 600 s, then REFUSED) and a
  touched gate on the laptop is never seen by the Jetson. Fail-closed, so nothing falls, but S4 cannot start. Decide: runner on the Jetson
  (tmux over ssh, `--iface` = the robot network port, deploy `--zmq-host 127.0.0.1`), and write it into PROTOCOL.md and the plan.

### Should-fix
* **S1. Gate does not check arm and waist angles.** Runner gate: 12 leg joints within 0.15 rad. Patch: 29 joints within 1.0 rad. The ramp
  then moves every other joint to the default in 0.5 s with SONIC gains (a shoulder 0.9 rad off = 1.8 rad/s). v9's end pose has arms equal to the
  default and waist pitch -0.03, so it does not bite today; a bad get-up could pass the gate with arms across the body. Fix: add an arm/waist
  limit (for example 0.3 rad) to `FinishedCheck` and the harness check, then flip the xfail test.
* **S2. After RELEASED nothing watches SONIC.** PROTOCOL section 4 lists "gate + 1.5 s no `transitioning to CONTROL state`" and "tilt > 20 deg
  or height < 0.6 m for 0-10 s" as abort conditions; the runner implements neither (`grep transitioning` finds nothing; RELEASED branch
  `getup_runner.py:1150` only logs). A lost ZMQ peer, a start that never arrived, or a deploy that died after its first command leaves a
  standing robot with no controller. The only things that would act are the frame and the deploy's own 500 ms lowstate watchdog (damping).
  Minimum: parse the `transitioning to CONTROL state` line and flag (print, status file) when it is missing 1.5 s after the touch; the
  operator then decides. Do NOT make the runner damp.
* **S3. An ungated deploy started mid-run is accepted as "SONIC took over".** A foreign writer while in HOLD_FOR_SONIC/GATE_OPEN is
  success (`getup_runner.py:1425-1437`, exit 0). If an operator starts a stock deploy by hand there, the runner correctly stops writing but
  reports a hand-over while the stock ramp folds the robot. Mitigation: after RELEASED, check the deploy process from the pid list taken
  at `wait_for_deploy` and the `[standing-start] pose captured` line; flag a mismatch.
* **S4. A single lost lowstate sample refuses the hand-over.** At the gate the patch retries a stale sample for 20 ms only (`patch:154`);
  more than 50 ms old at that moment -> exit 3, the deploy is gone and a new one needs a full model load (about 25 s on the workstation,
  Jetson unknown). Safe (the get-up keeps balancing) but it costs the attempt. Measure how often the Jetson's lowstate has gaps >50 ms.
* **S5. plan_deviation and the retry (the coordinator's hypothesis), see section 4.** Not confirmed for the two Isaac failures; two real
  gaps found.
* **S6. Any watchdog fault on a robot that is not yet upright damps it (terminal).** `decide_estop` returns `damp` for every reason when the
  posture is not upright (`getup_runner.py:607-623`), and DAMP only ends with the operator. While v9 lies curled waiting for the retry
  (rows 545-734, 3.7 s), a `joint_velocity` (2 samples above 0.9 x limit; OPUS risk 7: sim max 0.84-0.86), `joint_range`, overrun, or the
  player's leg tracking abort (`player_core.py:165`, 0.6 rad for 0.5 s) ends the attempt before the retry can run. Damping a robot lying on
  the floor is a safe state; the loss is the retry. Decide per fault whether it may be noted instead on the floor, with a finite limit.
* **S7. `sonic_running()` false positive** on the scripted runner's own path (above). Exclude the runner's own pid, not a name.
* **S8. `traj/getup.npz` is absent from this import.** README, STATUS, ROBOT_TEST_PLAN S0 ("sha256sum getup_v8 must match getup.npz") and
  `handover_plugin.py:56` use it. Without `SCRIPTED_TRAJ` the Isaac plugin fails with file-not-found (fail-closed). Either add it or change
  the docs to `getup_v9.npz`; the runner is unaffected (it pins by hash).
* **S9. `wait_for_deploy` does not notice a deploy that crashed before `loaded`** (for example port 5557 in use, the Isaac failure in OPUS
  section 1): there is no ERROR line, so it waits the full 600 s. Check the pid list for death.

### Notes
* N1. Between the deploy's ReleaseMode and the first ramp command the robot is lying and owned by the runner: ReleaseMode runs in the
  constructor (`upstream :2356`), minutes before the gate, and is a no-op once the runner released the vendor mode. Do not start the
  patched deploy while a vendor mode holds a standing robot (PROTOCOL section 7).
* N2. Gain step: the get-up holds the stand with legs 2x, waist 4x, arms 3x SONIC kp (`getup_v9` last row), and the ramp starts from the
  MEASURED angles at 1x gains. At capture the static error is zero, so the joint torque that held the robot drops to zero and the robot sags
  until the PD builds torque back up. MuJoCo: at CONTROL entry the pelvis is 2.2-4.0 cm lower, tilted 0-7.5 deg (median 3.3) with
  0.32-0.69 rad/s pitch rate; the gate allows 0.25 rad/s, so the switch itself injects 2-3x the gate's rate. Within the Isaac go limits
  (tilt < 10 deg, drop < 5 cm); no margin to add.
* N3. FK height mismatch (b4), waist range (f2), silence 0.08 vs 0.1 (b3).
* N4. strtod accepts a leading blank and hex floats (` 0.5`, `0x1p-1`); harmless, the runner's `float()` accepts the same strings.
* N5. Dex3: `InitControl` closes both hands during the ramp and opens them at Init Done (upstream `:2921-2929`). The runner never commands
  the hands; they change state at the gate. No balance effect expected, but fingers move 0.5 s while the robot is being caught.
* N6. Between CONTROL entry and planner readiness the policy runs with `operator_state.play = false` and `current_motion_` = the first CSV
  motion (planner not yet `planner_motion`; `zmq_manager.hpp:543-560`). Check on the Jetson that `[ZMQManager] motion name is planner_motion`
  appears within a few hundred ms of CONTROL, and which motion is first (the reference/example folder has dance, lunge, kick, squat clips).
* N7. Patch line by line: no race found in the gate loop (single thread before any other exists; `init_q_` is written before thread
  creation); `_Exit` skips destructors on purpose (nothing was started); status flips ok<->bad are immediate, bad->bad is rate-limited to 1/s
  (fine, the runner reads only the last line); C++20 build (`CXX_STANDARD 20`) so the in-class `static constexpr` duration is not an ODR
  problem; ramp tick count is exact for 0.5 (the 25th `time_ += 0.02` is 0.5000000000000001, not below 0.5), so the ramp is 24 commanded
  ticks + the Init Done tick; no integer overflow (`duration_cast<ms>().count()` is long).

## 4. plan_deviation and the retry (coordinator question)

Where it is computed:
* per-row tilt envelope: `player_core.py:162-163` (`tilt > tilt_lim[row]`); on the floor rows `tilt_lim` = 180 (off) up to row 784
  (v9: first limit row is 785, 49 deg); `player_core.validate` `:79-80` allows exactly this.
* leg tracking: `player_core.py:155,164-165`, `TRACK_ERR` 0.6 rad for `TRACK_TICKS` 25 ticks (0.5 s), against the last COMMAND, independent
  of the retry state (the counter is reset when a retry fires, `:139`).
* runner floor limit: `getup_scripted.py:81-102`: 110 deg, or 135 deg while a retry is left (`row <= retry_row + 50 = 784`, retries < 2, plan
  not frozen) or right after a retry, AND only if the pelvis x axis z > retry_fwd_z - 0.2 (`:99`, v9: > -0.2).
* acted on: `getup_scripted.py:122-128`: not upright -> `estop("plan_deviation")` -> damping; upright -> noted only.

Is it checked against the retried plan's clock? Yes. `Player.step` restarts the plan (`start(q, t)`, `player_core.py:130-141`) BEFORE the abort
conditions are evaluated (`:159`), so on the tick a retry fires `row` = 0 and `tilt_lim[0]` = 180; `getup_scripted.py:94` indexes
`tilt_lim` with the same `cmd["row"]`, and `retry_end_row` is in the same (restarted) row clock. A retry therefore cannot be pre-empted
by the abort of the same tick.

Is it pre-empted BEFORE the retry window? The player checks for a retry only in rows 734-784 (`player_core.py:130`, 1 s). The failed pushes
happen at rows 375-550. Between row 550 and 734 a fall can be damped by: the 110 deg limit (robot not on its back, x z <= -0.2), the
tracking abort, or any watchdog fault (S6). For the two Isaac failures (trials 5, 8) the code gives: damped at row 543 with 110 deg because
x axis z = -0.93 (rolled sideways then onto the front); the player's own retry rule needs x z > 0.0, so a retry would not have fired even
without the damping. That agrees with `runner/STATUS.md` "Isaac run_v9 diagnosis". The hypothesis (pre-emption of a retry that would have
fired) is **not supported by the code for those two**. I could not read the Isaac logs (not in this import).

MuJoCo check, 220 randomised v9 get-ups under the real runner (`switch_mujoco.py --mode A`): 213 reached the gate, 7 were damped with
`plan_deviation` (friction 0.30-0.39 in 6 of 7). Causes: 2 x "tilt 110 > 110 on the floor", robot face down (x z -0.99) after 1 retry
(rows 199, 230); 4 x "tilt 81-84 > 49 deg in phase rise" at row 785, i.e. the first envelope row, right after the retry window: 3 with the
2 retries used, 1 with 0 retries and x z -0.93 (not on its back, no retry possible); 1 x "tilt 58 > 56" at row 877 (0 retries, x z -0.54).
No case where a retry that the player would have fired was damped first.

What does hold: the player is damped, never retried, if it is on its front or side (by design), and the abort for a robot that did not
retry fires on the first row with an envelope (785). If the retry should also catch "sitting up but at 81-84 deg at row 785", the
window (50 rows) or the envelope start would have to change; that is a plan decision, not a switch property.

## 5. MuJoCo switch result (ramp + PD only; the SONIC policy is NOT modelled)

`standup/handover/switch_mujoco.py`: the gate as the runner applies it, then the patch's ramp (capture measured angles, 24 ticks to the
default, SONIC kp/kd, then hold). Sim: `scripted/gsim.py` (5 ms physics, friction 0.3-1.5, torso mass -1..+3 kg, kp/kd x0.8-1.2, 0-2 steps
command delay, self-collision on, v9). Deploy latency 2-10 ms random (sweep 5/30/60/79 ms: no effect on the state at CONTROL).
Calibration: a free default-pose PD hold topples at 0.96 s (tilt 20) / 1.16 s (z 0.6) in this model; Isaac measured 1.4 s. The stock ramp
(target recomputed from the current angle each tick, 3 s) falls in 0.44-1.1 s in 33/33 (Isaac 0/18 survived).

| mode | what | N (reached gate) | falls within 10 s | state at CONTROL entry (tilt / pelvis drop / pitch rate) |
|---|---|---|---|---|
| A | real `ScriptedRunner` closed loop from lying, v9, real gate, log lines, `.status`, `SonicStarter` | 213 of 220 (7 damped, section 4) | 213/213 (PD hold alone, expected) | tilt 0.8-5.8 deg, drop 2.2-4.0 cm, 0.36-0.66 rad/s |
| B | standing, random leg/arm/waist offsets, settled by the scripted balancer, runner's `FinishedCheck` opens the gate | 288 of 320 (32 fell before the gate) | 288/288 | tilt 0.0-7.5 deg, drop 2.2-3.8 cm, 0.32-0.69 rad/s |
| pooled | | 501 | 501/501, fall time 0.72-1.06 s (lower 95 % bound on the fall rate 99.3 %) | outside (tilt < 10 deg, drop < 5 cm): **0/501, upper 95 % bound 0.73 %** (Clopper-Pearson, two-sided) |

Reading: the "failure rate" of ramp + hold is 100 %, because no PD hold keeps a free G1 up (known, PROTOCOL section 0); the number that
bounds the switch is the state SONIC receives. 0/501 outside the Isaac go limits, upper bound 0.73 %. The surrogate with the scripted
balancer on top of SONIC gains (`--post balancer`, N=87, NOT SONIC) also fell in 87/87 (0.76-1.52 s). Gate coverage in B: tilt up to 2.99,
gyro up to 0.10 (limit 0.25), leg error up to 0.097 (limit 0.15), dq 0.28: the gate's gyro and leg-error edges are NOT covered; use the Isaac
campaign (CAMPAIGN.md) for those.

## 6. Resolution (2026-12-11, branch standup-demo): each finding, the invariant restored, the test

| id | status | invariant now held | test |
|---|---|---|---|
| B1 topology | fixed (enforced) | runner and deploy on ONE host (Jetson): ZMQ sender binds loopback, deploy cmdline `--zmq-host` must be loopback and the port must match, gate dir not on a network FS, refusal text says so; PROTOCOL section 6 and ROBOT_TEST_PLAN corrected | `runner/tests/test_topology.py` (28) |
| S1 gate arm/waist | fixed | the gate is ONE definition (`runner/gate_spec.py`) used by runner, harness (`handover_common.py`), `bc/rollout.py` and the generated doc tables; arm 0.30, waist/legs 0.15 rad from MuJoCo v9 N=200 (max 0.058/0.018/0.052) | `test_gate_mujoco.py`, `test_switch_invariants.py` |
| b2 dq definition | resolved | EMA alpha 0.2 per tick of |dq| per group (legs+waist 0.3, arms 0.6 rad/s); raw 0.25 in `bc/rollout.gate_task` is informational only | gate_spec tests |
| b3 silence 0.08 vs 0.1 s | resolved | 80 ms after the runner's LAST command (= 60 ms after the touch); 0.1 s after the touch would be 0.12 s of silence, longer than the sim's 0.1 s hold | `test_silence_*` |
| b4 FK height offset | resolved | harness FK is the runner's `estimate_height` (MuJoCo truth: runner reads 0.1-6.5 mm LOW, conservative; the old harness read up to 39 mm low); NOTE for Isaac: the stand-in `root_height` moves by < 1 mm at the default pose | `test_gate_mujoco.py::fk_truth` |
| S2 post-release | fixed | after RELEASED the runner never publishes (send guard, `sent_after_release`); it watches read only: CONTROL within ramp + 0.10 s, tilt < 20 deg / height > 0.6 m, writer alive, no deploy safety stop; violation = alarm + exit 5; only action: the deploy's own stop, once, only when the robot is down and the gate was ours | `test_post_release.py` (one test per branch, fake deploy) |
| S3 hand-started deploy | fixed | a writer with a gate file and no touch = exit 4 + alarm `unexpected_writer`; a writer without a `pose captured` log line = alarm `writer_not_gated_deploy`; the no-gate stock-deploy path B is unchanged (exit 0) | `test_post_release.py` |
| S4 lost lowstate sample | partly (runner side only) | the gate is not touched while rt/lowstate had a gap > 20 ms in the last 0.5 s, so the deploy's 50 ms refusal cannot be triggered by a gap we already saw. NOT done: a gap AFTER the touch still kills the deploy (patch unchanged: its 10 x 2 ms retry must stay inside the 60 ms take-back budget and the binary cannot be built here); exit 3 still means restart the deploy | `test_post_release.py::test_s4_*` |
| S5 | open (analysis, section 4) | unchanged | |
| S6 fault on a not-yet-upright robot | fixed (scripted runner) | on the floor in the plan phase joint-speed, overrun and leg-tracking faults are noted for at most 25 (75) ticks per 3 s, then damp; all hard faults damp at once; an upright robot is never touched | `test_scripted.py::test_s6_*` |
| S7 sonic_running false positive | fixed | own pid and ancestors are excluded; deploys are found by binary name | `test_sonic_running_does_not_see_itself_or_its_ancestors` |
| S8 getup.npz | fixed | there is no alias: docs, layout comment, plugin default and the robot-day commands name `getup_v9.npz` (pinned sha) | `test_no_default_or_command_points_at_the_missing_alias_S8` |
| S9 wait_for_deploy hang | fixed | a deploy that exits before `loaded` (seen process gone, or config line and no process for 2 s) ends the wait at once; remote-configured deploy refused | `test_topology.py` |

