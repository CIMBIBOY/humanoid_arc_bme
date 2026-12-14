# front (face-down get-up) - REPORT (2026-12-13)

## 1. Result in one paragraph
The requested kneeling route (prone -> both knees -> half-kneel -> stand, hands never touching floor or body) was NOT completed.
What works in simulation (MuJoCo, calibrated model, self-collision ON): prone -> arm choreography -> all-fours on elbows+knees -> sitting on the heels
(seiza) -> upright two-knee kneel, hands free (t_floor = t_self = 0 after the start lift-off). It is blocked at kneel -> half-kneel (single-shin
support is an unstable inverted pendulum, see section 5). Per the fallback in the brief I built a hands-free ROLL prone -> supine
(CMA, closed loop through the Player) joined to the existing hands-free back plan candA9. The roll reaches supine in 20/20 on each of P0/P1/P2;
strict hand clearance (0 s hand contact) and the back plan's own success rate are in the tables (sections 4, 6).
Orchestrator note: every number below was measured with robot self-collision ON (GSIM_SELFCOL=1 and rand["self_collision"]=True).

Environment for every command (from `standup/scripted`):
`export GR00T_WBC_DIR=/home/satiadmin/isaacsim/GR00T-WholeBodyControl GSIM_SELFCOL=1 MUJOCO_GL=egl OMP_NUM_THREADS=1`
and python `/home/satiadmin/isaacsim/venvs/standup/bin/python`.

## 2. What was built (all uncommitted in the worktree; no existing file changed behaviour)
Changed (opt-in additions only):
- `standup/scripted/gsim.py`: `PRONE_ANGLES`, `Sim.reset_prone(rng, joint_noise, yaw, q_prone, arm_var, settle)` (new; `reset_lying` untouched).
- `standup/scripted/player_core.py`: optional plan keys `fb_row, fb_k, fb_kd, fb_cap, fb_vec` = pelvis-roll feedback (waist roll / hip roll counter-lean) on flagged
  rows, plus their `validate` checks. A plan without these keys plays bit-identically (test `test_front_fb.py::test_without_keys_nothing_changes`;
  `test_roll_term.py` still passes). NOT used by the delivered plan (it was meant for the single-shin balance step that did not work).
- `standup/runner/getup_scripted.py`: layout field `scripted.start_pose: prone` -> precheck "face down within 25 deg" (`PRONE_MAX_DEG`) instead of
  "face up"; absent / `supine` = unchanged ("not face up" stays, nothing weakened); other value refused; prone plan never repositions.
New:
- `standup/scripted/traj/getup_front_v1.npz` (fallback plan, see section 6), `standup/runner/layout_scripted_g1_front_v1.yaml` (sha256 pinned, `start_pose: prone`,
  floor tilt limit 165 deg because the roll turns the pelvis upside down).
- tests: `runner/tests/test_front_prone.py` (5), `test_front_fb.py` (4), `test_front_plan.py` (3).
- `standup/scripted/hf_front.py` (pose helpers, keyframe rollouts from a prone start, `run_plan` = closed loop through the Player with the F4 metrics),
  `hf_front_plan.py` (`plan_roll(keys, base=...)`: roll keys + any back plan, default candA9; `plan(keys)`: floor keys + v9 tail, unused).
- research tooling in `standup/scripted/night/front/` (static pose CMA `static_gen.py`, stage CMA `stage2.py`, roll CMA `cma_roll.py`, evaluation `eval_sets.py`,
  plan builder `make_front_v1.py`, many probes) and result JSONs in `night/front/data/` (scratch copies under the session scratchpad; `static_gen.OUT` points there).

## 3. F1 - prone resets (done)
20 resets, `H.conditions(101, 20, cal=True)`, `Sim.reset_prone` (pelvis pitch +90 deg +-0.1, roll +-0.15, random yaw, arms abducted `PRONE_ANGLES`, joint noise 0.15, 1 s settle):
20/20 settle face down (gravity in pelvis x >= 0.93, pelvis z 0.084-0.137 m, tilt 89-95 deg); after 1 s extra hold max joint speed < 0.05 rad/s in 14-16 of 20.
Start-pose hand contact is reported separately from get-up contact: hand/wrist-floor contact in 20/20 at the start (a face-down fall pose lies on the hands/wrists),
hand-body self contact in 12/20 (with arms at the sides it was 19/20, hence the abducted start pose). `hf_front.run_plan` splits "start lift-off"
(ticks until the first contact-free 0.3 s window, reported as liftoff_s / tf_start / ts_start; 0.14-0.56 s in the runs) from get-up contact (tf_getup / ts_getup,
the numbers that must be 0).

## 4. F2 - feasibility study (calibrated model, torso +3.5 kg, gains arm x3 / leg x2 / waist x4, physics settle, self-collision on)
Static poses (CMA over the joint angles, contact-set penalties; torques as fraction of `gsim.EFF`):
| pose | pelvis z | pelvis tilt | floor contacts | hand clearance | max torque/EFF | key angles |
|---|---|---|---|---|---|---|
| all-fours on elbows + knees | 0.35 | ~104 deg | elbows, knees | 0.10 m | < 0.35 | hip -2.16, knee 2.29, ankle -0.39, shoulder pitch -2.57 |
| sphinx on elbows + toes | chest 0.17 | - | elbows, toes | clear | - | - |
| seiza (sit on heels, torso upright) | 0.33 | 7 deg | knees, feet | 0.115 m | 0.21 | hip -1.2, knee 2.84, ankle 0.25 |
| upright kneel | 0.50 | 1-4 deg | knees, feet | clear | low | hip -0.02, knee 1.69, ankle 0.06 |
| half-kneel (left foot flat, right knee) | 0.52 | ~14 deg | left foot, right knee+ankle | clear | < 0.7 | left foot ~0.07 m ahead of pelvis, right ankle -0.29 |
| lunge (front foot flat, rear toes) | 0.54 | - | both feet | clear | < 0.7 | front ankle +0.39, rear ankle -0.36 (dz 0.017: slowly moving) |
Findings: (1) the ankle range is the constraint for toes-tucked kneeling: the foot points straight down at ankle ~0 (toes on the floor), plantar-flexion
max 0.52 cannot lay the foot flat, so the shin never lies flat; kneeling contacts are knee + toe/ankle link. (2) Elbow height: shoulder-elbow 0.2 m, elbow-wrist 0.18 m;
with the elbows on the floor the shoulders reach only ~0.25 m, so the torso cannot be raised upright on the elbows - the hands-free torso has to come up
over the legs. (3) Upper-body torques in all-fours/seiza stay below 0.35 EFF; joint limits are respected by the Player clamps (range - 0.02).
(4) Single-shin support (kneel shifted onto one knee, `kl`/`kt` searches) found NO stable pose: it is an inverted pendulum about the shin axis
that open-loop PD cannot hold (hip-roll shift: COM crosses the knee line at ~3.7 s and the robot tips over in 0.5 s, also with an added pelvis-roll feedback law, both signs).
Ankle strategy toes-tucked vs flat: tucked used everywhere on the knees, flat only in the half-kneel / lunge ends.

## 5. F3 - what was tried for the kneeling route (and why it stopped)
Chain that works open-loop and closed-loop through the Player (stage CMA, `night/front/stage2.py`; times are plan time):
prone -> arm choreography (arm1.json: 2 arm waypoints, lift hands off the floor in ~0.3-0.6 s) -> all-fours on elbows+knees (t ~ 5 s)
-> k1: seiza, hands free (stg_k1.json) -> k2: upright kneel, pelvis z ~0.42 m, hands free (stg_k2.json), t ~ 11.6 s.
Dead ends (each with what was tried):
1. Squat route: elbow-supported two-foot squat (pelvis 0.40 m) is reachable, but releasing into the v9 hands-free squat pose (Q_SQ) fails: COM ~0.30 m ahead of
   the feet, the torso cannot rise on the elbows; hands-free hinge/bow static search found nothing stable. Seiza -> Q_SQ directly also falls forward onto the hands.
2. Elbow-supported half-kneel (all-fours -> left foot planted, right knee down, elbows on floor: stable, stage h1, z 0.38) -> hands-free half-kneel (u1, 3 keys,
   40 gens CMA): the CMA ends in "hips up, torso on the floor" local optima (cost 6-10, best 5.9; the robot never gets the torso over the polygon.
3. Upright kneel -> half-kneel by lateral shift (k3: 2 keys ~18 gens, 3 keys ~9 gens, with the optional roll feedback): falls sideways (see F2 finding 4). Hand probing:
   same-sign hip roll 0.22-0.26 shifts the COM onto the right knee line and lifts the left knee, then the body rolls over the shin within 0.5 s.
4. Not reached: half-kneel -> stand (`stag` static pose search exists, no stage run), so no stand-up from the kneeling chain was built; the plan with the v9 tail
   (`hf_front_plan.plan`) was prepared for the squat-ending variant and is unused.
What I would try next (unverified): a hand-tuned or CMA-tuned dynamic single-shin step with COM-based (not pelvis-roll) feedback in the Player; or a kneel ->
squat by planting both feet in one motion with the arms swung forward as counterweight (stage `q3` is implemented in stage2.py, not run); or a 3-point step
using a forearm on the floor during the foot placement (forearms are allowed).

## 6. F4 - evaluation sets and results (self-collision ON everywhere)
Sets (20 conditions each, `H.conditions(101, 20, cal=True)`, closed loop through `player_core.Player` from `Sim.reset_prone`, `hf_front.run_plan`, `night/front/eval_sets.py`):
P0 = the 20 prone resets as they come (random yaw, friction/kp/kd/dmass/delay randomisation of `opt_stage.sample_cond`); P1 = P0 + arm-pose variation (`arm_var` 0.3)
+ floor friction U(0.6, 1.0); P2 = P0 + torso COM dy = +-0.015 m (alternating) + left-leg kp x 0.9.
Pass for the roll (the delivered stage): no abort, supine at the end (gravity in pelvis x < -0.8), hand floor/hand-body contact after the start lift-off = 0 s, lift-off within 2 s.
Training conditions of the CMA were seed 7 (4 plain, 4 P1-like, 4 P2-like), not the evaluation seed 101.

A. Roll prone -> supine only (`roll:` plan, 7 s of plan), final solution `data/roll_final.json`:
| set | supine | strict pass (hand contact 0) | hand floor >0 / hand-body >0 | lift-off max | worst hand clearance | peak torque / EFF | heat max (Monitor proxy) |
|---|---|---|---|---|---|---|---|
| P0 | 20/20 | 18/20 | 2 (0.01 s each = 2 physics substeps) / 0 | 0.44 s | -0.001 m | 1.00 (clipped at EFF, joints 6/14/21/23) | 1.45 |
| P1 | 20/20 | 19/20 | 1 (0.01 s) / 0 | 1.62 s | -0.002 m | 1.00 | 2.01 |
| P2 | 20/20 | 20/20 | 0 / 0 | 0.44 s | +0.005 m | 1.00 | 1.41 |
No aborts in 60 runs. Pelvis tilt reaches 130-136 deg on the roll rows (upside-down pelvis while rolling). Peak torque "1.00" means the commanded torque
reaches the torque-speed limit EFF (it is clipped there, so never above); the joints that saturate are the hip pitch / waist pitch / arms during the swing.
Unverified: whether the real robot's motors/temperature tolerate this swing (heat proxy is low compared with the back plan, 4.2-4.5 for the full plan).
A hand clearance of ~0 means the hands pass within millimetres of the floor/body without the monitor counting contact; margin is thin.

B. Full plan `traj/getup_front_v1.npz` = roll (rows 0-352) + candA9 unchanged (rows 353-1272, 25.5 s). Supine after the roll 60/60; standing (pelvis z > 0.70, tilt < 5 deg, 1 s) after candA9:
| set | stood | hand-body contact in the back part (all 20) |
|---|---|---|
| P0 | 5/20 | candA9 self-contact 2.2-2.8 s per run |
| P1 | 4/20 | same |
| P2 | 5/20 | same |
Reference: candA9 alone from `reset_lying` on the same 20 conditions (cal, self-collision on): stood 4/20, hand-body contact in 20/20, 16 aborts. So the roll does not
reduce the back plan's success; the limit is the back plan (candA9 was not tuned for the calibrated model + self-collision; the "hands-free" back plan in the
other worktree should replace it: `hf_front_plan.plan_roll(keys, base="traj/<new back plan>.npz")` then `make_front_v1.py`-style save and pin).
=> The 20/20 "stood with hands free" target is NOT met for the face-down plan; the face-down-specific part (prone -> supine) meets it in 57/60 strict, 60/60 supine.

C. Kneeling chain (partial, prone -> upright kneel, `chain:k1,k2`, Player closed loop, plan `night/front/chain.py`): ends upright on both knees (pelvis z 0.31-0.45 median 0.44, tilt < 40):
P0 18/20, P1 20/20, P2 10/20 (sag / fall back when the COM/leg-kp perturbation is added). Hand contact is NOT clean in this chain: median 0.14 s hand-floor contact after lift-off
(arm swing grazes the floor; open-loop CMA rollouts had ~0), hand-body contact up to 2.2 s in P2. Not a deliverable plan.

## 7. F5 - deliverables
- `standup/scripted/traj/getup_front_v1.npz`: the FALLBACK plan (roll + candA9), NOT the kneeling plan. Build: `python night/front/make_front_v1.py night/front/data/roll_final.json`
  (sha256 d2a5c4c336db7932172bdde988ecc5a43abe28106ae58685c8c48ff8b88cdb7a). `validate(tr, need_envelope=True)` = [] (the candA9 stance rows keep their envelope; the roll rows have bal 0, tilt_lim 180).
- `standup/runner/layout_scripted_g1_front_v1.yaml`: copy of the candA9 layout with that sha256 pinned, `scripted.start_pose: prone`, `floor_tilt_max_deg` / `floor_tilt_max_retry_deg` 165
  (needed: the roll passes tilt 136 deg; this also loosens the sit-up floor check from 110 to 165 for this layout only). `layout_scripted_g1_t90/candA9.yaml` untouched.
- `getup_scripted.py` precheck: default (supine) unchanged and still refuses face-down ("not face up"); `scripted.start_pose: prone` switches to "face down within 25 deg" (tests: `test_front_prone.py`).
  Everything else (temperature, rate, lying) still applies. Not run on the real runner (no robot / ramp-only not run: sim only).
- Tests: `cd standup && python -m pytest -q runner/tests/test_roll_term.py runner/tests/test_scripted.py runner/tests/test_front_prone.py runner/tests/test_front_fb.py runner/tests/test_front_plan.py`
  -> 58 passed, 1 skipped; whole `runner/tests`: 309 passed, 10 skipped. `getup_v9.npz` / `getup_candA9.npz` are byte-identical (no write), and the Player plays plans without `fb_*` keys unchanged.

## 8. Reproduce
From `standup/scripted` with the environment of section 1:
- F1: `python -c "import hf_front as F; ..."` or see `night/front/f1_test.py`.
- Static poses: `night/front/run_static.sh kneel:30 seiza:30 ...` (writes `<kind>.json`); stage chain: `python night/front/stage2.py k1 30 3 24 resume_old3`, `... k2 30 1 24`
  (needs `arm1.json`, `stg_h1.json` etc. in `static_gen.OUT`, copies are in `night/front/data/`).
- Roll: `python night/front/cma_roll.py 60 1 6` (open-loop start), then closed-loop refinement `... cma_roll.py 22 12 6 resume 11` (starts from `roll5.json`); final = `data/roll_final.json`.
- Evaluation: `python night/front/eval_sets.py roll:roll8.json P0,P1,P2 20 roll` (supine only), `python night/front/eval_sets.py traj/getup_front_v1.npz P0,P1,P2 20 full`,
  `python night/front/eval_sets.py chain:k1,k2 P0,P1,P2 20 kneel`. Baseline: `python night/front/base_candA9.py`.
Caveats: the scripts read/write the session scratchpad (`static_gen.OUT`); results used are copied to `night/front/data/`. Hand-contact lift-off is defined as the first contact-free 0.3 s
window (a CMA that delays lift-off could cheat the metric; the final solution is checked with `liftoff_s <= 2 s`, max 1.62 s).

## 9. What failed / is left
- Kneeling route stuck at kneel -> half-kneel (section 5); half-kneel -> stand not built; the 20/20 stand-up with hands free from prone is not achieved.
- Fallback gives only the prone -> supine half; the stand-up quality after it is that of the back plan (4-6/20 for candA9 under cal + self-collision).
- Not done: Isaac Sim / robot checks (forbidden), retry logic for a failed roll (the plan has none; a roll that stalls would abort on the Player's tilt/leg-tracking guards),
  roll robustness to larger perturbations (ground slope, heavier delay), roll with hands on the real Dex3 (collision geometry of the fingers is approximated in the sim).

# Round 2 - forearm-tripod low lunge (kneeling route, second path)
All numbers below were measured with self-collision ON (`GSIM_SELFCOL=1`, plus `rand["self_collision"]` set inside `run_plan`), calibrated model, `H.conditions(101,20,cal=True)`,
P0 / P1 (yaw + arm-pose var 0.3 + friction U(0.6,1.0)) / P2 (torso COM dy +-0.015 m + left-leg kp x0.9), strict hand rule (hand_*, wrist_pitch, wrist_yaw touching neither floor nor body
after the first contact-free 0.3 s window; lift-off must be <= 2 s). Pool <= 6. The delivered roll plan (`getup_front_v1.npz`, sha256 d2a5c4c3...b7c) and its layout are unchanged; no `getup_front_v2.npz` was built
because the full stand was not reached.

## R2.1 Result per stage (n/20 on P0 / P1 / P2)
| stage | criterion | P0 | P1 | P2 |
|---|---|---|---|---|
| A. elbow tripod, foot planted (strict) | left foot FLAT (>=4 floor contacts) and >= 0.25 m ahead of pelvis, right knee + forearm/shoulder-yaw down, pelvis roll < 0.4, hands clean | 0 | 0 | 0 |
| A'. same, loose | left foot touching (any contact), right knee down, forearm down, hands clean, lift-off <= 2 s (`tri_entry2`) | 19 (14 incl. foot>=2 and roll<0.4) | 19 (15) | 19 (13) |
| B. elbows unloaded (hands-free, only foot + knee/toe on floor) | left foot >=4 contacts, knee, no elbow/forearm contact | 0 | 0 | 0 |
| C. upright half-kneel (pelvis tilt < 25, z > 0.25, hands free) | | 0 | 0 | 0 |
| D. standing | | 0 | 0 | 0 |
Hand rule in stage A': hand-floor > 0 in 1 / 0 / 1 conditions, hand-self 0; lift-off max 0.70 / 7.5 (one cond) / 0.66 s; min hand clearance 0.000 (grazes; not clean by a margin).
Torque: all rollouts hit the EFF clip (tau_peak 1.00) during the entry (shoulder/leg swing). Monitor heat max 2.1 (P0, P2), 7.3 (P1, the one slow cond).
Stage A' (13-15 of 20) passes only because the foot criterion is loose: in the final state the left foot is 0.05-0.17 m ahead of the pelvis (median 0.09) and touches with 1-2 contacts, i.e. it is
the "front foot only ~0.07 m ahead" dead end 3 again. Strict stage A: 0/20 on every set. Stages B, C, D were never reached, so their rows are 0 by construction (best rock-back rollout hovers on the tripod:
elbow contact 20/20, pelvis tilt median 104 deg, z 0.38).

## R2.2 What was built and tried (all files in `night/front/`, none touch the delivered plan)
- `tripod.py` (static CMA, physics settle, strict hand rule): the forearm tripod EXISTS statically: left foot flat 0.29-0.33 m ahead of the pelvis (nz 0.91-1.0, 4 floor contacts), right knee + right
  elbow/shoulder-yaw down, pelvis z 0.34-0.41, left-leg torque 0.55-0.64 EFF, hands 0.02-0.07 m clear (`data/tripod2.json`, `data/tripod.json`). Reviewer claim "two elbows + rear knee" NOT verified:
  in no solution the LEFT elbow reaches the floor (the left foot occupies that side, foot lateral offset 0.36 m); it is a 3-contact tripod (right elbow, right knee, left foot) with pelvis roll ~0.2.
- `hk2.py`, `hs.py` (static half-kneel search, settle-based): converged to double-knee or torso-on-floor; no stable half-kneel with the foot >= 0.3 m ahead by settle-only search.
- `hk3.py` (kinematic consistency cost via `place_on_feet` + support-hull margin, then settle): FOUND a hands-free static half-kneel with the front foot 0.28 m ahead (foot flat, 6 contacts,
  right knee + right toe down, pelvis z 0.37, pelvis tilt 16 deg, torque 0.51 EFF, hand clearance ok): `data/hk3.json`. Caveat: the foot sits 0.30 m lateral (wide stance), so it is a wide lunge, not an in-line half-kneel.
- Dynamic entry prone -> all-fours (arm1) -> tripod: `stage2.py t1` (open loop, cost ~11-15, geometry missed: xf 0.23, roll 0.41, yf 0.53), then closed loop through the Player `cma_tri.py`
  (16 params = arm1 + tripod move time; cost with xf/flat-foot/roll terms): `data/tri_entry.json`, `data/tri_entry2.json`. The prefix all-fours puts the foot behind the pelvis (xf -0.34);
  the fast hip-flexion step lands it only 0.06-0.10 m ahead (`entry_view.py` trace), the CMA cost stalls at 12.7 (20 gens, cost terms for xf/nfoot not satisfied by any rollout).
- Kinematic quasi-static path tripod -> half-kneel (`kinpath.py`: place_on_feet + hull margin >= 0.045 + knee on floor + no stray contacts, 10 steps, tilt targets 96..10) exists
  (`data/kinpath.json`), but replayed dynamically (`path_run.py`, 1.2 s per step) the left foot lifts (1 contact) at the first step and the pelvis drops onto the right thigh (z 0.19) by 4.5 s.
- Closed-loop CMA of the rock-back (`cma_rock.py`: poses interpolated along the kinpath + 6 joint offsets, 12 conditions of P0/P1/P2 style, cost incl. min pelvis z): the first run (14 gens)
  all collapse (cost 9.5 per cond, pelvis z 0.17, tilt 83); after adding a z shaping term the search converged on NOT moving (stays on the tripod, tilt 104, z 0.38, cost 16): any elbow unload
  commands made the pelvis fall sideways onto the right hip/thigh. Best `data/rock.json`; evaluation `eval_sets.py f2r:rock P0,P1,P2 20 unl` -> 0/0/0.
- Reviewer's step 2 (closed-loop COM feedback with front hip/knee pitch and front ankle/hip roll) was NOT implemented: `balance.py` is a standing balancer (feet-based COM point), a general
  full-kinematics COM estimator would be new opt-in Player code. This is the most plausible missing ingredient: the rock-back is an unstable (inverted-pendulum like, lateral = line contact
  knee + foot edge) phase and open-loop CMA over key poses did not find it with 12 randomised conditions.

## R2.3 Verdict on the reviewer's plan
- Static feasibility: tripod pose (3 contacts, foot 0.3 ahead) and hands-free wide half-kneel (foot 0.28 ahead) both exist in this model with torque margin (<= 0.64 EFF). Verified.
- "Two elbows" tripod: not found (only one elbow reaches the floor). Not verified.
- Dynamic open-loop entry with the foot planted 0.3 m ahead: not achieved (foot lands 0.06-0.10 m ahead; hips cannot be pulled back under the planted foot while the hands stay off the floor).
- Rock-back / unload transition: open-loop key-pose CMA collapses or freezes; needs COM-based feedback (not built). No stable result, 0/20.
- Open next steps if continued: (1) opt-in Player COM feedback (full-kinematics COM, IMU) on front hip/knee pitch and ankle/hip roll; (2) add the hk3 pose as target of the rock stage and start the
  rock search from a settled tripod (not from the dynamic entry); (3) a heavier-weight foot placement: plant the foot first from a high-kneeling/sphinx pose rather than from all-fours.

## R2.4 Reproduce (from `standup/scripted`, env of section 1; scratch results in `static_gen.OUT`, copies in `night/front/data/`)
- `python night/front/tripod.py 120 0.30 tripod2`; `python night/front/hk3.py 80 0.22 hk3 0.0`; `python night/front/kinpath.py`; `python night/front/path_run.py kinpath 1.2`.
- `python night/front/cma_tri.py 40 3 6 tri_entry tri_entry2` (first stage `... cma_tri.py 30 1 6`), `python night/front/cma_rock.py 30 2 6`, replay `night/front/entry_view.py tri_entry2`, `night/front/rock_view.py`.
- Evaluation: `python night/front/eval_sets.py f2e:tri_entry2 P0,P1,P2 20 tri`, `python night/front/eval_sets.py f2r:rock P0,P1,P2 20 unl` (modes tri / unl / hk added).
- Checks: required `pytest -q runner/tests/test_roll_term.py runner/tests/test_scripted.py` + my three front test files -> 58 passed, 1 skipped (unchanged; no new test files, since no new plan/layout was built).

# Round 3 - roll + getup_back_v1 = traj/getup_front_v1b.npz
All numbers with self-collision ON (GSIM_SELFCOL=1), calibrated model, strict hand rule, pool 4. Sets P0/P1/P2 as before (`night/front/eval_v1b.py`, same perturbations as `eval_sets.py`).

## R3.1 Merged Player (everything opt-in)
- `scripted/player_core.py`: origin/main + my fb_* roll feedback (round 1) + the back worktree's changes (hover, roll fade, ready flag, pace / stall retry; merged with `git merge-file`, one textual conflict
  in `__init__` resolved by keeping both blocks) + NEW opt-in key `retry_restart_row` (a plan retry restarts at that row instead of row 0; needed because a restart at row 0 of the combined plan would roll a
  supine robot again; `t_base` is added wherever the plan clock is used, default 0 = unchanged). `scripted/balance.py`: the back worktree's file (+3 lines: `roll_scale`).
  `runner/getup_scripted.py`: my `start_pose: prone` precheck + the back's opt-in `require_ready` (merged without conflict).
- Copied from the back worktree (read only, unchanged bytes): `scripted/traj/getup_back_v1.npz` (sha256 44667633...caf9), `runner/layout_scripted_g1_back_v1.yaml`, `runner/tests/test_back_features.py`.
- Bit-identical play (`night/front/bitcheck.py`: sha256 over every command q/kp/kd/row/phase/abort/done of closed-loop runs, merged player vs reference player; reference = origin/main player for v9, candA9, front_v1;
  the back worktree's player_core/balance for back_v1): v9 (3 conds) 9c404a6b.. = 9c404a6b..; candA9 (3 conds) 7ac2e1e0.. = 7ac2e1e0..; getup_front_v1 (4 prone conds) f42772b5.. = f42772b5..; getup_back_v1 (4 conds) 1a906fff.. = 1a906fff... All equal.
- Tests: `test_roll_term.py test_scripted.py test_front_prone.py test_front_fb.py test_front_plan.py test_front_v1b.py test_back_features.py` -> 72 passed, 1 skipped; whole `runner/tests` 323 passed, 10 skipped;
  the back worktree's modified `test_scripted.py` (43 tests) also passes against the merged tree (not copied over mine).

## R3.2 Plan
`python night/front/make_front_v1b.py` (roll_final.json keys; `hf_front_plan.plan_roll(keys, base="traj/getup_back_v1.npz", extras=True)`): 353 roll rows + 920 back rows = 1273 rows, 25.5 s,
sha256 a7541c52c20278bfb8a7a37bb7a0111882098f6663f771f0828388a053344dd7, `validate(need_envelope=True)` = []. The join row (roll end = back_v1 row 0) is identical. Row-valued keys shifted by N1 = 353:
retry_row 470->823, hover_row0/1 81/124->434/477, pace_row0/1 465/820->818/1173, pace_back_row 450->803; durations / gains / thresholds (pace_k, pace_dead, pace_stall_s, pace_hold_s, pace_tau_max, roll_fade_k0/k1,
k_roll, k_roll_d, hover_eps_land, ...) are copied unshifted; `retry_restart_row` = 353. Verified by `test_front_v1b.py` (shift, supine join, retry restarts at row 353 not 0, plans without the key restart at row 0 as before).
Layout copy: `runner/layout_scripted_g1_front_v1b.yaml` (back_v1 layout + sha pinned + `start_pose: prone` + `floor_tilt_max_deg` / `_retry_deg` 165; note: this relaxes the floor tilt check of the back part for this layout only).
`getup_front_v1.npz` (sha d2a5c4c3...) and its layout are untouched.

## R3.3 Result (closed loop through the Player, from the prone reset, plan end + 2 s hold)
| set (n) | stood | falls / aborts | roll part: hand-floor>0 / hand-self>0 (max s) | back part: hand-floor>0 / hand-self>0 (median s) |
|---|---|---|---|---|
| P0 (20, seed 101) | 20/20 | 0 | 2 / 0 (0.01 / 0) | 20 / 20 (2.25 / 2.07) |
| P1 (20) | 20/20 | 0 | 1 / 0 (0.01 / 0) | 20 / 20 (2.29 / 2.10) |
| P2 (20) | 20/20 | 0 | 0 / 0 | 20 / 20 (2.23 / 2.25) |
| P0 (60, seed 202) | 59/60 | 1 abort (pace_max_delay 8 s) | 3 / 0 (0.02) | 60 / 60 (2.21 / 1.82) |
| P1 (60) | 60/60 | 0 | 2 / 0 (0.02) | 60 / 60 (2.19 / 1.83) |
| P2 (60) | 57/60 | 3 aborts (pace_max_delay 8 s; one of them ended face-up on the floor, z 0.06) | 3 / 0 (0.01) | 60 / 60 (2.25 / 2.12) |
Total: 60/60 (seed 101 sets) + 176/180 (seed 202 sets) = 236/240 = 98.3 % stood.
- Roll part: hands clean (hand-floor 0.01-0.02 s in 0-3 conditions per set, hand-self 0), lift-off max 0.44 / 1.62 / 0.44 s on seed 101 (2.02 s in one seed-202 P1 condition, 1.76 s P0).
- Back part: hands NOT clean, as announced for getup_back_v1 (hand-floor and hand-self contact in every run, median 2.2 s / 2.0 s). So the strict hand-free pass count of the whole plan is 0/20 on every set;
  the roll half satisfies the strict rule, the back half does not.
- Failures (4 of 240): all are the back plan's own safety abort "plan delayed 8.0 s by the pitch feedback" (pace window never released); not roll failures (the aborts occur inside the back part's pace window, after the roll rows 0-352 had played; the roll part had no hand contact in those runs).
- tau_peak 1.00 (clipped at EFF, roll part), heat max 4.4-4.7 (P0/P1), 7.8 (one P2 condition).
- Plan retries (`retry_row`): 0 used in all runs; pace stall retries: 8 in total (all in the seed-202 P0/P2 sets).
Reproduce: `python night/front/eval_v1b.py traj/getup_front_v1b.npz P0,P1,P2 20 4 101` and `... 60 4 202`; data: `night/front/data/evalv1b_getup_front_v1b_s101.json`, `..._s202.json`.

## R3.4 Merged-file list (all in the front worktree, uncommitted)
- Modified (tracked): `standup/scripted/player_core.py`, `standup/scripted/balance.py`, `standup/scripted/gsim.py` (round 1), `standup/runner/getup_scripted.py`.
- New: `standup/scripted/traj/getup_front_v1b.npz`, `standup/runner/layout_scripted_g1_front_v1b.yaml`, `standup/runner/tests/test_front_v1b.py`; copies from the back worktree: `traj/getup_back_v1.npz`, `runner/layout_scripted_g1_back_v1.yaml`, `runner/tests/test_back_features.py`;
  `scripted/hf_front.py` (run_plan gets `split_tick`, returns retries), `scripted/hf_front_plan.py` (`plan_roll(..., extras=True)`), `night/front/make_front_v1b.py`, `eval_v1b.py`, `bitcheck.py`.
