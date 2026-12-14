# back get-up (hands-free, lying on the back -> stand): night report (agent "back")

Status: round 1 FINISHED (v1), round 2 FINISHED (v2, see the section "ROUND 2" at the end). Nothing committed. Worktree /home/satiadmin/isaacsim/wt_night_back.

## Summary (read this first)
- New plan `standup/scripted/traj/getup_back_v1.npz` (+ `standup/runner/layout_scripted_g1_back_v1.yaml`, sha256 44667633709a04ea72e310a910ab54b22ff74413ed1f7a30d5536a836399caf9).
  `player_core.validate(..., need_envelope=True)` returns [], runner `check` passes, tests pass (57 passed, 1 skipped), v9 and candA9 play bit-identically.
- ALL numbers below are with robot self-collision ON (`GSIM_SELFCOL=1`; bk.py forces it). My first runs were with it off and were discarded/redone.
  Note: with self-collision on, candA9 itself stands only 0-5/20 in this sim (S2 table), v1 stands 20/20 on five sets.
- Stood-up reliability (pelvis z>0.70, tilt<5 deg, no fall): E0 20/20, E1 20/20, E2 20/20, E3 20/20, F0 20/20; unseen seed sets U1 20/20, U2 20/20, U0 18/20,
  20 ms command delay (D4) 17/20. So "20/20 on every set" is NOT reached on U0 / D4 (heavy torso 4.1-4.4 kg with high friction 1.4-1.5: the COM runs ahead in the rise, rows 550-590).
- Hands (S6) NOT solved: t_floor mean 2.2 s and t_self mean 2.1 s per run, so "ok" (stood and no hand contact) is 0/20 everywhere. Every arm edit I tried that reduced the contacts
  (down to 0.1-0.5 s) made the sit-up or the lift fail in 1-8/20 runs (see S6). The shipped v1 therefore has NO arm edit.
- S3 done (pace + stall/retry, lift jackknife rescued), S5 done (roll fade, stance calm, ready flag), S4 partly (landing speed/force about halved, IMU tick-peak NOT halved).

## Reproduce
```
cd /home/satiadmin/isaacsim/wt_night_back/standup/scripted
export GR00T_WBC_DIR=/home/satiadmin/isaacsim/GR00T-WholeBodyControl GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # bk.py sets these too
PY=/home/satiadmin/isaacsim/venvs/standup/bin/python
$PY night/back/tools/build_back_v1.py night/back/tools/sit_final.json none traj/getup_back_v1.npz     # rebuilds the plan (identical arrays), validates, writes the layout copy
$PY night/back/tools/final_eval.py traj/getup_back_v1.npz 7 E0,E1,E2,E3,F0,D4,U0,U1,U2              # the result table (about 40 s per set on 7 processes)
$PY night/back/tools/fin_metrics.py     # stance roll amplitude / gyro rms (S5)
$PY night/back/tools/ev8.py             # landing metrics (S4)
cd .. && $PY -m pytest -q runner/tests/test_roll_term.py runner/tests/test_scripted.py runner/tests/test_back_features.py
cd runner && $PY getup_scripted.py --traj ../scripted/traj/getup_back_v1.npz check --layout layout_scripted_g1_back_v1.yaml
```
Plan construction (`night/back/tools/build_back_v1.py`, `night/back/planedit.py`): candA9 -> `build_sit` (sit-up/tuck re-parametrised by CMA, 11 parameters in `tools/sit_final.json`,
incl. the leg-hover window) -> `with_ankle_pre(+0.2 rad ankle pitch ramped in 6.5-8.5 s)` -> roll fade (knee 1.0-1.8) -> `with_pace(9.3-16.4 s, k 15, dead 0.06, stall 1 s, back 9.0 s,
hold 1 s, tau_max 75 Nm)` -> `with_retry(9.4 s)`.

## Tools
- `night/back/bk.py`: rollout harness (Player + calibrated MuJoCo sim + monitor), eval sets, IMU-acc estimate (per physics substep and per tick),
  real-log start state (`log="001958"|"002210"|"002637"`), asymmetries (`dy`, `dx` torso COM offset, `kpL`/`kpR` leg-1 kp scale, `friction`).
- Run (from standup/scripted): `GR00T_WBC_DIR` is set by bk.py (default /home/satiadmin/isaacsim/GR00T-WholeBodyControl);
  `/home/satiadmin/isaacsim/venvs/standup/bin/python <script>` with `sys.path.insert(0,'night/back')`.
- Speed: one 18 s rollout = 0.9 s of CPU, a 20-condition set = 3.6 s on 8 processes.

## S1 sim replay of candA9 vs the three real runs (calibrated M1: torso +3.5 kg, floor friction 1.0, start pose = real q at policy start)
Lift / rise / stand part (plan t 9.5 ... 18): matches the robot very closely in all 3 runs (success runs 001958, 002637):
pelvis z within 1 cm, torso tilt within 1-3 deg, both hip torques within 1-5 Nm, knee torque within ~5 Nm, final z 0.755 vs 0.755-0.76.
Sit-up (plan t 1.4 ... 2.5): sim torso rises more slowly than the robot (tilt at 2.0 s: sim 41 deg, robot 15 deg; reaches 16 deg at 2.5 s).
A grid over friction / torso mass / kp scale / delay shows a ridge: lighter torso (0-2 kg instead of 3.5) and kp x1.1-1.3 reproduce the sit-up
time series (tilt rms 4.5-5 deg instead of 13 deg), e.g. "R-variant" friction 0.7, dmass 2.0, kp x1.1 (used below to check the landing).
Stance: sim stands calmly (roll amplitude 0.01 deg, gyro 0.01 rad/s); the robot's +-4-5 deg "dancing" with the roll term is NOT reproduced in the
sim (the limit cycle needs something the sim lacks: backlash/latency of the real ankle and knee). See S5.
IMU acc: the real log peak (sampled at 50 Hz) 18.6 / 29.7 / 19.7 m/s^2 at t=1.96 / 1.94 / 1.44 (plan time).
The sim (M1) peak per physics substep is ~65-75 (contact chatter, not comparable), per 50 Hz tick sample 25-35 m/s^2 in the R-variant; the sim torso
does not hit the floor with the legs in the same way as the robot unless the R-variant is used.

002210 forward jackknife: with the real start state of 002210 and no asymmetry the sim stands. Torso COM offset dy=+0.015..0.02 m (left) combined with
left-leg kp x0.95, or COM dx=+0.01 with left kp x0.9, give a forward jackknife in sim (hips rise to 0.38 m, tilt 87-101 deg, one hip 40 Nm vs 23-28 Nm).
It does not reproduce the robot's slow trace (the robot's pitch drifts 35 -> 67 deg over 1.5 s while the sim jackknifes in 0.7 s) but it is the same
mechanism class. E1 uses dy=+0.02, kpL 0.95.

## S2 eval sets (all: conditions = H.conditions(seed, 20, cal=True), `bk.SETS`)
- E0: seed 101, no asymmetry. E1: seed 101 + torso COM dy +0.02 m, left-leg kp x0.95 (jackknife-prone).
- E2: seed 101 + dy -0.015 m, right-leg kp x0.9. E3: seed 101 + dy +0.015 m, left-leg kp x0.88, floor friction 0.6.
- F0: seed 202 (fresh, unseen), no asymmetry.
Pass per rollout (`ok`): stood (pelvis z > 0.70 and tilt < 5 deg at the end, 3 s after the plan ends) AND t_floor == 0 AND t_self == 0 AND no fall
(abort, or tilt > 60 deg at t > 6 s).

Baseline candA9 (plan unchanged, Player unchanged):
| set | ok | stood | falls | rollouts with hand-floor contact | rollouts with hand-self contact |
|---|---|---|---|---|---|
| E0 | 0/20 | 17 | 3 | 18 (max 2.9 s) | 17 (max 0.30 s) |
| E1 | 0/20 | 16 | 4 | 18 (max 3.1 s) | 19 (max 0.59 s) |
| E2 | 0/20 | 16 | 4 | 17 (max 3.3 s) | 18 (max 0.61 s) |
| E3 | 0/20 | 16 | 4 | 16 (max 3.3 s) | 20 (max 0.40 s) |
| F0 | 0/20 | 11 | 9 | 13 (max 4.6 s) | 18 (max 0.17 s) |

Failure anatomy of candA9 in the calibrated sim (E0 / F0):
- Sit-up fails (never sits up or falls back onto the back; pelvis z_end 0.07): 3/20 (E0), 7/20 (F0). Always the heavy-torso conditions
  (calibrated extra torso mass >= ~4.0 kg of the 2.5..4.5 kg range). The robot's own sit-up is faster than the sim's M1 (see S1), so the sim is
  pessimistic here, but the eval sets require these to pass too.
- Lift jackknife (stood False, z_end 0.33, torso pitch 75 deg): 0/20 (E0), 2/20 (F0 cond 16, 17). e_x (balancer's COM-ahead-of-feet error, m) grows
  0.09 -> 0.12 -> 0.3 during the lift in the failing runs (normal 0.02-0.07); hip torque goes to ~0 while the knee carries the load (feet pivot over the toes).
- Hands: floor contact in nearly every run (2.4-4.6 s), self contact (thumb against knee/thigh) 0.1-0.6 s.

## New code (all opt-in; v9 and candA9 stay bit-identical, tests below)
- `player_core.py` Player (plan keys, all optional; files without them play exactly as before):
  - `hover_row0/hover_row1/hover_eps_land/hover_blend` (S4): between the rows the hip pitch is set from the IMU so that the legs' world elevation
    is held at its value at row0 and lowered (smoothstep) to eps_land by row1, then blended back to the plan over `hover_blend` rows.
    Helpers `leg_elevation`, `hip_for_elevation`.
  - `pace_row0/pace_row1/pace_k/pace_dead/pace_rho_min/pace_max_delay` and `pace_stall_s/pace_back_row/pace_hold_s/pace_retry_max/pace_tau_max` (S3):
    in a row window the plan clock runs at rho = clip(1 - k (e_x - dead), rho_min, 1) with e_x the balancer's forward COM error; rho < 0 plays the plan
    backwards. If the clock stalls (rho < 0.15) for pace_stall_s, or a hip pitch carries more than pace_tau_max Nm (estimated by PD:
    kp (cmd - q) - kd dq, no tau sensor needed), the clock jumps back to pace_back_row (seated pose before the lift), holds pace_hold_s and retries
    (max pace_retry_max). Aborts with "plan delayed" after pace_max_delay s total delay.
  - `roll_fade_k0/roll_fade_k1` (S5): roll term scaled by clip((knee_mean - k0)/(k1 - k0), 0, 1).
  - step() result has new fields `ready` (S5 stillness flag: plan done and, for ready_s=1 s, gyro rms < ready_gyro_rms=0.1 rad/s and tilt < ready_tilt_deg=2),
    `rho`, `t_off`, `pace_retries`.
- `balance.py`: `Balancer.roll_scale` (default 1.0).
- `runner/getup_scripted.py`: opt-in layout keys `scripted.require_ready` (DONE only when the plan's `ready` flag is up) and `scripted.ready_timeout_s`
  (default 8 s; after it DONE as before). Safety checks untouched.
- Tests: `runner/tests/test_back_features.py` (8 tests: bit-identical to git HEAD for v9 and candA9, hover/roll fade/ready/pace), and one test in test_scripted.py.


## Results of the final plan (self-collision ON, `tools/final_eval.py`, hold 3 s after the plan ends)
| set | stood | falls | t_floor mean / max (s) | t_self mean / max (s) | hip tau max (Nm) |
|---|---|---|---|---|---|
| E0 (seed 101) | 20/20 | 0 | 2.25 / 2.98 | 2.08 / 3.42 | 81 |
| E1 (jackknife-prone asym) | 20/20 | 0 | 2.32 / 2.97 | 2.30 / 3.29 | 78 |
| E2 | 20/20 | 0 | 2.30 / 3.13 | 2.23 / 3.56 | 83 |
| E3 | 20/20 | 0 | 2.15 / 2.27 | 2.19 / 3.08 | 79 |
| F0 (seed 202) | 20/20 | 0 | 2.28 / 2.84 | 2.15 / 3.14 | 83 |
| U0 (seed 303, unseen) | 18/20 | 2 | 2.56 / 8.51 | 2.03 / 3.33 | 76 |
| U1 (seed 303 + E1 asym) | 20/20 | 0 | 2.33 / 2.93 | 2.44 / 3.64 | 76 |
| U2 (seed 404 + dy -0.015, kpR 0.9, friction 0.6) | 20/20 | 0 | 2.10 / 2.28 | 2.09 / 3.22 | 79 |
| D4 (E0 conditions + 20 ms delay) | 17/20 | 3 | 2.52 / 8.19 | 2.02 / 3.48 | 61 |
(E0..E3 and F0 were used while tuning, so they are not unseen; U0/U1/U2 were evaluated once after the plan was frozen. Final tilt of all stood runs <= 4.2 deg.)

Baseline candA9, same sim with self-collision ON (`night/back/base_sc.py`): stood E0 4/20, E1 5, E2 5, E3 0, F0 3; hand-self 20/20 runs in every set (mean 1.7-2.2 s),
hand-floor mean 0.2-0.5 s. (The self-collision-OFF numbers in the S2 table above are kept for the record only; they were measured without the thumb/knee contacts.)
Why candA9 fails so often with self-collision on was not analysed; the real robot stood with it in 2 of 3 runs, so the sim with self-collision is pessimistic for candA9.

## S3 lift-off feedback
- Cause of the 002210-like failure class in the sim: the COM runs ahead of the feet in the lift (e_x 0.09 -> 0.3 m) and the torso falls onto the hands.
- Implemented (opt-in plan keys, Player): pace (plan clock slowed/reversed by e_x), stall detection (clock stopped for pace_stall_s or hip pitch torque estimate
  `kp (cmd - q) - kd dq` above pace_tau_max for 3 ticks) -> clock back to the squat (row of 9.0 s), hold 1 s, retry (max 2); whole-plan retry (`retry_row` 9.4 s, existing mechanism)
  if the pelvis x axis points up after the lift.
- Finding: pace_tau_max = 60 Nm fires on NORMAL lifts (the hip carries 60-85 Nm with a heavy torso) and itself causes jackknifes; 75 Nm gives 20/20 on E0-E2 (tested 75 / 90 / off: same). Use 75.
- Pace alone holds the robot at z 0.25 (no fall, but stuck); the stall/regress retry is what rescued both F0 jackknife conditions of the earlier baseline.
- NOT done: lateral hip-roll shift toward the less-loaded leg, and a pre-lift wait for balanced hip loads (ankle kp x1.5-2, hip_k, kx changes did not help, not kept).
  Remaining failures (U0 cond 8, 9; D4): COM runs ahead in the rise (rows 550-590, hip torque falls to ~0 while the plan is played backwards); the pace controller reacts too late
  (e_x 0.06 -> 0.3 m in 0.5 s). A faster reaction (k 30-50, dead 0.015-0.03) did not change the outcome.
- Pre-lift pelvis pitch was the other root cause of baseline lift failures: seated pelvis pitch after the tuck was -15..-20 deg for some conditions (COM behind the feet), then the lift overshoots.
  `with_ankle_pre(+0.2)` (more ankle dorsiflexion command during the tuck, 6.5-8.5 s) brings pitch to about -3 deg for all conditions; 0.15-0.25 work, 0.35 does not.

## S4 soft sit-up landing (partly)
Measured in the same sim, 20 E0 conditions (M1) and 6 "R-variant" conditions that reproduce the real sit-up speed (friction 0.7, torso +2 kg, kp x1.1) (`tools/ev8.py`):
| metric | candA9 | back_v1 |
|---|---|---|
| R-variant: downward speed of the feet at landing, median / max (m/s) | 1.61 / 2.47 | 0.88 / 1.52 |
| R-variant: leg-floor force, median (N) | 425 | 265 |
| R-variant: IMU acc tick-sampled max (m/s^2) | 19.7 | 26.2 (worse) |
| M1 sit-up success | 18/20 | 20/20 |
So landing speed and force are about 0.55-0.6 x of candA9 (not 0.5 x), the IMU peak I can measure in the sim (tick-sampled, 50 Hz) is NOT halved: target missed.
The sim IMU at landing is dominated by contact chatter and is not a reliable metric (sub-step peak 65-75 m/s^2). Principle kept: arms swing + hip kick create the momentum;
the new part is the "hover" window (the legs' world elevation is held from the IMU while the torso rises, then lowered to eps_land and blended back), CMA-tuned hip kick timing.
Sit-up success went up (heavy torso 4.0-4.6 kg now sits up), which was the larger problem in the sim.

## S5 calm stance (done)
- Roll fade: the leg-length roll term is scaled by clip((knee - 1.0)/(1.8 - 1.0), 0, 1) while the knees straighten (plan keys roll_fade_k0/k1, `Balancer.roll_scale`).
- Measured after reaching stand (`tools/fin_metrics.py`, stood runs): back_v1 E0 roll amplitude median 0.02 / max 0.15 deg, gyro rms median 0.006 / max 0.036 rad/s;
  D4 (20 ms delay, reproduces the robot's limit cycle with candA9): roll amp median 0.02 / max 0.16 deg, gyro rms max 0.031 (candA9 D4: roll amp max 1.43 deg, gyro rms max 1.12 rad/s).
  Targets (<1 deg, <0.2 rad/s) met.
- Stillness flag: Player step() returns `ready` (plan done and gyro rms < 0.1 rad/s, tilt < 2 deg for 1 s). Runner use is opt-in: layout `scripted.require_ready: true` and
  `scripted.ready_timeout_s` (default 8 s; after the timeout DONE as before); safety checks untouched; test in test_scripted.py. Not enabled in the v1 layout.

## S6 hands (NOT solved)
- Contact anatomy (self-collision on, candA9-like arm motion): hand-floor at 1.0-1.15 s (arms rise), 1.6 s (arm slam), 2.0-2.9 s (sit-up), 3.5-5.6 s (seated, hands on the floor beside the hips);
  hand-self: thumb_2 against knee/hip links 3.0-5.3 s, hand against the ankle/foot during the sit-up (2.2-2.8 s), wrist pitch against hip yaw link in the rise (12.3-13.7 s).
- Arm offsets (shoulder pitch, shoulder roll outward, elbow; `planedit.arm_edit/arm_edit2`) found by grid and CMA (self-collision on): seated-phase contacts can be removed
  (shoulder roll +0.6 rad over 2.8-5.8 s gives t_floor 1.0, t_self 0.45 s per run on 12 conditions with all 12 standing), and CMA solutions reach floor 0.0-0.2 s / self 0.0-0.3 s in the first 12.5 s,
  but every one of them loses 1-8 of 20 runs on E0-E3/F0 (sit-up fails, or the lift jackknifes: with the arms moved the seated pelvis/torso balance before the lift changes by a few degrees
  and the lift margin is thin; measured waist pitch sag 0.3-0.4 rad against 0.0-0.2 planned). Overfitted to the CMA conditions (13-19/20 on the eval sets).
  The unmodified arms stand 20/20, so v1 ships without an arm edit. Rise-phase contacts (12.3-13.7 s, wrist against hip yaw link) were not worked on.
- What I would do next: make the lift itself robust first (waist pitch holds / faster COM feedback, see S3), then re-run the arm CMA with the E-set asymmetries in the objective
  (`tools/cma_arm7.py` is the version with asymmetric and heavy-torso training conditions, `tools/grid_arm.py` the shoulder-roll grid).

## S7 final
- Plan `traj/getup_back_v1.npz`, layout `runner/layout_scripted_g1_back_v1.yaml` (own sha), validate() [], runner check ok, tests 57 passed 1 skipped (two new tests in test_back_features.py
  cover the plan validate, layout sha and a Player smoke run), v9 / candA9 bit-identical (test_back_features.py compares against git HEAD player_core/balance).
- 20/20 on every eval set: NOT reached (E0-E3, F0, U1, U2 yes; U0 18/20, D4 17/20) and no "ok" (hand contact) anywhere. Not tested on the robot or in Isaac, only in this MuJoCo sim.

## Other notes / unverified
- Everything is MuJoCo (gsim) with randomisation H.conditions(cal=True); the real-robot sit-up is faster than the sim's, the real lift/rise matches the sim well (S1). Not verified on hardware.
- The hover window and the CMA sit-up parameters were tuned with self-collision OFF (first half of the night) and then re-checked with it ON (numbers above are the ON numbers); a re-tune with it ON was not done.
- The CMA scripts are in `night/back/tools/` (paths inside refer to my scratch dir; they are kept for reference, `build_back_v1.py` and `final_eval.py` are self-contained).
- No process of mine is left running.


# ROUND 2: hands (getup_back_v2.npz) - written 2026-12-13 about 12:00. v1 is untouched (sha 44667633..., a test pins it).
All numbers: MuJoCo, self-collision ON, hold 3 s, `night/back/tools/final_eval.py` (U0-U2, D4 once after freezing; E0-E3/F0 were used for tuning).

## Result in one table (stood = z>0.70, tilt<5 deg, no abort; ok = stood and t_floor == 0 and t_self == 0)
| set | v1 stood | v1 t_floor / t_self mean (s) | v2w stood (waist fix only) | v2 stood | v2 ok | v2 t_floor mean / max | v2 t_self mean / max |
|---|---|---|---|---|---|---|---|
| E0 | 20 | 2.25 / 2.08 | 20 | 20 | 0 | 0.25 / 0.40 | 0.03 / 0.14 |
| E1 | 20 | 2.32 / 2.30 | 20 | 20 | 0 | 0.32 / 1.15 | 0.04 / 0.17 |
| E2 | 20 | 2.30 / 2.23 | 20 | 20 | 0 | 0.27 / 0.48 | 0.04 / 0.12 |
| E3 | 20 | 2.15 / 2.19 | 20 | 20 | 0 | 0.31 / 1.39 | 0.02 / 0.18 |
| F0 | 20 | 2.28 / 2.15 | 20 | 20 | 0 | 0.23 / 0.34 | 0.05 / 0.16 |
| U0 (seed 303) | 18 | - | 20 | 19 | 0 | 0.23 / 0.32 | 0.04 / 0.13 |
| U1 (303 + E1 asym) | 20 | - | 20 | 19 | 0 | 0.23 / 0.34 | 0.03 / 0.10 |
| U2 | 20 | - | 20 | 20 | 0 | 0.35 / 1.42 | 0.02 / 0.22 |
| D4 (20 ms delay) | 17 | - | 20 | 18 | 0 | 0.26 / 0.75 | 0.03 / 0.16 |
(v2 = the final file; some "stood" runs needed the whole-plan retry after a failed sit-up, falls counted by final_eval: E1 2, E3 1, U2 3.) E0-E3 and F0 were used for tuning; U0-U2 and D4 were each evaluated for two successive v2 candidates (the first candidate, without the second landing bump, had U0 19, U1 19, U2 20, D4 17).
So: the hand rule is NOT met ("ok" 0/20 everywhere), but hand-floor time fell from about 2.2 s to 0.25 s per run and hand-self time from about 2.1 s to 0.03 s; v2 stands 20/20 on E0-E3, F0, U2 and loses one run on U0, U1 and two on D4 (sit-up failures, z_end 0.07-0.27).
`getup_back_v2w.npz` (v1 + waist fix only, hands as v1) stands 20/20 on ALL nine sets (E0-E3, F0, U0, U1, U2, D4): the U0 / D4 problem of round 1 is solved by it.

## 1. Diagnosis (E0, v1, per body pair, `night/back/r2/diag.py`; times are plan time, the sim clock runs 0.32 s ahead)
| phase / time | contact | body pair (Monitor.self_pairs) |
|---|---|---|
| situp 1.0-1.15 s | hand-floor, 20/20 runs | finger links (index_1/0) on the floor BEHIND THE HEAD: back-swing to shoulder pitch -2.4 puts the hand 2 cm above/at the floor (shoulder is 7 cm high when lying) |
| tuck 1.5-1.9 s | hand-self | thumb_2 vs hip_yaw / hip_roll links (arms hanging beside the hips) |
| tuck 2.0-2.6 s (landing) | hand-floor, 19-20/20 | thumb_2, middle_0/1, wrist_yaw on the floor, torso leans 25-28 deg forward so the hanging forearm/fingers reach the floor |
| tuck 1.6-5.4 s (seated) | hand-floor + hand-self | middle_1 fingers on the floor (0.7 s per run); thumb_2 vs knee links (0.5 s per run) |
| squat 10.2-10.9 s | hand-self | left thumb_2 vs right thumb_2 (hands meet in front) |
| rise 11.1-15.3 s | hand-self | wrist_pitch / wrist_yaw vs hip_yaw (0.6-0.9 s), wrist_yaw vs knee 13.9-15 s, thumb_1/2 vs hip_yaw 14-15 s |
Earlier arm edits only moved the elbow/roll a little (my round-1 grids); the diagnosis shows three different geometric causes (back-swing into the floor, hanging fingers when the torso leans, hands crossing hip/knee links in the rise).

## 2/3. Design and COM preservation
- Finding that made the arm edits possible: the heavy-torso failure of v1 (U0 conds, D4) is not an arm problem, it is the WAIST: the plan straightens the waist pitch 0.24 -> -0.24 rad in 9.5-10.5 s but a torso
  of 4+ kg lags (measured waist 0.33-0.36 at 10.4 s vs plan about -0.2), the COM runs ahead at row 540-560 (e_x 0.04 -> 0.1) and the lift jackknifes. `planedit.waist_early(tr, 0.6)` plays the waist pitch 0.6 s earlier from 8.5 s on.
  This alone (v2w) fixes U0 (18 -> 20/20) and D4 (17 -> 20/20) and keeps every other set at 20/20; it also made the lift tolerate arm edits that destroyed it in round 1.
- COM preservation: `planedit.com_shift` computes the planned COM relative to the feet (MuJoCo kinematics on every q_ref row, flat feet, same function as the balancer calibration `gsim.stance_calib`);
  `planedit.com_compensate` corrects ankle pitch (both legs, 1-D Newton per row every 6th row, smoothed) so e_x of the edited pose equals e_x of the unedited pose, and `planedit.recalib_delta` adds the calibration change to com_b / e_ref
  of the balancer rows (a full re-calibration changed e_ref by 0.11 m because the plan's own calibration differs from stance_calib: I use deltas only).
  Result on the final plan (rows 462-920, v2 vs v2w): max |dx| 1.4 mm, max |dy| 1.0 mm, ankle correction <= 0.015 rad. Raw arm edits move e_x by 0.7-1.5 cm for 0.4 rad of shoulder pitch / 0.8 cm for 0.6-0.7 rad abduction.
- Arm trajectory (all offsets on top of v1's arms, both arms symmetric; knots in `r2/cma_s.py`, `cma_r.py`, `cma_l.py`, values in `r2/data/arm_s.json`, `arm_r.json`, `arm_l.json`, `arm_l2.json`):
  stage S (0.5-8.5 s): shoulder pitch / abduction / elbow / wrist pitch offsets, the back-swing limited so the hands stay off the floor behind the head (knots 0.5-1.2 s may only reduce the swing),
  stage R (10.4-17.8 s): abduction + pitch/elbow in the squat and rise so wrist and thumbs pass outside hip/knee links, stage L (1.0-3.8 s): bump for the landing, then a second landing bump `arm_l2.json` trained on top (36 conditions incl. the fragile E0 conditions with all four asymmetries, sit-up success 36/36 in training).
  Obtained with CMA (not by hand), objective = stood / sit-up success + hand contact time (floor and self) + pre-lift pelvis pitch kept equal to the unedited plan (COM proxy) + small L1 regulariser.
  "Arms forward with elbows bent" (the human counterweight) was tried by hand (`planedit.arm_lift`): arms held >= 1.3-1.5 rad forward from 1.5 s gave 12/12 sit-ups but still 0.6-1.0 s of floor contact because the forward-leaning torso
  (25-28 deg at the landing) points the arm downward in the world frame (-1.5 rad relative to the torso is only 32 deg below horizontal in the world); >= 1.7 rad broke the sit-up (5-11 of 12). Arms held forward through the lift and rise destroy the lift (COM forward): the held-forward bug in my first version failed 20/20, the faded version stands.
- Where it stands (E0, final plan, `r2/diag.py` output kept in the scratch dir): remaining windows
  | window | contact | size |
  |---|---|---|
  | 2.15-2.68 s (landing) | thumb_2 and middle_0/1 on the floor | 19 of 20 runs, 0.25-0.29 s |
  | 2.2-3.9 s | middle_1 fingers on the floor | 23-25 hits, 0.1-0.13 s |
  | 1.5 s and about 0-0.4 s | thumb_2 / wrist_yaw vs hip_roll / hip_yaw link (arms leaving the hips, start pose) | 0.01-0.12 s, 1-4 runs |
  | 2.75-2.8 s | thumb_2 vs knee links | 0.01-0.03 s, 9 hits |
  | 9.1 s | thumb vs thumb | 0.02 s, 6 hits |
  | 15.4 s | wrist_yaw vs hip_yaw | 0.01 s, 2 hits |
  The landing window is the one that matters: the CMA with sit-up success in the objective could not lift the hands out of it without losing sit-ups on the heavy-torso conditions (an attempt to remove the first arm knots (V2B/V2C in my scratch) cleared E2/E3 sit-ups but raised hand-floor to 0.5 s).

## 4. Clearance margin: NOT achieved
I added `bk.rollout(margin=0.03)` (MuJoCo geom_margin / geom_gap on the hand geoms so that contacts are detected 3 cm early without force). With it the Monitor counted standing time as a hand-to-hip "contact" (the thumbs hang within 3 cm of the hip yaw link in the final stance) and the floor counts were not comparable,
so I did not use it for the design. The plans have contact windows left, so there is no margin anywhere in those windows; elsewhere the clearance is unmeasured.

## 5. Re-tune, U0, D4
- U0 and D4: solved by the waist change (v2w 20/20 on both). With the arm edits (v2) U0 19/20, D4 18/20: the losses are sit-up failures (pelvis never rises, z_end 0.07) in heavy-torso conditions, not lift failures.
- The sit-up (first 2.5 s) is the remaining weak point of v2: any arm change during the swing and landing moves the heavy-torso conditions (>= 4.0 kg) across the success threshold.

## What is left / honest summary
- "ok" (hands never touch) is not reached: 0/20 on E0-E3, F0 and the unseen sets (earlier candidates reached 1-2 of 20 on E0 / F0).
- Best next step: make the sit-up robust for the heavy torso independent of the arms (e.g. a feedback on the torso rise like the lift's pace controller, or a sit-up retry), then lift the hands out of the 2.2-2.7 s landing window with higher shoulder pitch (about -2.0) and bent wrists,
  and repeat the same CMA with the E-set asymmetries and heavy-torso conditions in the objective.
- Files: `traj/getup_back_v2.npz` + `runner/layout_scripted_g1_back_v2.yaml`; `traj/getup_back_v2w.npz` + `runner/layout_scripted_g1_back_v2w.yaml` (waist fix only: the reliable one);
  tools in `night/back/r2/` (`diag.py` contact windows, `cma_s.py`, `cma_r.py`, `cma_l.py`, `build_v2.py` rebuilds v2 bit-identically from `r2/data/*.json`: `python night/back/r2/build_v2.py r2/data/arm_s.json r2/data/arm_r.json OUT.npz r2/data/arm_l.json r2/data/arm_l2.json`, `grid_*.py`, `evq.py` quick set evaluation), new functions in `night/back/planedit.py`
  (`waist_early`, `arm_edit4`, `arm_lift`, `arm_abduct_rise`, `com_err`, `com_shift`, `com_compensate`, `recalib`, `recalib_delta`), `bk.rollout(margin=, probe=)`.
- Tests: 59 passed, 1 skipped (`runner/tests/test_back_features.py` now also pins the v1 file sha, validates v2 and its layout sha); runner `check` passes for v2 and v2w; v9 / candA9 bit-identical (unchanged player/balance code in round 2).
- Not verified: anything on the robot / Isaac; the 3 cm clearance; the stood result of v2 on conditions outside these sets.
- No process of mine is left running.
