# hands-getup night report (agent "hands-getup"), worktree wt_night_front, started 2026-12-13 ~19:05
Env for every command: `source night/hands/env.sh` (sets GR00T_WBC_DIR, GSIM_SELFCOL=1, OMP/OPENBLAS/MKL threads 1; cd to standup/scripted).


## SUMMARY (final, 2026-12-13 22:05; everything is MuJoCo gsim with self-collision ON, calibrated M1 model, hold 3 s; nothing was run on the robot or in Isaac; nothing committed)
New plan `traj/getup_back_v3.npz` (+ layout `runner/layout_scripted_g1_back_v3.yaml`, sha256 1dacbf0f47ed5e45a101f2e52e7d77612e0e41407ae4ae96f08b48a4fd5c2e85) = getup_back_v2 + three arm/waist edits found by CMA with a clearance objective.
Hand-floor contact is gone (0 runs on E0-E3, F0, U0; 1-2 grazes of 0.01-0.08 s on the hard sets), stood 20/20 on every E set and U0-U2, no retries on E0-F0, U0.
"ok" = stood AND no fall AND t_floor == 0 AND t_self == 0 over the whole run, from the plain Monitor (any contact in any 5 ms substep counts):
| set | stood | ok | ok if the first 0.2 s are ignored | hand-floor runs | hand-self runs | min floor clearance | what is left |
|---|---|---|---|---|---|---|---|
| E0 | 20/20 | 19/20 | 20/20 | 0 | 1 (0.10 s) | +0.031 m | start-pose contact of cond 3 |
| E1 | 20/20 | 19/20 | 20/20 | 0 | 1 (0.12 s) | +0.029 | same cond 3 |
| E2 | 20/20 | 19/20 | 20/20 | 0 | 1 (0.03 s) | +0.014 | same |
| E3 | 20/20 | 19/20 | 20/20 | 0 | 1 (0.12 s) | +0.043 | same |
| F0 | 20/20 | 18/20 | 20/20 | 0 | 2 (0.05 s) | +0.024 | conds 10, 15: thumb / wrist sliding along the hip link at 0.05-0.1 s |
| U0 (unseen, once) | 20/20 | 20/20 | 20/20 | 0 | 0 | +0.002 | nothing |
| U1 (unseen, once) | 20/20 | 17/20 | 18/20 | 2 (0.08 s) | 1 | -0.002 | 2 sit-up failures with retry (falls 2), finger tip on the floor at 3.8-4.4 s |
| U2 (unseen, once) | 20/20 | 15/20 | 16/20 | 2 (0.06 s) | 2 (0.17 s) | -0.002 | 4 sit-up failures with retry (5 retries), finger tip 3.8-4.4 s, start pose |
| D4 (20 ms delay, once) | 17/20 | 16/20 | 17/20 | 2 (0.53 s) | 1 | -0.004 | 3 runs fall in the squat/rise (11.6-12.2 s) as v2 (17-18/20); the floor time 0.5 s belongs to that fall |
| N0 (fresh, seed 606, after the freeze) | 20/20 | 18/20 | 19/20 | 1 (0.01 s) | 1 | -0.001 | 1 finger graze, 1 short thumb graze |
| N1 (fresh, E3-type asymmetry) | 20/20 | 18/20 | 19/20 | 1 (0.04 s) | 1 | -0.003 | 1 sit-up retry |
v2 on the same sets: ok 0/20 everywhere (hand-floor 0.23 s per run in 20/20 runs, 0.41 s on N1); v2 on U0-U2 / D4: stood 19 / 19 / 20 / 18.
E0-E3 and F0 were used as (part of) the CMA training conditions (stage L: conds 0-10, stage E: 0-6, stage Z: 0-4 of each set), so they are NOT held out. U0-U2 and D4 were evaluated once after the freeze (nothing was tuned on them); N0/N1 are fresh.
Target "ok 20/20 on E0-E3 and F0": NOT reached (19/19/19/19/18). The only remaining contacts on the E sets are in the first 0.2 s (the start pose: the sim's random joint noise places a wrist/thumb on the hip link at t = 0, the plan cannot undo
that; the same run is ok after 0.2 s): ok-after-0.2-s is 20/20 on E0-E3 and F0. On the unseen sets the sit-up robustness (U1, U2: 2 and 4 retried sit-ups) and the squat fall of D4 are the open problems; U0 is 20/20 ok.
Prone chain (roll + back_v3 = `traj/getup_front_v3b.npz`, layout `runner/layout_scripted_g1_front_v3b.yaml`, sha256 fbc8a54ad84010f982e06dc4003f3de4c1cbbdd270ce8ad0d446f7b2f27b5620):
  P0/P1/P2 (20 each, seed 101): stood 20/20 each; strict hand-free (stood, lift-off <= 2 s, no hand contact in roll or back part) 18 / 19 / 18 of 20; seed 202 (60 each): stood 60/60 each, strict 54 / 55 / 53.
  (v2b: 59/60 and 57/60 stood on the seed-202 P0, P2 sets, strict 0 everywhere because of the back part.)  With the opt-in finger curl during the roll only (`traj/getup_front_v3r.npz`, hand_q): seed 101 strict 20 / 20 / 18, seed 202 52 / 58 / 52 (mixed; not clearly better).
  Remaining contacts of the chain: roll part grazes of 0.01-0.02 s (hand-floor, 1-4 of 60), back part floor grazes 0.02-0.10 s in 2-6 of 60 (the chain's back part starts from the post-roll lying pose, which the stage CMAs never saw).
Levers: A (clearance objective) = the working tool; C (CMA of sit-up arm swing with waist) = the working design; D (elbow/abduction in the squat/rise) = stage Z; B (fingers) = implemented as opt-in plan key hand_q, measured as neutral-to-mixed (see below), not in the main plans.

## Step log
- Step 0 (setup): copied the back agent's harness (bk.py, planedit.py, r2/, tools/) into night/hands/ (paths rewritten to this worktree).
  New: `clr.py` (clearance monitor: per tick min signed distance of every hand geom to the floor [hull vertices] and to every collidable robot geom
  [mj_geomDistance + penetration depth from active contacts]; hinge cost sum(max(0, margin - d)) dt, per-pair margin capped by the stance distance),
  `diagc.py` (per-pair windows below a margin), `ev.py` (parallel evaluation), `arm.py` (absolute / offset arm overrides), `render.py` (PNG frames).
  gsim.py: opt-in `Sim.hand_tgt` (finger target, default zeros = old behaviour; same arithmetic).
- Baseline v2 numbers reproduced (E0: stood 20/20, t_floor mean 0.25, t_self 0.03). One 20-condition set takes ~4 s on 10 procs, so CMA is cheap.
- Early findings:
  * Within 3 cm the hands are close to the hip/knee links almost all the time in the rise (12-15.7 s) and to the hip_roll link in the stance (thumbs 1.4-2.3 cm from hip_roll at the end),
    so a uniform 3 cm self-margin is impossible by design; floor margin 3 cm, self margin 1 cm with a per-pair cap = stance distance.
  * Landing picture (render): at 2.2-2.6 s the torso folds onto the thighs and the arms point to the feet with fingers on the floor beyond the knees.
  * Hand-by-hand edits (elbow 1.2-2.0 at 1.9-3.8 s; shoulder roll 1.4-1.9 at 2.0-3.5 s) either raise the floor contact (elbow) or break the sit-up (roll); fingers curled
    (fist) lower t_floor only 0.25 -> 0.20 and t_self 0.03 -> 0.004 (so fingers are not the main lever).
- Step 1 (diagnosis of the landing, ~19:40): the landing contact is NOT a graze that a small arm shift removes.
  * Dynamic trace (E0 cond 0): the thumbs rest at distance 0.000 from the floor from 2.28 to 2.7 s (first impact 2.22 s, penetration up to 3 cm); the arms hang outward/down at
    about 63 deg abduction (shoulder roll 1.1) while the torso lies folded on the thighs (shoulder z only 0.27-0.29 m), so the hands (arm length 0.6 m) end on the floor.
    Render: night frames hands_base_side.png (scratch). Static kinematic search at the recorded state says -0.1 rad shoulder pitch would clear by 3 cm,
    but in the closed loop an offset of -0.15 / -0.3 rad changes tf by 0.02 s only (the contact moves with the torso: the shoulder gets lower when the arm is lifted).
  * "Ghost" hands (hand geoms do not collide with the floor): sit-up 20/20 E0, 16/20 E3 (v2 19/20) -> the hands are not load bearing; they only get in the way.
  * Lateral raise (shoulder roll 1.3-1.6 rad at the landing) cuts t_floor to 0.10 s but the seated robot then falls BACKWARD at 3.2-3.6 s (whole-plan retry, 0/20 sit-ups): arm COM moves
    1.8 cm backward and 1.8 cm up (pelvis frame). With the arm COM compensated by waist pitch (comp.py waist_compensate, +0.07 rad) roll 1.3 over 2.0-3.6 s keeps sit-up 20/20 (E0, E3) (without: 9/20),
    roll 1.6 + compensation only 4/20. A pelvis-pitch feedback on the waist (seatfb.py, k 0.01-0.04 rad/deg) does NOT help (10/20 -> 4-8/20).
  * Arm masses: each arm 4.05 kg of 39.4 kg total, so arm placement moves the COM by 2-7 cm: this is why every arm edit risks the seated balance.
- Finger test (lever B, constant pose for the whole run, 20 conditions, sit-up phase to 9.3 s): open: tf 0.25 s, ts 0.03 s; half curl: 0.28 / 0.023; fist: 0.20 / 0.004 (E0).
  Fingers change t_self a lot (thumb vs knee) but the landing floor contact is carried by wrist/forearm/thumb root as well. Plan key `hand_q` (T,14) added to Player (pass-through, validated), see below.
- Step 2 (the structure that works, ~19:55): arm edits at the landing only fail through the seated balance; a FORWARD waist lean fixes that.
  * Base plan + waist pitch -0.2 rad at 2.4-6 s: sit-up 0/20 (E0, E3); +0.15: 20/20, 19/20; +0.30: 20/20, 18/20. So the seated robot is marginal on the backward side and waist forward is the safe direction.
  * With waist +0.3 (2.4-3.6 s, ramps) arms raised forward-up (shoulder pitch -1.6 ... -2.0, roll 0.6-0.9, elbow 1.2) cut t_floor from 0.25 to 0.01-0.15 s per run while sit-up stays 19-20/20 (E0);
    pitch below -2.4 breaks the sit-up (falls backward at 3.0-3.6 s) even with waist lean. Remaining contacts of those designs: thumbs against the ankles (2.2-2.5 s) and thumb against thumb (2.6-3.2 s),
    which depend on roll/elbow -> handled by the CMA below.
  * CMA `cma_h.py`: arm knots (shoulder pitch, roll, elbow, wrist pitch) + waist pitch knots at 1.9...5.0 s on top of v2 (zero outside 1.7-6.2 s), 36 conditions (12 random + heavy-torso + E0 conditions with all four asymmetries),
    objective = sit-up failure 10 + contact time + 80 x clearance hinge (floor margin 3 cm, robot margin 1 cm) + pitch proxy. Warm start from the hand design (`mkx0.py`). After 7 generations: sit-up 36/36,
    contact time 0.24 -> 0.09 s mean per run, hinge 0.0159 -> 0.0062; remaining contact = a 0.05 s impact of the finger tips at 2.4-2.5 s (middle_1, middle_0, thumb_2) and thumb-hip grazes at 1.5 s.
- Step 3 (CMA results, 20:20): stage L `cma_h.py` (36 mixed conditions, 23 generations, J 8.7 -> 1.2): landing contact solved for E0: hand-floor contact in 0/20 runs (E0: stood 20/20, hand-self 14 runs 0.02 s mean).
  BUT the result is not robust: on the E-sets stood E1 15/20, E2 17, E3 15 (v2: 20/20), failures = the seated balance during the tuck (falls at 6.6-8.0 s, phase "rise" abort tilt 82 > 49 deg): the training conditions
  did not include the E1-E3 asymmetric conditions densely enough and stopped at 6.1 s. Retrained as `cma_h4.py` (conditions 0-6 of E0-E3 + 0-7 of F0, rollouts to 9.4 s, warm start from the above). 
  Remaining contact windows seen on E0 (real contact monitor, h3 plan): start pose thumb/wrist vs hip_roll (t<0.4, 1-4 runs); 1.5 s thumb_2 vs hip_roll/yaw (5 runs, 0.02 s); 2.6-2.8 s thumb vs ankle/knee (7 runs);
  9.07-9.15 s thumb vs thumb (6 runs); 15.4 s wrist_yaw vs hip_yaw (2 runs). Stage Z (`cma_z.py`: squat/rise knots 8.2-16.4 s with COM compensation) and stage E (`cma_e.py`: knots -0.2 ... 1.9 s) address the last two / the first two.
- Step 4 (stage L retrained on E-set conditions, `cma_h4.py`, 14 generations, 20:50): 36 training conditions (E0-E3 conds 0-6, F0 conds 0-7), rollouts to 9.4 s: sit-up 35/36 (v2 itself 34/36), 20/36 free of any hand contact up to 9.4 s.
  Full-run check of generation 10 (`fin.py`): E1 stood 19/20 hand-floor contact 0/20 runs; E3 stood 20/20 hand-floor 0/20; hand-self still 10-13 of 20 runs (0.02-0.04 s mean).
  Saved as night/hands/data/h4_final.json (applied on v2 by `build_h.py`). Next: stage E (early knots, `cma_e.py`) and stage Z (`cma_z.py`) for the remaining grazes.
- Step 5 (assembled candidate v3c = v2 + stage L (h4_final) + stage E (e1_g10) + stage Z (z2_g8), 21:45): `build_v3.py`; evaluation `fin.py` (10 procs, full run + 3 s hold):
  | set | stood | ok (stood, no fall, t_floor = t_self = 0) | hand-floor runs | hand-self runs | remaining |
  |---|---|---|---|---|---|
  | E0 | 20/20 | 19/20 | 0 | 1 (0.10 s) | cond 3: start pose, right wrist_yaw on hip_roll at t<0.14 s |
  | E1 | 20/20 | 18/20 | 0 | 1 | cond 3 start pose; cond 18 sit-up failed once, retry |
  | E2 | 20/20 | 16/20 | 1 (0.09 s) | 1 | cond 3 start; conds 8, 9, 11 sit-up failed once (retry), cond 9 heavy torso 4.1 kg: finger on the floor 3.9-4.4 s |
  | E3 | 20/20 | 18/20 | 1 (0.02 s) | 1 | cond 3 start; cond 9 heavy torso: finger on floor at 3.9 s |
  | F0 | 20/20 | 18/20 | 0 | 2 | conds 10, 15: thumb_2 / wrist_yaw on hip_roll at t 0.05-0.1 s (start pose) |
  Two things fixed on the way: (1) the first Clr version ignored hand-vs-hand pairs and used a wrong exclude-signature encoding (stage Z then produced thumb-thumb contacts 8.5 and 15.4 s in 20/20 runs, 0.12 s per run; fixed and Z retrained);
  (2) stage Z objective counts clearance only up to 16.6 s.
  Finger curl as plan key (fist 1.5/1.5/1.8 rad, ramp 1.8-2.0 s, held to 9.4 s, open 9.8 s): E2 ok 16 -> 18, hand-floor runs 1 -> 0, min floor clearance -0.002 -> +0.018 m; E3 hand-floor 1 -> 0 but one more sit-up retry (cond 9).
  Stage L is being retrained on 56 E-set conditions (cma_h5, conds 0-10 of E0-E3/F0 + E1:18) to remove the sit-up retries.
- Step 6 (final assembly and freeze, 21:55-22:05): stage L retrained once more on 56 E-set conditions (cma_h5, additive on v3c, best of generation 1: sit-up 56/56 on its training conditions, only the 5 start-pose contacts left) -> final plan v3d = `traj/getup_back_v3.npz`.
  Finger variant `traj/getup_back_v3f.npz` (hand_q fist 1.5/1.5/1.8 rad, ramp 1.8-2.0 s, held to 9.4 s, open at 9.8 s; same arm/waist plan otherwise): E0 19/20, E1 19, E2 17 (2 retried sit-ups), E3 19, F0 18, min floor clearance +0.021 / +0.041 / +0.002 / +0.046 / +0.041 m
  versus v3 +0.031 / +0.029 / +0.014 / +0.043 / +0.024: the curl does not buy a consistent margin (it changes the dynamics a little and was not part of the CMA), so v3 has NO finger command and is the plan to use; v3f is kept as the measured lever-B variant.

## Final plan: how it is built (all in night/hands/, all plans are NEW files, v1/v2/v2w/v9/candA9/front_v2b are byte-identical, pinned by tests)
v3 = v2 -> stage L (`cma_h4.py` result `data/h4_final.json`: knots 1.9, 2.2, 2.5, 2.8, 3.3, 4.0, 5.0 s, offsets of shoulder pitch / roll / elbow / wrist pitch (both arms, mirrored) and WAIST PITCH, zero outside 1.7-6.2 s)
 -> stage E (`cma_e.py`, `data/e1_g10.json`: knots -0.2 ... 1.7 s, same 5 joints, start pose and the back-swing / 1.5 s hip grazes) -> stage Z (`cma_z.py`, `data/z2_g8.json`: knots 8.2-16.4 s, 4 arm joints, squat and rise,
 with the ankle COM compensation of `planedit.com_compensate` + `recalib_delta` as in build_v2) -> stage L again (`cma_h5.py`, `data/h5_final.json`, additive, E-set conditions) -> clipped to the joint ranges.
 Rebuild (not byte-identical because of the zip time stamps, arrays identical): `python night/hands/build_v3.py OUT.npz --L night/hands/data/h4_final.json --E night/hands/data/e1_g10.json --Z night/hands/data/z2_g8.json --L5 night/hands/data/h5_final.json` (add `--hand fist,1.8,2.0,9.4,9.8` for v3f).
What the edit does physically (see the diagnosis in step 1/2): at the sit-up landing the torso folds forward onto the thighs, the hanging abducted arms (arm length 0.6 m, shoulders only 0.27-0.29 m above the floor) rest on the floor beside the knees. The arms are raised forward-up
 (shoulder pitch about -1.6 ... -2.0 against -1.0 ... -1.4 before) with the elbow flexed, and the WAIST is leaned forward (+0.15 ... +0.3 rad over 2.4-4 s) to give back the backward COM shift of the raised arms (each arm weighs 4.05 kg of 39.4 kg).
 The seated robot is marginal on the backward side: waist -0.2 rad alone makes the sit-up fail 0/20, waist +0.15 keeps 20/20. Hands are not load bearing (ghost-hand test), so lifting them costs nothing if the COM is kept.
 Stage Z moves the hands apart/outward by a few cm in the squat (9.1 s thumb against thumb) and at 15.4 s (wrist_yaw / thumb against the hip_yaw link).

## Tools (night/hands/)
- `clr.py` clearance monitor (floor: hull vertices; robot: mujoco.mj_geomDistance with bounding-sphere prefilter + penetration from the contacts, pair filter = gsim's exclude list (signature = (body1 << 16) + body2) + parent-child + contype/conaffinity; includes hand-vs-hand);
  hinge = sum max(0, margin - d) dt with margin 3 cm floor / 1 cm robot; per-pair caps (`caps=`) exist for the stance but were not needed because the hinge window ends at 6.1 / 2.05 / 16.6 s.
- `fin.py PLAN NPROCS SETS [out.json]` full evaluation (stood, ok, ok after 0.2 s, falls, contact times, min clearance, hinge); `r2/diag.py PLAN SET N` real-contact windows per pair; `diagc.py` clearance windows; `render.py` PNG frames (egl);
  `kin.py` kinematic arm-pose search at a recorded state; `comp.py` waist COM compensation; `arm.py`, `handq.py`, `seatfb.py` (experiment: pelvis-pitch feedback, did not help); `build_h.py`, `build_v3.py`, `make_front_v3b.py`; x*.py = one-off experiments.
- Changed shared code (all opt-in, defaults unchanged): `gsim.py` `Sim.hand_tgt` (finger target, default 0), `player_core.py` (step() returns `hand_q`: the plan row's 14 finger angles or None; validate() checks the key),
  `hf_front.py` run_plan applies `hand_q`, `hf_front_plan.py` plan_roll carries a base plan's hand_q (roll rows open). Bit-identical play checked with `night/front/bitcheck.py`: v9 9c404a6b.., candA9 7ac2e1e0.. (reference = origin/main player), back_v1 / v2 / v3 (reference = the player without the hand_q lines) equal.
- Tests: new `runner/tests/test_hands.py` (18 tests: hand_q pass-through / validation, gsim default, sha pins of all earlier plans, validate + layout sha of the four new plans, v3 vs v2 structure, v3b = roll + v3);
  `pytest -q runner/tests/test_roll_term.py runner/tests/test_scripted.py` + all back/front/hands tests: 92 passed, 1 skipped; whole `runner/tests`: all pass (no failures).
  Runner `check` passes for layout_scripted_g1_back_v3.yaml.

## Reproduce
```
cd /home/satiadmin/isaacsim/wt_night_front/standup/scripted && source night/hands/env.sh      # sets GR00T_WBC_DIR, GSIM_SELFCOL=1, 1-thread BLAS; $PY = venv python
$PY night/hands/fin.py traj/getup_back_v3.npz 10 E0,E1,E2,E3,F0,U0,U1,U2,D4,N0,N1       # the table above (about 2 min)
$PY night/hands/r2/diag.py traj/getup_back_v3.npz E2 20                                   # remaining contact windows
$PY night/front/eval_v1b.py traj/getup_front_v3b.npz P0,P1,P2 20 10 101                   # prone chain (60 / seed 202: ... 60 10 202)
$PY night/hands/make_front_v3b.py [--out getup_front_v3r --roll_fist]                      # rebuild the chain
# searches (each generation 1-2.5 min on 6-10 procs): cma_h4.py NP OUT GENS BASE [x0.json]; cma_e.py; cma_z.py; cma_h5.py
```

## Lever B (fingers) in detail
- gsim holds the 14 Dex3 finger joints with a weak PD (kp 2, kd 0.1, clipped to 1 Nm) around 0; now around `Sim.hand_tgt`. Plan key `hand_q` (T, 14), model joint order: left thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1, then right thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1
  (left curl = thumb_2 +, middle/index negative; right mirrored; ranges in `handq.py`). A constant fist for the whole run on the v2 plan: tf 0.25 -> 0.20 s, ts 0.03 -> 0.004 s (E0), so fingers matter for t_self (thumb against knee) but not for the landing, which is carried by the wrist, forearm and thumb root.
  On v3: not a consistent margin gain (above). Robot side NOT implemented: the Player output `hand_q` would have to be mapped to the Dex3 motor order / sign convention and sent on rt/dex3/left/cmd and rt/dex3/right/cmd (one command per tick, kp/kd of the hand); the mapping and signs are unverified, and Dex3 limits differ from the MJCF ranges.

## What failed / dead ends
- Constant small arm shifts (shoulder pitch -0.15 .. -0.3, elbow 1.2-2.0, roll 1.3-1.9) without the waist: either no change (the contact moves with the torso) or the seated robot falls backward at 3.2-3.6 s (sit-up 0-12/20).
- Seat feedback on the waist from the pelvis pitch (seatfb.py): worse (10/20 -> 4-8/20). Quasi-static COM compensation by the waist alone (comp.py, 7 generations of CMA with it): too slow to converge, the free waist knots in cma_h are better.
- First clearance monitor ignored hand-vs-hand pairs and mis-decoded the exclude list: stage Z (first run) created thumb-thumb contacts in 20/20 runs; fixed and retrained. The first stage-L run (36 mixed conditions, to 6.1 s) overfitted: stood only 15-17/20 on E1-E3 (falls in the tuck at 6.6-8 s); retrained on E-set conditions to 9.4 s.
- Start-pose contact (t < 0.15 s) cannot be removed by the plan when the random joint noise already overlaps wrist and hip link at t = 0 (E sets cond 3). Stage E reduced the other starts (F0 conds) but not these.

## Not verified / caveats
- MuJoCo only (calibrated M1 model), not the robot, not Isaac. The sit-up of the real robot is faster than the sim's (back report S1); arm/waist timing at the landing may differ on the robot. A real robot with hand contact sensing is not modelled; the 3 cm floor margin is met only on average (min clearance table: +0.014 ... +0.043 on E sets, about 0 on U/D4).
- mj_geomDistance saturates at 0 for overlapping convex hulls, so the robot-pair "min clearance" of overlapping runs is the contact penetration (can read -0.07 m for hull overlaps); read it as "contact happened".
- Retries (whole-plan restart after a failed sit-up) are counted as falls in `ok`; the plan still stands after them (stood 20/20 on U1, U2), but they add a second sit-up attempt.
- The chain's back part has not been trained on the post-roll lying pose; D4 (delay) stands only 17/20 as v2 did (v2w fixed that with the waist change but has the v1 hands).
- No process of mine is left running (checked).
