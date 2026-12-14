# fall: fall-protection reflex for the standing G1 (Dex3)

## ROUND 3 (agent hands-fall, 2026-12-13) -- zero hand contact from the start of the disturbance; read this first

Goal: whole-event hand contact (floor and body) = 0 on the trip-loop mix. Everything below with robot self-collision ON, stand arm posture 0.2, +-0.65, 0.6 (`FG_STAND_ARM`, now the default of `mix_h3.py`). Nothing run on a robot. No commit.
New files: `fg_clear.py` (signed-distance clearance monitor), `mix_h3.py` (harness: stand posture default, clearance hinge, finger curl, summary by kind), `fg_hand.py` (finger targets into the sim, loop glue), `mix_opt3.py` (joint CMA of all classes on the whole-event objective), `final_spec_v2_curl.json`; `fall_guard.py` got opt-in `hand_curl` (see step 3).

**Summary of round 3 (what to take away)**
- Goal NOT fully reached (zero hand contact on every fall), but clearly closer. Whole-event hands-free (from the start of the disturbance, floor and body), robot self-collision on, stand posture 0.2 / +-0.65 / 0.6: held-out seed 501: v2 71/85 -> **v3 76/85 (89 %), v3b (with finger curl) 78/85 (92 %)**; validation seed 601: v2 77/93 -> v3 83/93 -> v3b 84/93; trip loop seeds 11/12/13: v2 36/46, v3 38/45, v3b 41/45. Induced falls 0 and false alarms 0 on all of these (and on the D-sets), after one detector margin fix (`xi_margin` 0.012; v2 had 1 induced fall / 1 false alarm on seed 601).
- Recommended spec without finger commands: `final_spec_v3.json`; with Dex3 finger commands on the robot: `final_spec_v3b_curl.json` (hand_curl 1.0, output key `hand_q`). v1/v2 specs unchanged.
- Bottlenecks: (1) the stand posture is the default of the new harness and all classes were re-tuned on it (only the 45/315 deg diagonal classes improved robustly); (2) the objective is now the signed-distance clearance hinge + whole-event contact (`fg_clear.py`): mean hinge per fall on 501: none 0.054, v2 0.0066, v3 0.0042, v3b 0.0031 m*s; (3) finger curl measured: small clearance gain, hands-free gain only after re-tuning with it (Step 8); (4) side landings: no guarded fall of the D-sets (v2, v3), the seeds 501 and 601 and the loops ended on the side, roll stage not entered, not made hands-free (Step 5).
- Remaining failures are listed under Step 4 (landing grazes of 0.03-0.14 s of the wrist/finger links in forward-diagonal prone falls, a wrist pinned under the torso in lateral torso pushes, one pre-fire thumb touch).

### Step 0: harness and baseline (held-out seed 501, 246 items, 85 baseline falls: push 65, trip_box 10, trip_snag 10; baseline end poses prone 68 / supine 17, no side landings)
- Clearance (item 2): `fg_clear.ClearMon`, per 50 Hz tick min over (hand geom, allowed other geom) of `mj_geomDistance` (hand = mesh geoms of hand_*, wrist_pitch, wrist_yaw bodies; "floor" = floor/box/bump geoms, "self" = robot geoms that MuJoCo would collide: contype/conaffinity, not the same / parent-child body, not in the exclude list); hinge = sum over ticks of max(0, 0.03 - d) x 0.02 s (m*s), floor and self part separately, from the event start to settled lying. MuJoCo 3.11 returns an exact 0.0 for some well separated mesh pairs (GJK failure; the vertex-set distance of those pairs was 9-12 cm); such a 0.0 is replaced by the (subsampled) vertex distance when it is > 1 cm. Penetration of the floor gives negative d. At the stand the closest pair is thumb_2 - hip_roll_link at 6 cm; the trips bring it to 2-3 cm (hinge 0.0002-0.0007 m*s in non-fall trips, no contact).
- v2 reproduced on seed 501: whole-event hands-free 71/85 (same as round 2), 0 induced, 0 false alarms; by kind push 52/65, trip_box 9/10, trip_snag 10/10; clearance hinge mean 0.0066 m*s per fall (baseline without guard: see table in step 5).
- Where the 14 failures of v2 are: 12 are POST-fire contacts. Forward-right / forward-left diagonals (guard direction -33..-39 deg, class 315/45, never retuned): hand on the floor 1.5-1.7 s, prone (501_240, 178, 62, 140, 68, 63); lateral right/left (+-84..93 deg): wrist pinned between torso and floor, 1.7-1.8 s (501_64, 166), or one-tick thumb touches of the opposite shoulder (501_233, 93, 70, 135); 501_32 is a 0.01 s thumb-hip touch BEFORE the fire (during the step); 501_51 fires at t=0 (event start) and has the left hand under the torso.


### Step 1: finger curl (v2 poses unchanged, only `hand_curl` = 1.0 added; seed 501, 85 falls, same events)
| spec | whole-event hands-free | after-fire hands-free | hand floor / self (n falls) | mean clearance hinge (m*s per fall) | by kind push / box / snag | torso F median / max N | induced / false alarms |
|---|---|---|---|---|---|---|---|
| none (baseline) | 14/85 | - | 71 / 19 | see json | - | 4926 / 8058 | 0 / 0 |
| v2 | 71/85 | 72/85 | 9 / 8 | 0.00658 | 52/65, 9/10, 10/10 | 946 / 77160 | 0 / 0 |
| v2 + curl | 73/85 | 74/85 | 10 / 5 | 0.00621 | 53/65, 10/10, 10/10 | 844 / 16187 | 0 / 0 |
Curl = both hands to a compact fist (`DEFAULT_HAND_FIST` in fall_guard.py: index/middle 1.5/1.7 rad flexed, thumb_1 0.7, thumb_2 2.0, thumb_0 0; the palm-frame reach of the hand drops from 0.265 to 0.168 m, thumb protrusion from 14 to 9 cm, MuJoCo kinematics), ramped at 0.3 rad per tick after the fire, released when the guard hands back. It buys +2 hands-free of 85 (self contacts 8 -> 5, floor 9 -> 10), hinge -6 %; the failures that remain are the wrist/forearm pinned between torso and floor, which fingers do not change. Robot side (NOT implemented): needs Dex3 commands on `rt/dex3/left/cmd` and `rt/dex3/right/cmd` (14 joint targets in the model order = motor order; kp/kd of the Dex3 are not set here, the sim spring is 2 N m/rad, 1 N m clip); SONIC currently does not command the fingers in the stand.


### Step 2: re-tuning the direction classes on the new stand posture (whole-event objective + clearance hinge)
Tool: `mix_opt3.py` (CMA-ES per class or class group on the training falls whose detector direction lies within +-35..40 deg of the class axes; the other classes fixed; a candidate is accepted only if the cost on ALL training falls improves). Training mix: seed 301 (200 events) + 401 (150 events) = 128 baseline falls on the new posture (never seed 501). Per fall cost = 30 x (any hand contact in the whole event) + 10 x min(contact time, 1.5 s) + 60 x clearance hinge (m*s) + impact terms (torso 1.5 F/4000 N, pelvis 1.0, arm 0.5, hand 0.5 F/1000) + 2 (guard pose != true end pose) + 3 (lying on the side). Right-hand classes stay mirror images.
- v2 on this training set: 106/128 hands-free in the whole event (cost 6.63, mean hinge 0.0034).
- class fl (45/315 deg, sigma 0.12, 18 gens, 25 items in the sector): sector 13/25 -> 20/25 hands-free; ALL training falls 106 -> 115/128, cost 6.63 -> 4.12, hinge 0.0034 -> 0.0016. Accepted -> `spec3_after_fl.json`.
- class s (lateral, sigma 0.12 first, then 0.05, 36 items, 31/36 at start): no improvement that held on all training falls (sector 31 -> 32/36, ALL: cost 4.115 -> 4.115 rejected). A first attempt with sigma 0.12 in all 94 parameters jointly (20 per generation, 4 min per generation) was too coarse (population mean cost 10 vs 6.6 at the start) and was stopped; per-class search with sectors is 4 times cheaper per candidate.
- Held-out seed 501 with `spec3_after_fl.json` (only fl changed vs v2): whole-event hands-free **76/85** (v2 71/85), push 56/65, trip_box 10/10, trip_snag 10/10; with finger curl 76/85, mean hinge 0.0042 -> 0.0037 (v2: 0.0066); 0 induced, 0 false alarms.

### Step 3: false fire found on the validation seed, detector margin (v3 = spec3_after_fl + xi_margin 0.012)
Validation seed 601 (250 events, 93 baseline falls; never used for training; used to choose between candidates, then 501 is reported once):
| run | whole-event hands-free | by kind push / box / snag | mean hinge m*s | induced | false alarms |
|---|---|---|---|---|---|
| none | 5/93 | 5/52, 0/20, 0/21 | 0.0582 | 0 | 0 |
| v2 | 77/93 | 40/52, 18/20, 19/21 | 0.00707 | **1** | **1** |
| after_fl (fl retuned only) | 83/93 | 46/52, 18/20, 19/21 | 0.00422 | 1 | 1 |
| after_fl + wrist bias (CMA, 6 parameters, `spec3_w.json`) | 81/93 | 45/52, 17/20, 19/21 | 0.00430 | 1 | 1 |
| after_fl + step_hold 0.6 / 0.8 | 83/93, 84/93 | - | 0.0040 | 1 | 1 |
| **v3 = after_fl + xi_margin 0.012** | **83/93** | 46/52, 18/20, 19/21 | 0.00418 | **0** | **0** |
The induced fall (601_191, trip_box, v2 as well as round-2's v2): capture-point fire 0.008 m outside the polygon 0.2 s after the step ended, tilt 3.7 deg, COM moving at 0.2 m/s; the baseline recovered. Longer step_hold does not help (not a stepping fire); a capture-point margin of 12 mm (cfg `xi_margin`, existing parameter, default 0) removes it with no loss: 83/93 on 601 and an identical result on 501 (76/85, 0 induced, 0 false alarms); 20 mm gave the same. The wrist bias was dropped (training 115 -> 117/128, validation worse than after_fl: 81 vs 83).
`final_spec_v3.json` differs from v2 in: poses and class gains of the classes 45 and 315 deg (indices 1, 7; right = mirror), `cfg.xi_margin = 0.012`; `step_hold` 0.45 unchanged; v1/v2 specs untouched. `final_spec_v3_curl.json` = v3 + `hand_curl` 1.0.

### Step 4: results (held-out seed 501, poses never tuned on it; 246 events, 85 baseline falls)
(`tab_r3_501.md`; stand posture 0.2, +-0.65, 0.6 for all rows; hands-free = whole event from the start of the disturbance, floor and body)
| run | whole-event hands-free | post-fire hands-free | hand floor / self (n falls) | mean hinge m*s | hinge-free falls | push | trip_box | trip_snag | torso F med / p90 / max N | induced | false alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 14/85 | 14/85 | 71 / 19 | 0.0536 | 9 | 14/65 | 0/10 | 0/10 | 4926 / 6902 / 8058 | 0 | 0 |
| v1 | 55/85 | 56/85 | 28 / 11 | 0.0130 | 35 | 35/65 | 10/10 | 10/10 | 846 / 3999 / 20402 | 0 | 0 |
| v2 | 71/85 | 72/85 | 9 / 8 | 0.00658 | 48 | 52/65 | 9/10 | 10/10 | 946 / 5119 / 77160 | 0 | 0 |
| v2 + curl | 73/85 | 74/85 | 10 / 5 | 0.00621 | 44 | 53/65 | 10/10 | 10/10 | 844 / 4631 / 16187 | 0 | 0 |
| **v3** | **76/85** | 77/85 | 8 / 3 | 0.00422 | 43 | 56/65 | 10/10 | 10/10 | 773 / 5119 / 77154 | 0 | 0 |
| v3 + curl | 76/85 | 77/85 | 8 / 3 | 0.00370 | 50 | 56/65 | 10/10 | 10/10 | 707 / 4630 / 16191 | 0 | 0 |
The target (85/85) is NOT reached: 76/85 = 89 % (v2 + posture: 71/85 = 84 %). Pelvis F max 1633 N (v2 and v3 same), arm F median 2681 N (v2 2744), end poses prone 50 / supine 35 (none on the side). The 77 kN torso spike is one contact-solver spike of one run (501_148, a torso push; same item in v2); with curl the same run peaks at 16 kN.
The 9 falls of v3 that are not hands-free: (a) six forward-diagonal prone landings (guard direction -33..-40 / +24..28 deg; torso pushes and one pelvis push) with a 0.03-0.14 s floor graze of the wrist_yaw / finger links when the forearm lands (501_240, 178, 68, 140, 62, 63); (b) 501_32: a 0.01 s thumb-hip touch BEFORE the fire (stepping, pre-fire; the guard cannot act); (c) 501_51: the guard fires at t = 0 of the replay and the left hand lies under the torso for 1.7 s (hands touch the torso already at the first tick: an artefact of that stand snapshot); (d) 501_166: torso push to the left (89 deg), prone landing with the left wrist pinned under the torso, 1.8 s.
Trip loop (`night/trip/loop.py`, --selfcol, plan `getup_candA9_abd.npz` = candA9 with the abducted stand arms, counterfactual on, seeds 11/12/13 x 50 episodes x 3 cycles; the sets of events differ between rows because the loop's get-ups and RNG chain differ; `loop_tab.py`; jsons in the scratch dir `.../scratchpad/night/hands-fall/loop/`):
| spec | events | falls | whole-event hands-free | floor / self (n falls) | induced | saved | false alarms | fall poses | torso F median / max N | pelvis F max N |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 131 | 46 | 36/46 | 9 / 6 | 0 | 0 | 0 | prone 32, supine 14 | 69 / 40967 | 833 |
| v3 | 131 | 45 | 38/45 | 7 / 2 | 0 | 0 | 0 | prone 30, supine 15 | 0 / 40967 | 1369 |
| v3 + curl | 134 | 50 | 42/50 | 7 / 2 | 0 | 0 | 0 | prone 31, supine 19 | 0 / 12126 | 1201 |
| v3b (curl, fl retuned) | 129 | 45 | 41/45 | 3 / 2 | 0 | 0 | 0 | prone 31, supine 14 | 0 / 12126 | 860 |
(by seed 11 / 12 / 13: v2 13/18, 11/15, 12/13; v3 14/18, 11/14, 13/13; v3 + curl 18/22, 11/15, 13/13; v3b 14/17, 12/13, 15/15.) 0 induced and 0 false alarms in all 9 runs. The 41 kN torso spike is the same single run in v2 and v3.

### Step 5: side landings and the roll stage (item 4): avoided, NOT made hands-free
Counted with the guard on the strong-push sets of round 1 (D0/D1 = 40 unrecoverable pushes each, 360 deg, pelvis and torso; stand posture 0.2, +-0.65, 0.6; `run_dsets.sh`, `r3_d_*.txt`), whole-event hands-free from the push (hand_ok), end poses:
| set | no guard | v2 | v3 |
|---|---|---|---|
| pelvis D0 | 7/40, side 1 (prone 28, supine 11) | 30/40, side 0 | **36/40**, side 0 |
| pelvis D1 | 6/40, side 3 | 31/40, side 0 | **36/40**, side 0 |
| torso D0 | 11/40, side 1 | 35/40, side 0 | **37/40**, side 0 |
| torso D1 | 10/40, side 2 | 37/40, side 0 | **36/40**, side 0 |
| D2 (small recoverable pushes) | 40/40 upright | 0 fires, 40/40 | 0 fires, 40/40 |
Side landings: baseline 7 of 160 falls, v2 0 of 151, v3 0 of 159 (plus 0 of 85 on seed 501, 0 of 93 on 601, none in the loops); the cost function of the retuning has +3 for a fall that ends on the side. The guard shapes lateral falls to end prone/supine, so the roll stage is not entered in any of these runs. It was not changed and is still NOT hands-free (round 1: 19/19 passive side landings end supine, hands touch the floor 0.6-0.9 s). If a real fall ends on the side the roll runs as before. The pose classification matches the true end pose in 40/40, 39/39, 40/40, 39/39 of the v3 D-set runs with a fire (v2: one mismatch, in pelvis D0).

### Step 6: what the finger curl needs on the robot (design only, nothing implemented)
`FallGuard.step()` returns an extra key `hand_q` (14 floats, MuJoCo model joint order of the Dex3: left [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1], right [thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1]; assumed equal to the motor order of `rt/dex3/left/cmd` and `rt/dex3/right/cmd`; NOT checked against the robot's Dex3 SDK) only when `cfg.hand_curl > 0` (default 0: the output is exactly as before). Each hand: index and middle flexed 1.5 / 1.7 rad, thumb_2 2.0, thumb_1 0.7 (left -0.7), thumb_0 0; ramp 0.3 rad per 20 ms tick from the open hand (the guard assumes the hand starts open). On the robot a small publisher must send these as Dex3 motor commands (q, with the Dex3's own kp/kd and torque limits, mode flags) at the moment the guard fires and release them (open hand) when the guard hands back; the sim holds the fingers with a 2 N m/rad spring clipped at 1 N m, the real Dex3 torque limit and the collision geometry of the real fingers were not checked. Whether the real hand can reach the fist in 0.15 s is untested.

### Step 7: files, commands, what failed, what is left
New / changed (all uncommitted in the worktree): `scripted/fall_guard.py` (opt-in `hand_curl`, `hand_fist`, `hand_rate`, `DEFAULT_HAND_FIST`, output key `hand_q`; defaults change nothing), `runner/tests/test_fall_guard.py` (+2 tests, v3 spec in the spec test: 23 passed), `runner/tests/test_fg_clear.py` (3 tests), in night/fall: `fg_clear.py`, `fg_hand.py`, `mix_h3.py`, `mix_opt3.py`, `mix_opt3w.py`, `mk_abd_plan.py`, `getup_candA9_abd.npz`, `loop_tab.py`, `run_loops.sh`, `run_dsets.sh`, `r3_fail.py`, `mk_tables_r3.py`, `fg_reflex.py` (wraps the guard with the finger publisher only if hand_curl > 0), `final_spec_v3.json`, `final_spec_v3_curl.json`, `final_spec_v2_curl.json`, intermediate specs `spec3_*.json`, results `r3_*.json`, logs `log_mix_opt3_*.txt`, `log_r3_*.txt`. `scripted/gsim.py`, `player_core.py`, `balance.py`, `night/trip/*`, the plans in `traj/` untouched. Tests: `python -m pytest -q runner/tests/test_fall_guard.py runner/tests/test_fg_clear.py runner/tests/test_roll_term.py runner/tests/test_scripted.py` -> 74 passed, 1 skipped.
Reproduce (from `standup/scripted/night/fall`, env as in the Reproduce section below, FG_TRAIN=train_pelvis.json):
- held-out table: `python mix_h3.py --seed 501 --n 250 --procs 8 --guards none,final_spec_v1.json,final_spec_v2.json,final_spec_v2_curl.json,final_spec_v3.json,final_spec_v3_curl.json --out r3_501_final.json; python mk_tables_r3.py r3_501_final.json`
- retune: `python mix_opt3.py --plan fl,s,f,bl,b --base final_spec_v2.json --seed 301 --n 200 --extra 401:150 --gens 18 --pop 14 --sigma 0.12 --procs 8 --out spec3_wip.json` (the accepted run: class fl only, 18 gens; `final_spec_v3.json` = `spec3_after_fl.json` + `xi_margin` 0.012)
- loops: `./run_loops.sh v3 ../fall/final_spec_v3.json 4` (needs `python mk_abd_plan.py` once), then `python loop_tab.py v2 v3 v3curl`; D-sets: `./run_dsets.sh`.
What failed / limits:
1. The goal (zero hand contact on all falls) is not reached: 76/85 on seed 501 (89 %), 83/93 on 601, 38/45 in the loops (42/50 with curl); the remaining failures are listed under Step 4 (forward-diagonal landing grazes of 0.03-0.14 s, pinned wrist in lateral torso pushes, one pre-fire thumb touch). 
2. Retuning only helped the diagonal classes 45 / 315 (training 106 -> 115/128). Lateral (s), forward (f + fl jointly, 90 items: 83 -> 84), and a wrist roll/pitch bias per class group (6 parameters) gave no gain that held on the validation seed; the first all-class 94-parameter CMA (sigma 0.08) was too slow (4 min per generation) and worse than the start population, stopped. Backward classes (bl, b) were not retuned in round 3 (failures there: 1 item, 501_135, a 0.03 s hand-hand touch).
3. The signed-distance hinge is evaluated per 20 ms tick (not per physics substep) and MuJoCo's `mj_geomDistance` returns a spurious exact 0.0 for some separated mesh pairs; handled by the vertex-distance fallback (n_fix counts in `r3_*.json` clear.n_fix). The Dex3 thumb has an extra box geom on thumb_1 that is not in the hinge (mesh geoms only); contacts of it are still counted by the contact monitors.
4. The loop with the abducted plan: the plan's final 130 rows are modified (shoulder roll ramp, com_b shift); the loop's get-ups still fail in most episodes with self-collision on (e.g. seed 11: 25 successful of 749 get-up attempts), as in round 2; the induced / saved counts come from the counterfactual run of the same event, not from the get-ups.
5. The harness stands the robot on its feet and holds it 2 s (not a real get-up) in `mix_h3.py`, as in round 2; the stand is the Player balancer, not SONIC. Pre-fire contacts depend on the SONIC stance and step, which were not measured.
6. v2 (and v3 before `xi_margin`) induced one fall in 250 events on seed 601 (a capture-point fire 8 mm outside the polygon); with the 12 mm margin 0 on 601 / 501 / loops, but the margin was chosen with the help of 601, so a fresh seed would be needed to confirm 0 induced.

### Step 8: second fl pass with the curl on (v3b = `final_spec_v3b_curl.json`, hand_curl 1.0)
CMA on class fl only, started from v3 + curl, sigma 0.07, 14 gens, same training set (sector 18/24 -> 20/24, ALL training falls 116 -> 119/128, hinge 0.00175 -> 0.00162; accepted; the f class pass was stopped, 68/70 at start). Validation seed 601 / held-out seed 501:
| run | seed | whole-event hands-free | hand floor / self | mean hinge m*s | hinge-free falls | induced / false alarms |
|---|---|---|---|---|---|---|
| v3 (no curl) | 601 | 83/93 | 10 / 3 | 0.00418 | 42 | 0 / 0 |
| v3 + curl (v3 poses) | 601 | 80/93 | 13 / 3 | 0.00413 | 48 | 0 / 0 |
| v3b (fl retuned with curl) | 601 | 84/93 | 9 / 4 | 0.00322 | 51 | 0 / 0 |
| v3b with the curl switched off | 601 | 83/93 | 10 / 5 | 0.00483 | 41 | 0 / 0 |
| v3 (no curl) | 501 | 76/85 | 8 / 3 | 0.00422 | 43 | 0 / 0 |
| v3 + curl | 501 | 76/85 | 8 / 3 | 0.00370 | 50 | 0 / 0 |
| **v3b** | 501 | **78/85 (92 %)** | 6 / 3 | 0.00308 | 48 | 0 / 0 |
What the finger curl buys (this simulator): with unchanged poses the hands-free count does not move robustly (v2 +2/85 on 501, v3 +-0 on 501, -3/93 on 601, loops 42/50 vs 38/45 with different event sets), the clearance hinge drops 12-25 % and the number of falls with every hand >= 3 cm clear of everything the whole time rises (v3 43 -> 50 of 85 on 501; 42 -> 48 of 93 on 601); when the poses are re-tuned with the curl on (v3b) it gains +1/93 on 601 and +2/85 on 501 over v3 and halves the hinge relative to v2 (0.0066 -> 0.0031). So the curl is a small but consistent clearance gain, not a way to remove the remaining failures, and it needs the Dex3 commands (Step 6). Without the curl, use `final_spec_v3.json` (76/85, 83/93).

Status: round 1 (G1-G4), round 2 and round 3 (see above) (mix retune, stand posture, propped state) done; see ROUND 2 first; see "What failed / what is left" for the open points. Everything below is **measured with robot self-collision ON**
(`rand["self_collision"]=True` in `fg_sim.make_cond`; the trip loop with `--selfcol`, `GSIM_SELFCOL=1`), so `t_self` is meaningful. Nothing was run on a robot, Jetson or other machine.
No git commit/push was made; everything is uncommitted in the worktree `/home/satiadmin/isaacsim/wt_night_fall`.

## ROUND 2 (orchestrator request, hand-back 12:30) -- read this first

All numbers: robot self-collision ON. v1 = the tuned defaults of round 1 (embedded in `fall_guard.py`, spec `final_spec_v1.json` = `{"cfg":{}}`); v2 = new tuning on the loop mix, a separate spec (`final_spec_v2.json`, loaded as `FallGuard(cfg=spec["cfg"], poses=spec["poses"])`),
the embedded defaults were NOT changed by the retune. (Code changes in `fall_guard.py` this round: propped/settling logic (item 3), `dir_refine_max`, optional `alert_roll` from round 1 unchanged; no change to the v1 poses/gains.)

### 1. Training/eval mix from the trip loop's fall distribution (`mix_h.py`, `mix_opt.py`)
- Harness `mix_h.py` (imports `night/trip/loop.py`/`env.py`/`ctl.py` read-only, `sys.dont_write_bytecode`): one episode per item = the loop's own `Episode` (calibrated conditions `H.conditions(seed,n,cal=True)`, loop floor: friction/slope/bumps, self-collision on), event kind drawn as in the loop (push 0.5 [pelvis or torso 50/50, direction 360 deg, J as `E.sample_push`], trip_box 0.3, trip_snag 0.2), the robot stands (plan getup_candA9 last row, Stand/Player balancer, 2 s hold), a snapshot is taken just before the event and the identical event (same random draws) is replayed with any guard spec; baseline = no reflex on the same snapshot.
  Deviation from the loop: the stand state comes from placing the robot on its feet and holding it 2 s instead of a real get-up, because the real get-up fails in most episodes of the loop with self-collision on (only 32 of 100 episodes got up in 340 s of building); the loop's floor, conditions, push/trip events are otherwise identical.
- Fall distribution of the mix (baseline falls, seed 301): 72 of 199 events fell (push 46: pelvis 20 / torso 26; trip_box 13; trip_snag 13); guard direction classes: forward 39, left 9, right 7, backward 10, diagonals 7; baseline end poses prone 50 / supine 11 / side 11.
- Training set: seed 301 (199 items, 72 falls) first, then seed 301 + seed 401 (248 items, 96 falls). **Evaluation: seed 501 (247 items, 85 baseline falls, 162 non-falling events for false alarms), never used for tuning.**
  CMA-ES on classes `s` (left/right) and `b` (backward) (36 parameters, init = v1; the failures after the fire were left/right/backward floor contacts), cost = 20 x (hand contact after the fire) + 8 x contact time + torso/pelvis/arm/hand impact terms + wrong pose. Not retuned: forward and the diagonals (forward was already fine: 39 of the 72 falls, few failures).
  Two stages: stage A (301 only, 5 gens, 66/72 after-fire hand-free in training; on seed 401 held-out: 60 -> 77 of 96), stage B (301+401, 5 gens, small sigma) = v2. `step_hold` 0.25 -> 0.45 s in v2 only (fixes an induced fall of v1 in a trip_snag set-down, see below).
- Two hand metrics are reported: **whole event** (as the loop counts: from the start of the event, including the stepping phase before the fall) and **after the fire** (contact time accumulated after the guard fired). Before the fire the guard cannot act; in the mix (seed 501) 59 of the 85 falls already had thumb-hip self contact BEFORE the fire (during the step or in the first 0.1 s of a torso push).

Held-out seed 501, falls only (hands-free n/N):

| run | falls (baseline fell) | hand-free whole event | hand-free after the fire | hand floor / self (n falls) | total hand contact <= 0.05 s | torso F median / p90 / max N | pelvis F median / max N | arm F median / p90 N | non-fall events: induced falls / fires of n |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 85 | 0/85 | - | 68 / 85 | 0 | 3797 / 5153 / 6580 | 0 / 4408 | 0 / 4356 | 0 / 0 of 162 |
| v1 | 85 | 14/85 | 53/85 | 31 / 63 | 30 | 909 / 3952 / 7482 | 0 / 1103 | 2710 / 3585 | 1 / 1 of 162 |
| v2 | 85 | 18/85 | 69/85 | 13 / 62 | 37 | 949 / 5050 / 20846 | 0 / 2061 | 2760 / 3944 | 0 / 0 of 162 |
| v1+stand | 85 | 55/85 | 56/85 | 28 / 11 | 69 | 846 / 3999 / 20402 | 0 / 1064 | 2685 / 4019 | 0 / 0 of 161 |
| v2+stand | 85 | 71/85 | 72/85 | 9 / 8 | 78 | 946 / 5119 / 77160 | 0 / 1633 | 2744 / 3712 | 0 / 0 of 161 |


Reading: the mix is much harder than D0/D1 (D0/D1: pushes only, pelvis). With the standing arm posture of today: v1 14/85 whole-event hands-free (0/85 baseline), 53/85 after the fire; v2 18/85 and 69/85 (81 %); whole-event hand floor contact 31 -> 13 falls. Torso force p90 3952 -> 5050 N for v2 vs 5153 baseline p90 and 909 -> 949 N median vs 3797 baseline;
one-run spikes (7.5 kN v1, 20.8 kN v2; baseline max 6.6 kN) are single contact-solver spikes, not typical (p95 4451 / 5766 N). Arm force median ~2.7 kN: the arms/forearms take the impact by design (baseline arm force median 0). v2 vs v1 on the first-round sets (pelvis pushes, unchanged sets): D0 28/40 and D1 31/40 hand-free (v1: 34-35 and 36-38), torso pushes D0 29/40, D1 27/40 (v1 28, 30): the mix tuning trades pelvis-push hands-free for mix hands-free; v1 stays the default.
Loop (`night/trip/loop.py`, --selfcol, `--reflex fg_reflex.py` with `FG_SPEC=final_spec_v2.json`, seeds 11/12/13 x 50 x 3): 130 events, 45 falls, 0 saved, **0 induced, 0 false alarms**; fall-phase hand contact (loop's whole-event count) floor 5/3/2, self 12/12/10 of 15/16/14 falls. (v1 with the final code, seeds 11/12/13 x 50 x 3: 134 events, 48 falls, 0 induced, 0 false alarms (outputs `r2v1_s*` in the scratch dir); v1 in round 1: 0 induced; v1 on the mix seed 501 induced ONE fall: trip_snag item 501_1, capture point 6 mm outside the polygon 0.27 s after the swing foot set down with the COM still moving at 0.25 m/s; v2's step_hold 0.45 s removes it, 0 induced on 162 non-falling events.)

### 2. Standing arm posture: test and recommendation for SONIC (nothing SONIC-side changed)
Hypothesis confirmed. The thumb (Dex3 thumb_1/thumb_2 link) touches the hip_roll_link, in the current standing arm posture (shoulder pitch 0.2, shoulder roll +-0.2, elbow 0.6, wrists 0) not only in falls but **in every trip/step event even without a fall** (91 of the 127 non-falling events of seed 301 have thumb-hip self contact: trip_snag 36 of 36, trip_box 55 of 55, during the step at ~1.2 s; the 36 non-falling pushes: none) and ~0.1 s after a torso push.
Opt-in variant (code only in the harness, no plan file touched): `FG_STAND_ARM="sp,sr,el[,wr[,sy]]"` environment variable in `fg_sim.py` and `mix_h.py` replaces the arm joints of the last (standing) row of the plan for the stand/balancer and shifts the balancer's COM point `com_b` by the MuJoCo COM change of the pose (without that shift the variants fall more).
Same 199 mix events (seed 301), baseline, no guard; "events with hand contact" counts every event incl. falls (falls always touch the floor):

| stand arm posture (sp, sr, el) | falls (push / box / snag) | events with hand contact | non-fall events with thumb-hip contact |
|---|---|---|---|
| 0.2, 0.2, 0.6 (current) | 72 (46/13/13) | 163 | 91 |
| 0.2, 0.5, 0.6 | 74 (46/14/14) | 145 | 77 |
| **0.2, 0.65, 0.6** | **73 (46/13/14)** | **65** | **0** |
| 0.2, 0.8, 0.6 | 76 (46/15/15) | 68 | 0 |
| 0.2, 1.0, 0.6 | 83 (47/17/19) | 77 | 0 |
| 0.2, 0.8, 0.9 | 64 (47/8/9) | 64 | 0 |
| 0.2, 0.8, 0.3 | 94 (48/24/22) | 87 | 0 |
| 0.3 / 0.4, 0.8, 0.6 | 66 / 53 (47/10/9; 45/4/4) | 60 / 47 | 0 |
| 0.0 / -0.2 / -0.4, 0.5, 0.6 | 113 / 140 / 160 | 106 / 135 / 156 | 0 |
| 0.0, 0.35, 1.2 | 75 | 199 | 124 |
Recommendation: **abduct the shoulders: shoulder roll +-0.65 rad (37 deg, current 0.2), shoulder pitch 0.2 and elbow 0.6 unchanged** (left roll +0.65, right roll -0.65). Effects: thumb-hip contact in non-falling events 91 -> 0, events with any hand contact 163 -> 65 (the rest are the falls), falls 72 -> 73 (push 46 -> 46, trips 13+13 -> 13+14), so stepping/push survival is unchanged within noise.
Do NOT move the arms forward (shoulder pitch < 0.2: falls rise to 113-160 of 199 because the trip momentum scenario is much less forgiving with the COM forward); more roll than ~0.8 rad costs survival (1.0: 83 falls) and a less bent elbow (0.3) as well (94). Bending the elbow more (0.9) or moving the arms back (pitch 0.3-0.4) even reduces falls (64 / 53-66) -- a side finding for the SONIC posture, not tested for walking.
Standing and recoverable pushes (variant 0.2, 0.65, 0.6; pelvis and torso sets, no guard): D2 40/40 upright for both sets, D0/D1 unrecoverable pushes still fall 40/40 (so the push survival margin is not reduced in these sets; a Jcrit bisection was not repeated).
Torso-push sets D0/D1 without guard: hand-free 0/40, 0/40 -> 11/40, 10/40 (self contact 40 -> 15 and 13). With the guard on the variant: v1 torso D0 28 -> 33/40, D1 30 -> 37/40; v2 torso D0 35/40, D1 37/40 (v2 without the variant: 29, 27); pelvis sets v1 D0 36, D1 36 (34-35, 36-38 without); v2 30/31 (28/31).
On the mix (seed 501, table above): hands-free whole event v1 14/85 -> 55/85, v2 18/85 -> **71/85 (84 %)**; by kind with v2 + variant: trip_snag 10/10, trip_box 9/10, push-pelvis 18/24 (whole event; 19/24 after the fire), push-torso 34/41.
Caveats for the real robot: simulated with the Player balancer, not SONIC; COM of the arms in the balancer was compensated by the model; SONIC's policy may have its own default/stand pose and gait that the new posture changes; the gain (abducted arms) increases the lateral footprint (arms 37 deg out); Dex3 hand collision geometry is as in the model. Test first with the rope.

### 3. Propped / undefined end states (items "ended propped at 50-54 deg, no next_getup")
Cause: after 3 s the guard classified the pose at the timeout whatever the posture; two D1 runs were still upright-ish (tilt 50-54 deg, pelvis 0.3-0.4 m, kneeling/leaning on arms) and got pose 'upright', `next_getup=None`.
Now: new states `settling` and (if the robot is back on its feet) a hand-back. If not lying (tilt > 60 deg, at rest) 3.0 s after the fire the guard goes to `settling`: joints are held where they are with the soft landing gains for up to 2.5 s so that the body sinks; every tick `next_getup` is set provisionally from the side the chest faces (`R[2,0] >= 0` -> 'back', else 'face_down'); if the robot lies down it lands normally; if it stays propped it ends `done` with `pose = supine|prone`, `propped = True`, `next_getup = back|face_down`; if the tilt is below 15 deg and at rest for 0.5 s it returns to `armed` (`recovered = True`, output None: the standing controller has the joints again). `pose` 'other'/'upright' at landing is mapped the same way. Tests: `test_propped_is_settled_and_decided`, `test_upright_again_after_fire_hands_back` (21 tests in the file now incl. `test_tuning_specs_load_and_fire` for the two specs).
Result: on pelvis D0/D1 the guard pose equals the true end pose in 78/80 runs within the 4 s window (round 1: 78/80 as well, but the 2 misses were wrong 'upright'); the other 2 runs were still `settling` at the end of the window and carried the provisional `next_getup` (its correctness is only unit-tested). On the mix seed 501 every fall ends with a `next_getup` that matches the loop's own classification (85/85 for v1 and v2). Side effect: pelvis D0/D1 hand-free of v1 now 34/40 and 37/40 (round 1: 35, 38): one run per set changed because of the soft settle gains.

### Round-2 files
`mix_h.py` (harness), `mix_opt.py` (CMA on the mix), `mk_v2.py`, `mk_tables_mix.py`, `fg_reflex.py` (module for `loop.py --reflex`, spec via env `FG_SPEC`, default `final_spec_v2.json`), `final_spec_v1.json`, `final_spec_v2.json`, `stand_sweep.py` / `stand_var.sh` / `stand_diag.py` (posture tests), results `mix_*.json`, `mix_opt_*.json`, `log_mix_opt_*.txt`, `log_stand_var*.txt`, trip-loop outputs in the scratch dir `/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/fall/r2v2_s{11,12,13}.{json,md}`.
Reproduce: `cd standup/scripted/night/fall; export GR00T_WBC_DIR=... FG_TRAIN=train_pelvis.json; python mix_h.py eval --seed 501 --n 250 --guard final_spec_v2.json --out x.json` (guard `none`, `final_spec_v1.json`, env `FG_STAND_ARM=0.2,0.65,0.6` for the variant); loop: `cd ../trip; FG_SPEC=../fall/final_spec_v2.json python loop.py --episodes 50 --cycles 3 --seed 11 --procs 3 --selfcol --reflex ../fall/fg_reflex.py --out x.json`.
Not done in round 2: no retune of forward/diagonal classes, no retune for the new stand posture (v1/v2 were tuned with today's posture), the real-robot parts, hands-free roll.

---

## Summary

- `fall_guard.py` is a supervisor (silent while armed) with a capture-point fall detector and a direction-dependent reflex (8 direction classes, CMA-ES tuned), end-pose classification and a roll stage.
- Unrecoverable pelvis pushes in all 360 deg (D0), same with asymmetries (D1): detector fires 40/40 (latency median 0.12 s after push onset, max 0.54 s; first impact >= 0.23 s later), false fires on 40 small recoverable pushes (D2): 0/40.
- Hand contact (floor or self; "hand_ok" = both zero): baseline 0/40 and 0/40 -> guard **35/40 (D0) and 38/40 (D1)** on the pelvis-push sets, i.e. **below the 38/40 pass line on D0**, at the line on D1; the
  remaining contacts are all <= 0.05 s long (one-tick brushes of a thumb/knee link, see below): runs with total hand contact <= 0.05 s are 40/40 and 40/40. On the harder torso-push sets: 28/40 and 30/40 (see why below).
- Impact vs baseline (pelvis sets, medians): head acceleration (15 ms) 30.4 -> 19.7 g (D0), 29.7 -> 17.3 g (D1); max 38.5 -> 27.7 g; peak torso contact force max 7194 -> 3719 N (D0), 7173 -> 3332 N (D1); torso acceleration median 14.6 -> 9.3 g.
- The reflex does not aim to prevent the fall (it saved no fall in the trip loop; 1 of 40 pelvis D0 runs and 3 of 40 torso D1 runs stayed upright after the reflex, a side effect). In the step/trip loop it causes 0 extra falls and 0 false alarms (seeds 11/12/13, 50 episodes x 3 cycles each, plus 20 x 3): 134 independent events, 47 falls, all followed by the reflex, 0 induced, 0 saved.
- End pose classification (supine/prone/side) = ground truth in 40/40 (D0) and 38/40 (D1) pelvis runs and 40/40, 40/40 torso runs (the 2 misses: robot ended propped at tilt 50-54 deg, the guard says 'upright'); with the reflex shaping, lateral falls end supine or
  prone, none on the side, so the roll stage is rarely needed. The roll stage itself turns side landings to supine (19/19, passive test) but is NOT hands-free (see below).

## Reproduce (all from `/home/satiadmin/isaacsim/wt_night_fall/standup/scripted/night/fall`, python = `/home/satiadmin/isaacsim/venvs/standup/bin/python`)

```
export GR00T_WBC_DIR=/home/satiadmin/isaacsim/GR00T-WholeBodyControl GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # GR00T_WBC_DIR is also defaulted in fg_sim.py
# final guard (defaults of fall_guard.py == final_spec.json), pelvis-push sets (primary) and torso-push sets (secondary), D0,D1,D2 in one run each (80+40 episodes, ~1 min with 5 procs):
FG_SETS=sets_pelvis.json python fg_eval.py --guard g0e.json --out final_pelvis.json      # g0e.json = {"cfg":{}} = the defaults
FG_SETS=sets_torso.json  python fg_eval.py --guard g0e.json --out final_torso.json
python mk_tables.py base_pelvis.json final_pelvis.json                                    # the tables below
# baseline without reflex (already stored as base_pelvis.json / base_torso.json):  FG_SETS=sets_pelvis.json python fg_eval.py --guard none --out base_pelvis.json
# step/trip loop (reads night/trip, writes outside):
cd ../trip && python loop.py --episodes 50 --cycles 3 --seed 11 --procs 3 --selfcol --reflex ../../fall_guard.py --out /tmp/x.json     # seeds 11,12,13; also --episodes 20 --seed 11
# unit tests
cd /home/satiadmin/isaacsim/wt_night_fall/standup && python -m pytest -q runner/tests/test_fall_guard.py runner/tests/test_roll_term.py runner/tests/test_scripted.py    # 63 passed, 1 skipped
# tuning (CMA-ES, 5 procs): FG_TRAIN=train_pelvis.json python fg_opt.py f|b|s|fl|bl --gens 14 --pop 10 --items 24 --init opt_X.json ; fg_joint.py f fl ... ; fg_build.py spec.json f=.. b=.. s=.. ; emit_tuned.py spec.json (writes TUNED_POSES into fall_guard.py)
# roll check: FG_SETS=sets.json python roll_t4.py 1.5      # 19/19 supine, 0 hands-free
```
The pushes/set json files (`sets_pelvis.json`, `sets_torso.json`, `train_pelvis.json`, `jcrit_pelvis.json`, `base_*.json`) are stored here; the generators `mk_sets.py`, `mk_sets2.py`, `mk_train.py` (env `FG_BODY=1` = pelvis) were not re-run at the end.
Optimiser logs: `log_opt_*.txt`, `log_joint_*.txt`. Final spec: `final_spec.json`. Raw per-episode results: `final_pelvis.json`, `final_torso.json`.

## Sets (fixed seeds)
Standing = last row of getup_v9.npz placed on flat feet (gsim.place_on_feet), held by the Player balancer (what the robot runs at the end of a get-up). Self-collision ON. A push = external force on the
**pelvis** (primary sets, `sets_pelvis.json`) or on the torso (`sets_torso.json`) in the robot heading frame, duration 0.08-0.2 s, direction 0-360 deg.
Critical impulse of the balancer J_crit(direction): torso 7.9-12.6 N s, pelvis 10.4-21.7 N s (bisection, `jcrit*.json`).
- **D0**: 40 unrecoverable pushes, directions (i+u)*9 deg shuffled (rng 2026), J = J_crit(dir) x U(1.3, 2.2) (x1.15 until the baseline falls), conditions `H.conditions(101,40,cal=True)[i]`. Baseline falls 40/40.
- **D1**: same pushes + torso COM dy +-0.015 (random sign), one leg kp x0.9 (random side), floor friction 0.6. Baseline falls 40/40.
- **D2**: 40 small recoverable pushes, J = J_crit x U(0.3, 0.7) (x0.85 until the baseline stays upright). Baseline upright 40/40. D2 stepping false-positive set = the step/trip loop (scripted steps, boxes, snags; table below).
- The CMA training pushes (`train_pelvis.json`, 300 items, condition seed 202) are different from D0/D1.

## Results: pelvis pushes (primary)
Columns: hand_ok = runs with zero hand floor time and zero hand self-contact time (hand = hand_*, wrist_pitch, wrist_yaw bodies; the monitor is `hf_lib` t_floor / t_self); floor/self = number of runs with any such contact;
torso F = peak normal force on torso_link from floor contact; head acc = 15 ms mean acceleration of a point 0.375 m above the torso origin; motor sat. = longest time a joint torque sat at gsim.EFF; ext. joint load = peak |qfrc_constraint| / EFF
(impact dominated); latency = fire time after push onset; lead = fire to first ground impact (min over runs).

| run | hand_ok (no floor, no self) | hand floor | hand self | torso F med/max N | head acc 15 ms med/max g | torso acc med g | motor sat. s max | ext. joint load max (x EFF) | hand speed med/max m/s | fired | latency med/max s | lead min s | class ok | end poses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline D0 | 0/40 | 31 | 39 | 2363 / 7194 | 30.4 / 38.5 | 14.6 | 2.94 | 31 | 3.48 / 3.80 | 0 |  |  | 0/0 | prone 18, supine 9, side_L 7, side_R 6 |
| guard D0 | 35/40 | 2 | 3 | 1936 / 3719 | 19.7 / 27.7 | 9.3 | 0.37 | 28 | 4.22 / 6.10 | 40 | 0.12 / 0.50 | 0.23 | 40/40 | prone 15, supine 24, upright 1 |
| baseline D1 | 0/40 | 32 | 39 | 2202 / 7173 | 29.7 / 39.2 | 14.6 | 3.10 | 30 | 3.49 / 4.00 | 0 |  |  | 0/0 | prone 19, supine 9, side_L 7, side_R 5 |
| guard D1 | 38/40 | 1 | 1 | 1210 / 3332 | 17.3 / 26.7 | 7.8 | 0.39 | 26 | 4.29 / 6.01 | 40 | 0.12 / 0.54 | 0.24 | 38/40 | prone 17, supine 23 |
| baseline D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.7 | 0.3 | 0.00 | 1 | 0.17 / 0.30 | 0 |  |  | 0/0 | upright 40 |
| guard D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.7 | 0.3 | 0.00 | 1 | 0.17 / 0.30 | 0 |  |  | 0/0 | upright 40 |

by direction class (hand_ok /10, median head acc g, median torso F N), baseline -> guard
- D0: fwd: 0->9/10, head 36.8->16.9, torso 4350->0; back: 0->7/10, head 33.8->24.7, torso 6778->2670; left: 0->10/10, head 27.7->20.1, torso 0->1998; right: 0->9/10, head 26.8->17.0, torso 189->1363
- D1: fwd: 0->9/10, head 36.6->17.1, torso 4094->436; back: 0->9/10, head 29.4->23.0, torso 4200->2104; left: 0->10/10, head 28.7->18.1, torso 0->1172; right: 0->10/10, head 29.1->14.4, torso 416->1184


## Results: torso pushes (secondary, harder)

| run | hand_ok (no floor, no self) | hand floor | hand self | torso F med/max N | head acc 15 ms med/max g | torso acc med g | motor sat. s max | ext. joint load max (x EFF) | hand speed med/max m/s | fired | latency med/max s | lead min s | class ok | end poses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline D0 | 0/40 | 29 | 40 | 3738 / 7681 | 30.4 / 38.5 | 15.2 | 2.90 | 30 | 3.48 / 3.82 | 0 |  |  | 0/0 | prone 19, supine 11, side_L 4, side_R 6 |
| guard D0 | 28/40 | 6 | 9 | 1450 / 4122 | 16.9 / 32.4 | 8.3 | 0.50 | 29 | 4.11 / 6.26 | 40 | 0.26 / 0.42 | 0.22 | 40/40 | prone 14, supine 25, upright 1 |
| baseline D1 | 0/40 | 29 | 40 | 3834 / 6463 | 31.5 / 38.9 | 16.4 | 2.92 | 31 | 3.48 / 4.00 | 0 |  |  | 0/0 | prone 20, supine 11, side_L 4, side_R 5 |
| guard D1 | 30/40 | 0 | 10 | 1252 / 4510 | 15.7 / 32.1 | 6.8 | 0.46 | 20 | 4.15 / 5.64 | 40 | 0.24 / 0.42 | 0.22 | 40/40 | prone 14, supine 23, upright 3 |
| baseline D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.5 | 0.1 | 0.00 | 1 | 0.10 / 0.17 | 0 |  |  | 0/0 | upright 40 |
| guard D2 | 40/40 | 0 | 0 | 0 / 0 | 0.2 / 0.5 | 0.1 | 0.00 | 1 | 0.10 / 0.17 | 0 |  |  | 0/0 | upright 40 |

by direction class (hand_ok /10, median head acc g, median torso F N), baseline -> guard
- D0: fwd: 0->4/10, head 37.7->17.2, torso 4293->0; back: 0->10/10, head 30.1->25.3, torso 5732->3266; left: 0->7/10, head 27.9->15.6, torso 493->1302; right: 0->7/10, head 28.6->15.0, torso 0->1626
- D1: fwd: 0->2/10, head 37.6->14.2, torso 4328->11; back: 0->10/10, head 29.0->26.0, torso 4885->2566; left: 0->8/10, head 29.0->14.9, torso 400->1183; right: 0->10/10, head 29.9->14.7, torso 200->1177


Hand contact time of the guard runs (pelvis): total hand floor+self time <= 0.05 s in 40/40 (D0) and 40/40 (D1) runs, strictly 0 in 35 and 38 (baseline: median 3 s). Torso sets: <= 0.1 s in 39/40 (D0) and 40/40 (D1), strictly 0 in 28 and 30.
Fire reasons: pelvis sets 80/80 capture-point; torso sets 48 capture-point, 32 impulse (the lean-rate trigger).

## Step / trip loop (false-positive set with stepping, `night/trip/loop.py`, self-collision ON, my guard as `--reflex`)
| seed, episodes x cycles | events | falls without reflex / with reflex | saved / induced | false alarms (fired, no fall) | falls where guard fired and it protected | fall poses |
|---|---|---|---|---|---|---|
| 11, 20 x 3 | 24 | 5 / 5 | 0 / 0 | 0 | 5 / 5 | prone 4, supine 1 |
| 11, 50 x 3 | 48 | 15 / 15 | 0 / 0 | 0 | 15 / 15 | prone 10, supine 5 |
| 12, 50 x 3 | 36 | 16 / 16 | 0 / 0 | 0 | 16 / 16 | prone 11, supine 5 |
| 13, 50 x 3 | 50 | 16 / 16 | 0 / 0 | 0 | 16 / 16 | prone 12, supine 4 |
(The 20 x 3 run is the same seed as the 50 x 3 seed-11 run, so independent events: 134, falls 47.) The first WIP guard induced 13 extra falls in this loop (trip_snag 1 -> 9, trip_box 3 -> 8); that is the regression the stance logic removes. In the loop's own falls (stepping/tripping, not standing pushes) the hands still touch the floor and/or the body: floor contact in 9, 3, 5 and self contact in 11, 12, 13 of the 15, 16, 16 falls (seeds 11, 12, 13), i.e. the hand-free goal is NOT met for falls that start from a moving/stepping state (the poses were tuned on standing pushes). Raw: `<scratch>/fin*_s*.md/.json` (scratch dir `/media/satiadmin/data0/claude-tmp/claude-1000/s/328327287729/scratchpad/night/fall/`).

## What was built

`standup/scripted/fall_guard.py` (pure numpy, imports only `balance` for the rotation/sole helpers; `player_core.JOINT_RANGE` is read lazily):

```
g = FallGuard()                       # 50 Hz, same cadence as Player
out = g.step(t, q, dq, quat, gyro, tau=None, q_cmd=None)   # None while armed / disarmed
# out = dict(q[29], kp[29], kd[29], state, direction, pose, tilt, t_fall)  once the reflex runs
g.state      # 'armed' | 'falling' | 'landed' | 'rolling' | 'done' | 'disarmed'
g.direction  # fall direction in the heading frame (deg, 0 forward, 90 left)
g.pose       # 'supine' | 'prone' | 'side_L' | 'side_R'  (after landing)
g.next_getup # 'back' | 'face_down' | None
g.disarm() / g.arm()                  # disarm while a get-up plan runs
```

- Supervisor: returns None while armed, so the standing controller (Player balancer in sim, SONIC on the robot) stays in control. After the
  fire it owns all 29 joints (kp/kd included), rate limited (0.2 rad per tick = 10 rad/s) and clipped to the joint range.
- Detector: capture point of the Balancer-style COM estimate (fixed COM point in the pelvis frame rotated by the IMU minus the mean of the 8 sole
  points from the leg FK, auto-zeroed over the first 25 quiet ticks) against the support polygon; fires when the signed distance of the capture
  point to the polygon is > 0 for 2 consecutive ticks; backups: lean impulse (rate > 0.8 rad/s and tilt > 0.8 deg), tilt > 28 deg, tilt > 14 deg with rate 0.9.
  No height/contact sensor needed. Stance awareness (added after the trip agent's feedback): see below.
- Reflex: 8 direction classes (0, 45, ... 315 deg in the heading frame), von-Mises blending (kappa 6) of the class poses and class gains
  (kp_leg, kp_leg_land after tilt > land_tilt, kp_arm, land_tilt). The poses are CMA-ES tuned (see below). Backward: sit down (hip/knee flexion), waist
  forward, arms forward/up; forward: knees flexed, elbows bent, forearms in front/up; lateral: falling side arm out. The right-hand classes are mirror images.
  The shoulder rolls go out first (`arm_roll_first` is 0 in the final version, see "what failed").
- After landing (tilt > 60 deg and |gyro| < 0.6 for 12 ticks): classify (supine / prone / side_L / side_R), supine -> arms to the get-up rest pose
  (row 0 of getup_v9), side -> roll stages (waist-yaw twist) to supine, `next_getup` says which get-up plan fits ('back' for supine, 'face_down' for prone).
- `runner/tests/test_fall_guard.py`: 17 tests in round 1, 21 after round 2 (pure numpy by AST, no fire on the two real standing logs, fire on the real lean-over at the end of 001958,
  fire on synthetic falls in 6 directions with bounded latency and direction error, sane command, disarm/arm, small lean + noise no fire, stepping is
  not a fall, large tilt while stepping fires, alert stage, classify_pose).

Real standing logs (`standup/robot_logs/2026-12-11/`): `getup_run_20261212_002637.npz` after t = 25.5 s and `..._001958.npz` from 23.3 s to 47.3 s: no fire (max signed capture-point distance -0.032 m,
i.e. 3.2 cm inside the support polygon). 001958 ends with a real damped lean-over at ~48.2 s: the guard fires there (test).

## Stance awareness (feedback from the trip agent at 07:04)

The first version fired in scripted steps (one-leg stance: the capture point is legitimately outside the two-foot polygon) and induced 13 extra falls in the trip loop
(trip_snag 1 -> 9 falls, trip_box 3 -> 8). Fix: the guard measures the sole height difference along the PELVIS z axis (joint-made lift only, not tilt; step_dz = 2 cm) and the speed
at which the feet move apart (step_v = 0.30 m/s); either one marks `stepping` (held 0.25 s after it ends). While stepping the COM/velocity estimate is reset and
only tilt > 30 deg with a positive tilt rate can fire. (First attempt with a gravity-frame height difference and step_v 0.08 flagged lateral pushes as steps and broke two unit tests;
fixed by the pelvis-frame difference and the higher speed threshold.) Result in the trip loop: 0 induced falls, 0 false alarms (table below).

## How fall_guard sits next to SONIC on the robot (design only, nothing implemented robot-side)

Facts from the repo: the get-up runner (`runner/getup_runner.py`) already watches for a foreign writer on `rt/lowcmd` (`link.foreign_lowcmd()`, watchdog reason
`foreign_lowcmd` -> decision `release`: stop publishing). SONIC (GR00T whole-body controller on the Jetson) publishes `rt/lowcmd` at 500 Hz while it balances. A second publisher on the same topic
is not arbitrated by DDS (last sample wins, interleaved commands flicker), so the guard must replace SONIC on the topic, not run beside it.
Proposed mechanism (a supervisor with two modes):
1. The guard process subscribes `rt/lowstate` (q, dq, IMU quaternion, gyro) at 500 Hz and feeds `step()` at 50 Hz (every 10th sample; the low-pass and counters in the module are tuned for 50 Hz). It publishes nothing while armed. SONIC keeps `rt/lowcmd`.
2. Takeover on fire, either (a) a mux: SONIC publishes to a private topic (or the deploy's output is remapped), a small forwarder copies it to `rt/lowcmd` while armed and
   switches to the guard command when `step()` returns a dict; or (b) if SONIC cannot be remapped, the guard process on the fire event (i) sends SIGSTOP to the SONIC deploy process (or its stop key) and
   (ii) starts publishing `rt/lowcmd` itself at 500 Hz with the CRC and mode fields SONIC uses, `q_cmd` = SONIC's last published targets (the module starts the reflex from `q_cmd` to avoid a jump), kp/kd as returned
   (kp/kd are absolute gains in the same units as SONIC's; checked against base_gains() in the module). The gap in which nobody publishes must stay below ~20 ms (a tick of the guard at 50 Hz); until then the motors hold the last command.
3. The 50 Hz output is held (zero-order) between guard ticks or linearly interpolated to 500 Hz.
4. Arm/disarm: `disarm()` while a get-up plan runs (the plan is the controller then; the foreign_lowcmd logic must exempt the guard's own writer), `arm()` after the plan hands over to SONIC / balance. After `state == 'done'` the guard
   reports `next_getup` ('back' or 'face_down') for the operator or the get-up runner and stays quiet.
5. Safety: a guard that fires falsely drops the robot's own balance; the detector has margin on the real standing logs (-0.032 m) but the real-robot COM offset auto-zero and the SONIC gait (walking, not only standing) are NOT validated. Do not enable on the robot without
   a damped-by-rope test first; the reflex torques in sim are clipped at gsim.EFF (see the saturation remark below), the real motors may saturate earlier.

## What failed / limits (honest list)

1. **Pass line not fully met on D0**: hand-free 35/40 (D0) and 38/40 (D1) on the pelvis-push sets, not 40/40. All 5+2 failing runs have total hand contact <= 0.05 s (a single monitor tick: a thumb link
   against torso_link / a hip link, or a knee link, e.g. D0 204/207/220 deg = backward-right push, thumb vs torso_link 0.04 s). On the torso-push sets only 28/40 and 30/40: a torso push moves the torso against the arms
   so that the thumb touches the hip_roll_link ~0.1 s after push onset, **before any detector can fire** (also in the no-reflex baseline; the Dex3 thumb is only 2.2 cm from the hip_roll_link when standing). The
   forward class is the weakest there (4/10, 2/10) because the hands are still next to the hips at the detector latency of 0.26 s on torso pushes; ~0.1 s of earlier arm clearance would be needed (alert stage `alert_roll`, tried, see 5.).
2. Strict "0 hand contact" is a hard criterion: the guard reduces the hand floor+self contact time from 3 s median (hands lie under/against the body) to 0 in most runs, but a tick-long brush remains in a few.
3. **Joint torque**: the sim clips motor torque at gsim.EFF, so "torque beyond EFF" cannot be exceeded by construction. Reported instead: time at saturation (`tau_sat_s`, baseline max 2.9-3.1 s, guard max 0.37-0.50 s) and the
   external joint load from constraint forces (`ext_peak` = max |qfrc_constraint| / EFF = 20-31 for both baseline and guard: impact dominated, not informative). The real motors may saturate differently.
4. **Hand speed rises**: peak hand speed median 3.5 -> 4.2 m/s, max 3.8-4.0 -> 6.0-6.3 m/s (the arms swing out to the pose; kp_arm up to 1.1 x the base gain). Harmless in sim; on the robot check the arm motor limits.
5. Attempts that did not work: (a) `arm_roll_first` gating (shoulder rolls out first, everything else held for up to 0.2 s): reduced early thumb-hip contact in single tests but made the CMA plateau at 0/24 hand-free (the hold delays the leg flexion);
   final default 0.0 (off); (b) `alert_roll` alert stage (partial takeover of the two shoulder rolls on a lean-rate/capture-point warning, no joint of the standing controller touched except the two rolls): code and test are in, default off;
   on pelvis D0 20-item test hand_ok 0 -> 2/20 only, so not enabled; (c) standing with the arms abducted / wrist roll variants (`FG_ARM_ROLL`, `FG_WRIST` env in fg_sim.py, experiment only): wrist roll 1.6 rad reduced hand-hip contact time but
   does not change the standing pose that SONIC / the get-up plans produce; (d) CMA-optimised diagonal classes (45/135/225/315 deg) tuned one at a time made the neighbouring forward class worse (hand_ok 29 -> 16) because classes blend (kappa 6, ~25 % weight
   from the neighbour at 45 deg); fixed by joint optimisation of neighbouring classes (`fg_joint.py`: f+fl, then s+fl in the context of the others); (e) heading frame is degenerate when the body is lying (direction refinement is now only done while tilt < 40 deg, `dir_refine_max`).
6. **Roll to supine (side landings)**: `DEFAULT_ROLL_STAGES` (waist-yaw twist 1.5 rad for 1.2 s, then back, arms forward, legs near straight) turned all 19 passive side landings I tried (baseline side falls from D0/D1) to supine
   (earlier test, before the final poses), but the hands touched the floor for 0.6-0.9 s in the roll; a CMA over the roll parameters (`roll_opt.py`) did not reach hands-free in the time (0/10 at gen 1, killed).
   With the reflex almost no run ends on the side any more (0 side landings in the final D0/D1 pelvis and torso sets) so the roll stage is exercised only by unit logic here; **the final-guard roll was not re-run on side landings** (passive test only).
7. Classification: guard pose = ground truth in 78/80 pelvis runs and 80/80 torso runs; in 2 D1 runs the robot ended propped (tilt 50-54 deg, pelvis 0.3-0.4 m high, kneeling/leaning on arms) when the 3 s timeout
   ended the 'falling' state; the guard calls that 'upright' and gives no `next_getup`. Another limit: `direction` of the detector is estimated at the fire event and refined while tilt < 40 deg only.
8. The tuned poses were fitted on pelvis pushes of one robot model with the Player balancer as the stand controller; D0/D1 use other pushes/conditions than the training set (cseed 202) but the same plan, mass model and floor.
   Over-fitting to this sim is likely; SONIC walking (not standing) and sensor noise/latency of the real lowstate were not tested. kp/kd are in the module in absolute units (base_gains, SONIC-scale) -- the real kp of SONIC was not read.
9. The fall detector measured on the real standing logs only (no real falls except the damped lean-over at 48 s of 001958). Quiet-time COM auto-zero (25 ticks) needs the robot to be still for 0.5 s after arm().

## What is left

- Make D0 40/40: joint tuning of all 8 classes together (94 parameters; the forward / backward-right classes) with more training pushes, and a thumb-aware hand pose (wrist roll/yaw turning the Dex3 thumbs away from hip/torso links). Re-check torso pushes: needs
  either an earlier detector (alert on lean rate) or an arm pose that clears the hip links at standing.
- Hands-free roll (CMA on reflex-shaped side landings), using the final guard in the loop.
- Robot side (not implemented): lowlevel mux / takeover as described above, 500 Hz publishing with CRC, rope test; validate with SONIC walking logs (false fire rate).
- Real log of a push/trip to check the capture-point threshold and the lead time (>= 0.23 s in sim).


## Tuning history (short)
Hand-guessed 4 poses -> D0 hand_ok 0/40 (every run touched the hip links with the thumbs at ~0.1-0.15 s or the floor); CMA-ES per class (backward, forward, lateral; cost = 20 x (any hand contact) + 8 x contact time + impact terms (head/torso acceleration, torso/pelvis/arm force) + hand speed + torque saturation + wrong end pose),
then diagonal classes, then two rounds of joint CMA-ES (f+fl, then s+fl in the context of the rest). Intermediate specs on pelvis D0/D1 hand_ok: first embedded (f,b,s tuned) 29/29; + bl 30/32 with lower impact; + joint f+fl 31/32; + joint s+fl (final) 35/38 (all 40 runs <= 0.05 s).
The final choice kept impact reduction and hand clearance together; the version with all CMA diagonals tuned one by one had 32/33 hand_ok but torso force median 2477 N (no better than baseline 2363 N) and was dropped.

## Files
New (all uncommitted):
- `standup/scripted/fall_guard.py` (the module; tuned poses/gains `TUNED_POSES`, `DEFAULT_CLASS_GAINS`; `DEFAULT_ROLL_STAGES`)
- `standup/runner/tests/test_fall_guard.py` (17 tests)
- `standup/scripted/night/fall/`: `REPORT.md`, harness `fg_sim.py`, `fg_eval.py`, `fg_opt.py`, `fg_joint.py`, `fg_build.py`, `emit_tuned.py`, `split_joint.py`, `mk_tables.py`, set generators `mk_*.py`, data `sets*.json`, `train*.json`, `jcrit*.json`, `base*.json`, results `final_*.json`, `final_spec.json`, optimiser outputs `opt_*.json`, `joint_*.json`, logs, roll scripts `roll_*.py`, probes (`t*.py`, `viz.py`, ...). `fg_emit.py` is stale (superseded by `emit_tuned.py`).
Not touched: `player_core.py`, `balance.py`, `gsim.py`, `hf_lib.py`, getup plans (getup_v9.npz / getup_candA9.npz play bit-identically: no code they use was changed; `test_scripted.py` passes), `night/trip/*` (read only; running its loop may create `__pycache__`).
