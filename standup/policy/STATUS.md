# Get-up policy: running status (overnight 2026-12-11)

## 01:10
- Env built (Isaac Lab 3.0, PhysX): `standup/` (env_cfg.py, mdp.py, robot_params.py, agent_cfg.py). 29 body joints in
  hardware order, SONIC kp/kd, URDF effort limits, DC-motor torque-speed curve, deploy armature, self-collisions ON,
  Dex3 fingers passive (soft PD to open). 50 Hz policy / 200 Hz physics. Upward assist force on the torso faded by a
  curriculum (HoST style).
- Smoke test (16 envs): supine start correct (gravity in body frame (-1,0,0), pelvis rests at 0.059 m; MuJoCo copy
  0.062 m). Rendered and looked at: frames/smoke/combo.png.
- Benchmark 4096 envs, random actions: 54k env-steps/s.
- MEASURED: SONIC default joint angles with soles flat give pelvis height 0.757 m (MuJoCo FK), NOT 0.78-0.80. The
  policy targets the default angles (0.755 m), because that is what SONIC's INIT ramps to.
- MuJoCo sim-to-sim harness ready (mj_sim.py; all meshes collidable, PD + motor limits re-implemented on CPU).
- Waiting: guard core budget is fully used by another agent's job (hf_stock_knee, 8 cores), my training job queued.

## 01:36
- Training run r1 started (4096 envs, supine only, assist 0.6 -> faded by curriculum, up to 8000 iterations, 2 cores,
  guard timeout 07:25). Needed a retry launcher (run_kit_retry.sh) because 8-core hand-over jobs kept taking the whole
  guard core budget. Deadline now 10:00 (coordinator).
- ONNX will be copied to onnx/standup.onnx as soon as a policy stands up without assist in MuJoCo/Isaac; not yet.

## 01:55
- r1 at iteration ~450 (2.2 s/iteration, ~1600 iterations/hour). With assist 0.6 it first learned a sit-up + KNEELING
  local optimum (MuJoCo frames frames/r1_i200/sheet.png, looked at). By iteration 400 it starts reaching standing height
  (curriculum success EMA 0.13); assist not reduced yet (needs EMA > 0.75).
- Joint-limit comparison with SONIC's model: JOINT_LIMITS.md (ranges identical; safety yaml waist is tighter; hip roll
  88 Nm here vs 139 Nm in SONIC = conservative).
- Staged for a possible r2: convex height reward, feet-support reward, knee-on-floor-while-upright penalty, entropy 0.01.

## 02:40
- r1 (1188 iterations) stands up in Isaac 200/200 without assist, BUT by an acrobatic kip-up (legs over the head,
  lands on its feet at 0.8 s, torque saturated, contact peaks ~1-3 kN). Looked at the frames
  (frames/isaac_r1_i1188/sheet.png). It fails 0/3 in MuJoCo. NOT usable; not exported to onnx/.
- r2 started: same env plus terminations on violent motion (pelvis spin > 5 rad/s, any contact > 1500 N), action
  EMA 0.4 (was 0.6), stronger torque-saturation / joint-speed / impact penalties, convex height reward, feet-support
  reward, entropy 0.01; fresh start with assist 0.6.
- Isaac eval note: one eval hung at Kit start after a guard load-pause (killed, rerun fine).

## 03:15  PROVISIONAL ONNX EXPORTED: onnx/standup.onnx (+ standup.pt, standup_meta.json)
- Source: r2 iteration 693. Interface final (see README / standup_meta.json); ONNX == TorchScript (max err 1e-6).
  NOTE: action EMA is now 0.4 (r2 onward; README updated).
- Isaac (assist off, DR + obs noise, N=200 supine, 10 s): 200/200 end standing (pelvis > 0.70 m, median 0.753 m),
  motion = arms push behind, sit up, squat, stand at ~1.2 s (frames/isaac_r2_i693/sheet.png, looked at). Only 4/200
  pass the full strict rule (86/200 have legs within 0.15 rad of SONIC's default; torque peaks reach the limits).
- MuJoCo sim-to-sim: 0/4. Found and fixed a harness bug (robot self-contacts chattering), interface verified by
  kinematic replay (85 % direction agreement); the remaining failure is a dynamics gap => NOT robust, do not use on
  the robot.
- r2b running: resumed from r2 iter 693 with wider randomisation (friction 0.3-1.5, kp/kd +-20 %, mass -1..+3 kg)
  and a stronger final-pose reward. Guard memory now 15 GB per job (coordinator request).

## 03:35
- ROOT CAUSE of the sim-to-sim failures found: the G1 USD's default physics variant ("SimplifiedPhysX") has no
  collision on thighs, upper arms, elbows, forearms, waist and ankle-pitch links; r1/r2/r2b learned with limbs that
  pass through the floor. Switched the env to the full "PhysX" variant (44 links with collision). Smoke test: stable,
  58k env-steps/s at 4096 envs.
- r2b (wider randomisation, 396 iterations on the simplified collision): still 0/6 in MuJoCo. Stopped.
- r3 started 03:34: resumed from r2b, full collision, assist 0.2 fading, entropy 0.005, 15 GB guard memory.
- onnx/standup.onnx is still the PROVISIONAL r2 export (not robust). Will be replaced when r3 passes MuJoCo.

## 04:10
- r3/r4 (fine-tune of the old policy on full collision) collapsed to sitting with straight legs; killed. r5 = fresh
  training on full collision since 03:56 (assist 0.6 fading, 15 GB, 2 cores, ~3.1 s/iteration).
- Noticed the separate scripted get-up agent (standup_overnight/scripted/) is doing the keyframe route; I stopped my
  own keyframe attempt to avoid duplicate work and stay on RL. Took their MuJoCo friction finding into mj_sim.py.
- onnx/standup.onnx still = provisional r2 (not robust, trained without thigh/arm collision).

## 04:25
- r5 (full collision): Isaac success 93 % at assist 0.4 (iteration 495). In MuJoCo it now gets UP to standing in
  ~1 s in 4/4 runs (first time anything transferred), but falls over after ~2 s. Letting assist fade to 0, then
  Isaac eval + MuJoCo eval + frames.

## 04:55
- Interface proven exact: Isaac's recorded observations vs mj_sim.py rebuilt from the same states agree to 1e-7 on every
  term; action->target path agrees to 3e-7 (obs_dump.py, obs_compare.py). PD-only standing falls in BOTH sims the same
  way. Remaining MuJoCo failure = the policy's get-up is ballistic (jumps to 0.6 m in 0.8 s, torques saturated), which
  depends on the contact model.
- r6 (r5 + latency/CoM/armature/push randomisation): still 0/6 in MuJoCo. r7 now (from r6): strong penalties on base
  speed (>0.5 m/s, >1.5 rad/s), joint speed (>4 rad/s), torque saturation; assist 0.3 fading -> slower get-up.
- onnx/standup.onnx = provisional r5 iteration 891 (full collision; Isaac ok; MuJoCo 0/6). Not for the robot.

## 05:15  FIRST SIM-TO-SIM TRANSFER
- r7 (quasi-static penalties): MuJoCo 6/6 stand up (~1 s) and stay standing 10 s, recovers from a fall. Isaac ~95 %.
  Remaining defect: final stance twisted (right hip yaw -2.4 rad, arms bent) -> strict rule 0/6. onnx/standup.onnx is
  now r7 (still PROVISIONAL for that reason).
- r8 running: + dense pose penalty while standing, from r7.

## 05:50
- r8 (pose penalty) kept the twisted hip stance; r9 (narrowed hip-yaw/waist target ranges + penalty) collapsed to lying
  still (my reward design error: penalty only while standing). r10 now: narrowed ranges + positive wide pose reward.
- onnx/standup.onnx = r7 (stands in MuJoCo 6/6 but twisted stance). Fallback if r10 fails.

## 06:25
- r10 (narrowed ranges, fine-tune) also stayed down; r11 = from scratch with narrowed ranges, stage 1, 400 iterations,
  not standing yet (r5 stood by ~400). Will judge at ~700.
- The scripted route (standup_overnight/scripted/, other agent) is at 85/100 randomised MuJoCo + runner 18/20: that is
  the practical first deliverable. The RL policy here is the second route; onnx/standup.onnx (r7) stays PROVISIONAL.
- r7 N=20 MuJoCo eval queued in the guard (cores full).

## 06:35  STOPPED (coordinator: free the machine for the scripted agent's Isaac run). No jobs of mine are running.
- Final numbers for onnx/standup.onnx (r7, PROVISIONAL, not for the robot): Isaac N=200 130/200 stay standing 10-14 s,
  strict 0/200; MuJoCo N=20: 20/20 reach standing, 1/20 stay 10-14 s, strict 0/20. Twisted final stance.
- See README "Status at hand-in" and experiments.md su-final.

## 08:20  new task (coordinator): final stance near SONIC default, upright pelvis
- r7 baseline (Isaac N=200, 14 s): 199/200 standing at the end, pelvis tilt ~23 deg (6 traced), leg error median 2.52 rad.
  Hand-over harness (hand-over agent): rises, falls ~2 s later; gate impossible (tilt <= 3 deg, legs <= 0.15 rad).
- r12 queued 08:17 (both Kit slots busy): from r7 weights, narrowed target ranges, positive rewards: wide pose (+3),
  pelvis level exp(-(tilt/5deg)^2) (+2), legs near default exp(-sum|leg err|/0.5) (+2), all gated on standing;
  16 s episodes with pushes; assist 0.5 fading. Harness adapter policy/getup_onnx_tl.py applies the narrowed ranges.

## 09:05
- r12 (narrowed hip yaw + positive end-pose rewards, from r7): does not get up (third time). Killed.
- r13 (r7 + positive end-pose rewards, URDF ranges, 594 it): pelvis tilt FIXED (MuJoCo median 1.0 deg vs r7 26.6;
  Isaac <2 deg over 60 s) but legs still twisted (2.54 rad) and fewer stay up in MuJoCo (10/20 vs 13/20).
  Isaac 60 s: 53/200 stay up 10-60 s. Gate 0/20 for both. onnx/standup.onnx stays r7; r13 in onnx/standup_r13.onnx.
- Hand-over harness run of r13 with --match-policy queued (su_hs_r13).

## 09:15  FINAL (no jobs of mine running)
- Hand-over harness, r13 with --match-policy, back x3: 0/3 (getup_timeout, ends lying; one guard load pause).
- onnx/standup.onnx = r7 (unchanged); onnx/standup_r13.onnx = r13 (pelvis level, legs still twisted). Neither passes
  the hand-over gate; neither is fit for the robot. The scripted get-up remains the deliverable.
