# ARM_LEG (2026-12-14, Isaac only, runs ig_runs/al_*; scratch geometry in scratchpad/al/)
- Closest same-side pairs, REAL logs 8.5-11 s (hull, joint space, measured q): shoulder_yaw(upper arm)|hip_yaw (thigh) -10..-5 mm and |knee -11..-4 mm (t 8.5-8.9), elbow|hip_yaw -2..+8 mm (t 10.0-10.3, the stall moment). Same in the GOOD runs (-9..-3 mm), so overlap/near-contact does NOT discriminate fell from good (hull slack included).
- Plan i2t at the stall (rows 490-510): arm-leg clearance 94-97 mm; whole rows 420-620 min 24 mm (row 420, shoulder_yaw|hip_yaw). The plan alone does not predict the real contact: the real measured posture is much closer than the plan.
- Reproduction with --arm-leg-collide 1 (plane + scene, 6 seeds, i2t): NO. 12/12 stood, 0 arm_leg contact events, lift hip-pitch tau 22-25 Nm (real 76-80), hip err <= 0.19, arm roll err <= 0.09. The old filter hid nothing in sim.
- i2v = i2t + arms only (make_i2v.py): roll outward +0.20 (L+, R-), shoulder pitch forward -0.25, min-jerk 0.6 s in (8.2-8.8 s) / 0.8 s out (11.2-12.0 s). Legs/waist/timing untouched.
| 6 seeds | i2t | i2v |
|---|---|---|
| plane, arm-leg ON | 6/6, 0 arm_leg ev | 6/6, 0 arm_leg ev, hip tau 25-29 Nm |
| scene, arm-leg ON | 6/6, 0 | 6/6, 0 |
| plane, arm-leg OFF | (earlier runs 6/6) | 6/6 |
| plan arm-leg min rows 440-560 | 27 mm | 69 mm (rows 420-620: 24 -> 37 mm at row 420, the ramp start) |
- reftest --plan i2v: PASS (hand-hip min 42.3 mm, hand-hand 152 mm). hand-body force 0 (hand_self/hand_other 0 in all runs). `getup_scripted.py check` OK.
- Files: scripted/traj/getup_back_i2v.npz fb15356675c4b655b7c725a06c9fe4fc3754230f1662c551ec35b2fe1d329c5a ; runner/layout_scripted_g1_back_i2v.yaml 1d77f9a3bb61647a8321eac46d344390a2b9bd7ce8ef28940b0bfbadce7e24e1 ; tools: final_back/{make_i2v,al_geom,al_sum}.py, colliders.py/ig_sim.py (+--arm-leg-collide, default off). Jetson: plan + layout only.
- VERDICT: the arm-leg jam is NOT reproduced and the plan is not geometrically at fault (94 mm at the stall). i2v adds margin (69 mm) and is safe in sim, but it is a guess about a contact that Isaac cannot show; do not claim it fixes the fall. The real posture differs from the plan (arms/legs closer), so the cause may be the real arm/leg tracking, not plan geometry. Try with spotter.
