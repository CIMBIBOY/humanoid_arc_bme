# getup_front_f2 status (2026-12-14 15:00) : NOT ROBOT-READY
1. Changed from f1: the roll is a new slow segmental waist-yaw roll over the RIGHT side (build_front_f2.py, variant a, 30.5 s incl. 2 s supine hold); then getup_back_i2 rows unchanged (asserted in the builder).
2. Roll mechanism: both arms to T on the floor, right (bottom) arm spun and swept overhead, left knee push + waist yaw to -2.55 turns pelvis+legs to supine (top leg thrown back), legs spread as base, waist unwinds so the torso rolls over the right shoulder, arms come down through the air.
3. Isaac (ig_sim.py, --extra-colliders 1, randomised seeds 1-5, plane and house; runs ig_runs/f2a_{plane,house}, f2b_{plane,house}): roll reached supine 10/10 (|roll| >= 179 deg and tilt from prone >= 179 deg through the whole 2 s hold); full plan stood 10/10.
4. Trunk roll vs time (plane seed 1, t from RAMP start, deg): 2 s -1, 10 s 0, 12 s -22, 14 s -87, 16 s -130, 18 s -157, 20 s -169, 22 s 174, 24 s to 32 s 180.
5. Roll limits MET in 10/10: hand speed vs torso 1.07-1.57 m/s (limit 2), hand-trunk force 0, hand-self force 0.
6. Roll limits VIOLATED: wrist/arm torque ratio 0.71-1.48 (limit 0.8) in 9/10; Dex3 floor force 243 N and 186 N (limit 140) in 2/10, others 64-128 N; hand under the trunk in 4/10 (clearance to -0.047 m, up to 0.5 s); contact onset 1.03 m/s in 1/10 (others <= 0.78).
7. Unverified: variant b (F2V=b; right shoulder roll -1.85 at T and -0.5 overhead) was written but never built or run. The time of each violation inside the roll was only located for house seed 1 (right arm spin at T, plan 3-5 s).
8. Unverified: nothing was run on a robot; no seeds beyond 1-5; no off-nominal start (arm under the body, on a slope, near a wall).
9. The runner has NO mid-plan posture gate: tilt_lim cannot tell prone from supine, so a failed roll would go on into the sit-up. No runner change was made.
10. The sit-up/tuck rows are i2's: Dex3 floor force up to 613 N, wrist 590 N, hand speed 6.7 m/s, torque ratio 1.79 (known, separate issue).
11. Fix 1: test variant b (`F2V=b python build_front_f2.py --force`, it re-pins the layout sha), compare torque ratio and Dex3 force in the roll per seed.
12. Fix 2: find the tick of the hand-under-trunk and torque-ratio peaks (ticks npz: hclr, tau; an2.py in the session scratchpad f2/) and move that keyframe; suspects are the left T arm during the waist unwind (plan 17-22 s) and the right arm coming down (22-26 s).
13. Fix 3: add an opt-in, default-off supine gate at the end of the roll rows in getup_scripted.py (gravity along body x <= -0.9, fault-stop otherwise) with a test.
14. Check: `cd standup/runner && python3 getup_scripted.py --traj ../scripted/traj/getup_front_f2.npz check --layout layout_scripted_g1_front_f2.yaml`
