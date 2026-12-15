# getup_back_i2s - safe back get-up, normal (non-Dex3) hands. Isaac only. NOT for Dex3: in Isaac the sit-up puts 300-400 N on the palms.
sha256 `31b4bf797b0a941779c8f358264c568b32b14a581efbc96c3c3c1aece331f855` (traj/getup_back_i2s.npz; layout runner/layout_scripted_g1_back_i2s.yaml pins it; `check` OK).
Edit (make_i2s.py): i2 + shoulder roll OUTWARD (left +, right -) only: +0.25 rad tuck (2.3-4.3 s), +0.40 rad rise (10.6-17.4 s), 5th-order min-jerk ramps 0.6 s in and out (tuck), 0.8 s in and 1.2 s out (rise), back to i2 by 17.4 s. Only q_ref cols 16 and 23 differ; legs, waist, gains, timing identical.
| | i2 | i2s |
|---|---|---|
| reftest --plan hand-hip min (joint space) | 19.3 mm (tuck, 2.76 s) | **42.3 mm** (stand pose, = i2's, unchanged); tuck min 55.0, rise 42.4 |
| reftest --plan hand-hand min | 56.2 mm | 56.2 mm (unchanged) |
| reftest hand vs torso/legs/arm (tuck) | -6.0 mm | +11.4 mm |
| reftest verdict | PASS | PASS (0 contact ticks) |
| real 12-14 log + edit (counterfactual) hand-hip: tuck 2.2-4.3 s / rise 11-17 s | -3.5 / 4.2 mm | 26 / 65 mm (rise to 16.8 s; 25 mm at the stand, same as i2) |
| Isaac stood, house floor + plane, seeds 1-5, extra colliders | 10/10 | 10/10 (no precheck refusals) |
| Isaac hand-body, hand-hand force | 0 | 0 |
| Isaac max hand-floor force per run (sit-up) | 377-621 N | identical (+0..2 N) |
| Isaac tuck-phase hand-floor force | 212-621 N | same, but higher by 11-50 N in 4/10 runs (plane seeds 2-4, scene seed 3; far below the sit-up peak) |
| Isaac max shoulder pitch torque | 22.2-24.9 Nm | 22.2-24.9 Nm (max diff +0.1 Nm, noise) |
Runner tests: 373 passed, 10 skipped, 6 FAILED (test_topology x4, test_v3_deploy x2): they trip over a foreign deploy process (pid 3759488, --zmq-port 32817) running on this host, unrelated to the plan; not rerun without it.
Rejected variant (kept for the record): tuck ramp at 1.3 s raised hand-floor force up to 1170 N and wrist yaw torque to 16 Nm; the 2.3 s start avoids the floor impacts at 0.5 and 1.5-2.5 s.
Open: the real log shows a one-tick transient at plan 1.8 s (hand-hip 3.4 mm, leg swing; plan-space is 78 mm there). This edit does not touch it (any arm change before 2.5 s alters the floor impact). Also 2.2-2.5 s stays ~26 mm in the log counterfactual. Real clearance is a counterfactual (log + edit), not measured.
Robot, from ~/humanoid_arc_bme/standup/runner on the Jetson:
`~/humanoid_arc_bme/.venv/bin/python getup_scripted.py --traj ../scripted/traj/getup_back_i2s.npz dry-run --layout layout_scripted_g1_back_i2s.yaml --iface enP8p1s0`
then the same with `run ... --allow-lowcmd` instead of `dry-run`.
Files: copy traj/getup_back_i2s.npz and runner/layout_scripted_g1_back_i2s.yaml. Isaac runs: ig_runs/fb_i2_{plane,scene}, fb2_i2s_{plane,scene}; compare with final_back/bk_cmp.py.
## VERDICT: FINAL against the stated criteria (plan >= 40 mm hand-hip/hand-hand, 10/10 stood, force 0 / no worse peaks, same torque). NOT yet shown on the real robot; the real-log transient at 1.8 s is unfixed, watch the first run.
