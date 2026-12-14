# getup_front_f3 (face down, normal hands) 2026-12-14 15:20. VERDICT: READY (normal hands only), with the caveats below
Plan: Fable's f2 roll, reworked (build_front_f3.py), 34 s incl. >=2 s still supine hold, then getup_back_i2 rows UNCHANGED (asserted). Isaac only, colliders on.
Changes vs f2: variant b (right shoulder roll -1.85 at T: no cone sweep, Dex3 243 N -> <=112 N); right shoulder pitch -2.7 not -3.05 (was ON the -3.089 joint stop: 1.42 torque spike);
spin 4 s not 2 s; wrist pitch bias (L +0.2, R -0.13/-0.2/-0.3 = where the floor holds the hand; a 0 command loaded wrists 2-3 Nm); waist unwind +1.5 s (left hand landing 1.01 -> 0.81 m/s).
Opt-in supine gate (runner/getup_scripted.py, layout scripted.supine_gate: true, default off): aborts if body-x-up < 0.9 in the 25 rows from the last roll row; test runner/tests/test_supine_gate.py (4 pass; 148 other runner tests pass).
Trunk roll vs plan time, plane seed 1 (deg): 0-10 s 0 | 12 s -21 | 14 s -85 | 16 s -110 | 18 s -158 | 20 s -169 | 22 s -179 | 24 s +176 | 26-34 s -180 (supine, 6/6 runs |roll|>=165 from 18 s, 177-180 from 24 s)
Stood 6/6 (3 seeds x plane + house, all randomised friction/mass/PD, gate on; z 0.755-0.758, tilt <=2.1). Roll was also supine in 14/14 other roll-only runs during tuning.
| limit (roll phase, max of 6 runs) | limit | measured | |
| hand speed vs torso | 2 m/s | 1.08 | ok |
| Dex3 floor force | 140 N | 112 | ok |
| hand-body / hand-self force | 20 N | 0 | ok |
| wrist/arm torque ratio | 0.8 | 0.65 | ok |
| contact onset speed | 1 m/s | 0.81 | ok |
| hand under trunk (hclr) | >=0 | -0.048 m in seeds 3, ONLY plan t 0-0.5 s | start-pose artefact: harness spawns an arm under the torso; plan pulls it out by 0.6 s; none later |
Wrist floor force (not a limit): <=70 N. Sit-up / tuck (i2 rows, unchanged): hand speed 6.9 / 5.0 m/s, Dex3 floor 737 / 507 N, wrist floor 714 N (tuck), torque ratio 0.99 / 1.54, onset 1.4 / 1.9 m/s.
These hand loads are i2's; i2 stood on the real robot with normal hands, but the front test must expect them. Not tested: slope, wall nearby, arm trapped under the body at start, real friction.
Files (sha256):
 638ae837d2fe135b22957500b021d837e479abd55df677f342f69bfbd76d49dc  standup/scripted/traj/getup_front_f3.npz
 9991cd1e75ee6b27613dc52d26cea214579cfda231ce510aead09379732b163c  standup/runner/layout_scripted_g1_front_f3.yaml (pins the npz)
 93c185c626ba8ae80a6835b6c471b9809b12601d806c1901eea62b8105aed3f8  standup/runner/getup_scripted.py (gate added; untouched otherwise)
 1db229b7a97129283dd0e306669c3b6333919d7876c0c5cfaee993836cbb55bf  standup/runner/tests/test_supine_gate.py
 578f90776fe90b47ebe551f781e664714d0b35cce866aa2443a38fe276103bd7  standup/scripted/night/final_front/build_front_f3.py (also rl.py, lims.py, hf.py, make_clip.py, run1.sh)
 57eae759962545af921a1a6ce0cbabdecfcfad1a7c52941ef473153e287365a0  standup/scripted/night/viz/clips_front/front_f3_plane.npz
 97fc8ca436aba53e5c0e494d2d8592f88fb58468ffa43e19ec824b02c9330e1c  standup/scripted/night/viz/clips_front/front_f3_scene.npz
Runs: /media/satiadmin/data0/humanoid_arc_data/ig_runs/ff3g_{plane,house} (final, gate on), ff3v_* (same plan, gate off).
The robot needs getup_scripted.py with the gate on the Jetson (copy it; the layout key is ignored by the old runner, so without it the plan runs ungated).
Robot dry-run, from ~/humanoid_arc_bme/standup/runner on the Jetson:
 ~/humanoid_arc_bme/.venv/bin/python getup_scripted.py --traj ../scripted/traj/getup_front_f3.npz dry-run --layout layout_scripted_g1_front_f3.yaml --iface enP8p1s0
Local check passes: cd standup/runner && python getup_scripted.py --traj ../scripted/traj/getup_front_f3.npz check --layout layout_scripted_g1_front_f3.yaml
