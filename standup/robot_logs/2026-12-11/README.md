# Robot get-up runs, 2026-12-11/12 (G1, old hands, frame)

Runner: `standup/runner/getup_scripted.py`. Layouts: plan v9 with motor limit 90 C, and plan candA9 (pinned to its sha256, 90 C);
both plans and layouts were removed in the 2026-12 cleanup (shipped now: getup_back_i2w, getup_front_f3w). Logs: runner `.npz` (q, dq, tau, quat, q_cmd, kp/kd, temp, ...).

| log | plan | result |
|---|---|---|
| getup_run_20261211_215646 | v9, 75 C limit | damped at 5.5 s: motor_temp (shoulder pitch 75 C) |
| getup_run_20261211_220315 | v9, 90 C | STOOD (0.758 m, 2.5 deg), no hand-over |
| getup_run_20261211_234218 | v9, 90 C | STOOD (0.758 m, 1.7 deg), no hand-over |
| getup_run_20261211_235553 | candA (hands-free sit-up, tuck, floor squat, v9 rise) | sat up and reached the floor squat; fell to the side in the lift (13.6 s) |
| getup_run_20261212_000639 | candA7 (slower sit-up, lateral balancer reference 0) | same side fall in the lift |
| getup_run_20261212_001958 | **candA9** = candA7 + leg-length roll term (k_roll 1.5, k_roll_d 0.2) | **STOOD** (0.755 m, 0.2 deg), max roll in the lift 1.8 deg, no hand-over |
| getup_run_20261212_002210 | candA9 + SONIC gate | fell in the lift: load on the left leg from lift-off (left hip 85 Nm), forward/side fall; `sonic_20261212_002210.log` |
| getup_run_20261212_002637 | **candA9 + SONIC gate** | **STOOD, SONIC took over** 40 ms after the gate, tilt 1.2 deg for 10 s after release, exit 0; `sonic_switch_ok.log`, `getup_status.json` |

Side-fall mechanism (runs 235553, 000639): in the lift from the floor squat the more loaded leg sags under PD
(left hip 0.35 rad behind at 69 Nm), the other leg unloads and the pelvis tips onto the loaded side; ankle roll has
no authority in a deep squat. Fix: leg-length roll term in `scripted/balance.py` (opt-in plan keys `k_roll`,
`k_roll_d`; plans without them, e.g. v9, play bit-identically: `runner/tests/test_roll_term.py`).
Open: run 002210 shows a load imbalance before lift-off that the roll term cannot see (pelvis shifted, not tilted).
Sim (calibrated M1, Player): candA9 stands ~25-40 % (lift from the floor squat is the weak step); hands: floor
contact mean ~0.2-1 s, thumb against knee/hip up to ~3.5 s.
