# Robot get-up run, 2026-12-14 (G1, frame)

Plan getup_back_i2 (sha256 255bf0e2…, its layout removed in the 2026-12 cleanup, Isaac-tuned from candA9/v1 + standing-lean fix), SONIC release policy, gate /tmp/sonic_gate, SONIC_STANDING_START_RAMP_S=0.5.

| run | result |
|---|---|
| getup_run_20261214_195728 | STOOD first try, SONIC took over (gate 20.48 s, SONIC lowcmd from 20.50 s), FINISHED, no fault; operator stopped both afterwards |

- Start: propped up, tilt 76 deg / pelvis 0.091 m (12-11 runs: ~91 deg / 0.064 m).
- Sit-up IMU |acc| peak 21.5 m/s2 (12-11: 18.6-19.7). Hip pitch |tau| L/R 48/54 Nm (symmetric; no 002210-type jackknife).
- Upright at 18.5 s. Stand before the swap: roll p2p 0.5 deg (12-11 candA9: 10 deg "dancing").
- Swap: still at the gate (gyro 0.02 rad/s). Pitch +2.1 -> -1.2 -> +6.0 (0.75 s) -> +1.5 deg settled; pitch-gyro peak 1.32 rad/s (12-11 002637: 0.55). Same pose jump in both runs (knees -0.5 rad, shoulder yaw +-0.55, elbows +0.45, L hip pitch +0.35) done by SONIC's 0.5 s INIT ramp -> visible shake. SONIC binary/policy unchanged since 12-11.
- Files: runner log .npz, sonic.log (deploy console), getup_status.json.

## Evening runs (22:49-23:59)
getup_run_20261214_224916 (i2s), 225516 (i2t, stood + swap), 230217 and 230719 (i2t, fell forward), 235918 (i2w, stood).
sonic_20261214_224916.log belongs to the 22:49 run (the 22:55 run's SONIC log was overwritten on the Jetson).
Analysis and the version conclusion: ../2026-12-15/README.md.
