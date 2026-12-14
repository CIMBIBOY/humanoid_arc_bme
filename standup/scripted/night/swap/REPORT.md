# Get-up -> SONIC swap smoothing, Isaac, 2026-12-14 (recommendation: keep i2 + SONIC_STANDING_START_RAMP_S=0.5; nothing here beats it)
Harness: swap_loop.py (copy of pipeline_loop, get-up only, real deploy, 10 s stand) + run_swap.sh + swap_metrics.py (first 3 s after the gate) + summarize_swap.py. Isaac reproduces the robot swap (i2 @0.5: pitch-gyro peak 1.5-2.6 vs robot 1.32 rad/s; knee sag 0.67->0.83 vs 0.837).
Cause: SONIC's INIT ramp holds the pose at its own gains (legs kp 99 vs 198, arms 14 vs 43, waist 28 vs 114) with no balancer, so gravity sags knees/ankles, then the policy moves to its idle stance. i2's end pose is already within 0.05 rad of SONIC default.
| variant (house floor, seeds) | stood | swap_ok | pitch p2p deg | pitch-gyro peak | roll-gyro peak |
| i2 @0.5, colliders, 10 seeds | 10/10 | 10/10 | 9.3 (max 14.5) | 2.05 (max 3.40) | 1.28 |
| i2 @0.5, 4 seeds, same seeds as below | 4/4 | 4/4 | 8.4 | 1.93 | 1.39 |
| i2 @1.0 / 1.5 / 2.0 s ramp, 4 seeds each | 12/12 | 0/12 (fall, tilt 90-110) | - | - | - |
| i3 / i3c (gains blended to SONIC, 2.5/4 s) | 0/4 first try (falls 'down' in the segment; waist/ankle cannot hold the torso at SONIC kp) | - | - | - | - |
| i3b (pose -> default, load-preserving, gains kept), 4 seeds | 4/4 | 4/4 | 8.7 | 1.46 | 1.40 (inside the noise) |
| i4a (lean trim e_ref -0.02 m, gate pitch -1.5), 10 seeds | 10/10 | 10/10 | 11.9 (max 16.2) | 2.34 (max 4.74) | 1.21 |
| i4b (e_ref -0.04 m) | falls in the get-up (3/4 first attempts 'down') | | | | |
Run-to-run noise (same plan, same seed) is about +-0.5 rad/s, so none of i3b/i4a is a clear gain. Load 70-110 during all runs (shared machine), rt factor 1.0. Floor: house scene only (colliders on for the 10-seed runs: min link z -0.012 over all phases, +0.036 while standing); the --plane option exists but its runs were stopped before finishing.
Files: traj/getup_back_{i3,i3b,i3c,i4a,i4b}.npz and runner/layout_scripted_g1_back_{i3,i3b,i3c,i4a,i4b}.yaml (sha pinned, `getup_scripted.py check` passes). shas: i3 8e8cfe9d..., i3b b96f9564..., i3c 5ed520a5..., i4a c2c77958..., i4b 9d6fe098....
Runner tests: 369 passed, 6 failed (test_topology wait_for_deploy x4, test_v3_deploy wait_for_fake_deploy x2): they find another agent's running deploy (zmq port mismatch); no runner code changed.
