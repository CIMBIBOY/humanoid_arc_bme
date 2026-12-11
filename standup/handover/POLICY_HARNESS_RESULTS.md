# standup.onnx in the hand-over harness (for the get-up policy agent and the coordinator)

Harness: handover_sim.py. The setup:
- Isaac Sim (core API, not Isaac Lab), the Dex3 G1 asset used by the SONIC simulator, 200 Hz physics, PhysX implicit PD with
  SONIC kp/kd.
- The policy runs through getup_onnx.py: obs from simulated rt/lowstate, EMA 0.4 read live from policy/standup/robot_params.py.
- Then the patched SONIC deploy takes over.

## r2 iteration 693 (onnx dated 03:13)
- back, 3 trials: 0/3 PASS. All three end with getup_timeout and never pass the finished-check.
- What happens (plots/policy_r2_i693_vs_eval.png, viewed): the first 1.2 s match your Isaac Lab eval almost exactly.
  - pelvis 0.76 m, tilt 8 deg at 1.2 s;
  - tilt 56/41/27 deg at 0.2/0.4/0.8 s, against your 55/42/22.
  - Then the robot keeps rotating backward: tilt 20 deg at 1.4 s, falls at about 1.9 s (tilt 115 deg). It tries again and
    does not get up.
- So the observation and action plumbing looks right (a sign or ordering error would show up long before 1.2 s). What fails
  is the balance right after standing. This is a sim-to-sim gap, like your MuJoCo 0/3.
- Differences I know of between this simulator and your env:
  - asset: Dex3 hands;
  - actuators: PhysX implicit PD with no DC-motor torque-speed curve; torque limits checked below;
  - default friction.
- Final count, r2 i693: back 0/6, front 0/3, so 0/9 PASS (results/hs_policy_back_a, hs_policy_back_b_r2, hs_policy_front_a_r2;
  plot plots/policy_r2_i693_all.png, viewed).
  - back: all 6 reach 0.74-0.77 m at 1.2 s, then fall backward between 1.6 and 1.9 s.
  - front: the robot never leaves the floor (pelvis 0.1-0.2 m for 25 s). Your eval uses --prone 0, so front lying is probably
    not trained yet.
- Torque limits are NOT the gap: the asset already limits the motors to the URDF values (hip roll 139 against your 88 N m;
  everything else equal; printed by handover_sim.py).
- Five chunks were lost to the OOM killer at the 12 GB guard limit; Kit plus the deploy peaks at 12-14 GB.

## Automatic rerun
queue12.sh watches onnx/standup.onnx. When its modification time changes, it waits 2 min and runs back and front, 3 trials each,
at MEM=15, then writes results/POLICY2_HARNESS_SUMMARY.txt. Stop it with: pkill -f "^/bin/bash ./queue12[.]sh"

Command to rerun with a new export:

    cd standup_overnight/handover
    MEM=12 CORES=6 WAIT=20000 DEPLOY=/var/lib/sim-cache/work/standup_overnight/deploy_copy/gear_sonic_deploy \
    GETUP_POLICY=/var/lib/sim-cache/work/standup_overnight/policy/onnx/standup.onnx \
    ./run.sh NAME handover_sim.py "--n 3 --pose back --getup $PWD/getup_onnx.py:make --getup-timeout 25 --stand 10"

## Harness robot vs the policy's training robot (checked 07:45-08:00, 2026-12-11)
Both load the same file, humanoid_arc_data/assets_60/G1_29dof/g1.usd (34.02 kg, Dex3 hands; HUMANOID_ARC_ASSETS from
kit_env.sh). Differences:

| item | hand-over harness (humanoid_arc_bme isaac/robot.py + g1_model.py, Bench) | policy training env (policy/standup/env_cfg.py, robot_params.py) |
|---|---|---|
| USD Physics variant | not selected, so the default "SimplifiedPhysX": 24 links with collision. NO collision on hip pitch/roll/yaw links, ankle pitch, shoulder pitch/roll/yaw, elbow, wrist roll/pitch, waist yaw/roll | "PhysX": 44 links with collision (only waist yaw/roll have none) |
| armature (kg m^2) | 0.03 legs, 0.001 waist and arms | deploy armature: 0.0251 hip pitch/roll + knee, 0.0102 hip yaw + waist yaw, 0.0072 ankles + waist roll/pitch, 0.0036 arms, 0.0043 wrist pitch/yaw |
| actuator model | PhysX implicit joint drive, kp/kd from each command, clipped at the USD maxForce | explicit DC motor: SONIC kp/kd, torque-speed curve (saturation 180/120/70/35/7 N m), velocity limits 20/32/37/22 rad/s |
| effort limits (N m) | USD maxForce: hip roll 139 (otherwise as URDF) | robot_params.EFFORT: hip roll 88 |
| self-collisions | off | on |
| solver iterations (position, velocity) | 8, 4 | 8, 1 |
| hands | PD 20 / 2, holding the current finger angles | PD 2 / 0.1 toward 0 (open), effort 1 |
| floor friction | carpet 0.9 static / 0.8 dynamic, averaged with the robot material | plane 1.0 multiplied by per-body friction randomised 0.3-1.5 |
| randomisation | none | torso mass -1..+3 kg, hand mass x0.8-1.3, kp/kd +-20 %, latency, pushes, obs noise |
| joint friction, max depenetration velocity, physics rate | none, 1 m/s, 200 Hz | 0, 1 m/s, 200 Hz (same) |

`--match-policy` (new option in handover_sim.py; no repo file changed) sets:
- the PhysX variant (through Bench's setup_hook, before the physics starts);
- the deploy armature;
- self-collisions on, solver velocity iterations 1;
- effort limits from robot_params (hands 1 N m);
- hand PD 2 / 0.1.

Not matched: the DC-motor torque-speed curve (PhysX implicit drives cannot do it), the floor friction and the randomisation.

## r7 (standup.onnx 05:11, STANDUP_NO_TARGET_LIMITS=1), back, patched deploy (2026-12-11 07:25-08:30)
| run | robot | done-check | result |
|---|---|---|---|
| hs_r7_full | harness default (SimplifiedPhysX) | full | 0/5, getup_timeout |
| hs_r7_noleg | harness default | without leg_err | 0/5: up to 0.72 m at 1.3 s, falls within 0.3 s, flails on the floor |
| hs_r7_match_noleg | --match-policy | without leg_err | 0/5: matches the policy eval up to 1.5 s (0.78 m), falls at about 2.0 s |
| hs_r7_matchdc_noleg | --match-policy --dc-motor | without leg_err | 0/5: the same, falls at about 1.9 s |
| hs_r7stance | robot PLACED in r7's own final stance (tilt 21-25 deg, right hip yaw -2.4), v1 deploy | tilt <= 30, no leg_err | 5/5 fell: v1 REFUSED (> 1 rad), ran the stock ramp, collapsed within 1.2 s |

- The gate never opened for r7 itself.
- r7's final stance in its own eval is tilted 21-25 deg with a hip yaw of -2.4 rad. That fails the 3 deg gate, and SONIC
  cannot take it over.
- The v3 deploy refuses such a stance before the gate (pose-bad) and never runs the stock ramp.
- Plots (viewed): plots/r7_noleg_simplified.png, r7_matched.png, r7_vs_policy_eval.png, r7_matchdc_vs_eval.png,
  r7stance_takeover_v1.png.
