# Joint limits: get-up policy vs SONIC's model (checked 2026-12-11 01:50)

Compared: SONIC training URDF (gear_sonic/data/assets/robot_description/urdf/g1/main.urdf) and SONIC's Isaac actuator
config (gear_sonic/envs/manager_env/robots/g1.py), the MuJoCo model used for sim-to-sim (motionbricks
g1_29dof_with_hand.xml), and robot_tree/config/g1_limits_today.yaml (today's safety layer).

* **Position ranges:** identical in SONIC URDF, MJCF and the policy env (all 29 joints), and in the safety yaml EXCEPT
  the waist: yaml waist yaw +-0.524 (URDF +-2.618), waist roll/pitch +-0.262 (URDF +-0.520). If the get-up runs
  through that safety layer, the waist commands are clipped tighter than in training. (Isaac USD ranges: see the eval
  log; the env clamps targets to the USD limits minus 0.02 rad.)
* **Torque:** identical except hip roll (and SONIC's Isaac config also hip pitch): SONIC uses 139 Nm, the policy env
  88 Nm (the MJCF value). The policy is trained with LESS hip torque than the robot has: conservative.
* **Velocity:** SONIC: hip pitch/roll/knee 20, hip yaw/waist yaw 32, ankle/waist roll+pitch/arms 37, wrist pitch/yaw 22
  rad/s; the policy env uses the same numbers (as the DC-motor speed limit).
* **kp/kd/armature:** identical formulas (10 Hz natural frequency, damping ratio 2; ankles and waist roll/pitch doubled).
