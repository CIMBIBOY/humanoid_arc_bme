# Test-day runbook: map + click-to-goal + WASD from the web client (no pick and place)

Everything below is PREPARED, NOT RUN ON THE ROBOT. Robot on the gantry, rope taut, 5 m clear, someone holding the vendor remote
(and `O` in the deploy terminal = hard stop). Camera must be free (stop `unitree_vision`, teleimager, the SONIC camera server).

## 0. One-time
1. `sudo jetson_clocks` (after every reboot; the web client's Resources card shows "clocks LOCKED / NOT LOCKED").
2. `cd ~/humanoid_arc_bme/deploy/slam && ./build_image.sh`  (long; adds the `g1_slam` image: ROS 2 + Livox driver + DLIO).
   Afterwards compare `config/g1_slam.launch.py` and `config/dlio_g1.yaml` with the stock files named in their headers.
3. Measure and put into `config/autonomy.yaml`: camera mount + pitch, `pelvis_height_m`, lidar mount + tilt (also in
   `config/dlio_g1.yaml` as the DLIO extrinsics). Until then every geometric number is a placeholder.

## 1. Sensors (stand still ~3 s after DLIO starts)
- Terminal A: `./run_slam.sh` (Livox driver + DLIO).  Terminal B: `./run_slam.sh check` -> `/livox/lidar`, `/livox/imu`, `/dlio/odom_node/odom` all show a rate.
- If `/livox/lidar` is silent: the lidar must send to this Jetson (192.168.123.164, ports 56301/56401 in `config/MID360_config.json`).

## 2. SONIC deploy (as before; planner mode)
- `cd ~/GR00T-WholeBodyControl/gear_sonic_deploy && bash deploy.sh --input-type zmq_manager real` -> `Y`. `O` here = hard stop.
- The runtime sends the planner messages on tcp://127.0.0.1:5556 (the VLA client must NOT be running: same port).

## 3. Runtime + web client (inside the container, host network)
```
./run_runtime.sh                       # shell with ROS 2 + the repo venv
cd /work && .venv/bin/python -m humanoid_arc_bme.onboard.runtime serve --io unitree --iface enP8p1s0 \
    --camera none --groot --autonomy config/autonomy.yaml --limits g1_limits_firstwalk.yaml --bind tailscale
```
Open the printed URL from your PC over Tailscale (`http://<robot-tailscale-ip>:8080/#token=...`). The token is printed once.
(`--bind tailscale` binds only the Tailscale address; without it the UI is loopback-only: `ssh -L 8080:127.0.0.1:8080 unitree@$ROBOT_HOST`.)

## 4. Order of tests in the client (stop at the first surprise)
1. Observe only, DISARMED: Resources card (clocks locked, temps), Map card (pose appears, voxels accumulate), `fixes` > 0.
2. Obstacle guard: leave `obstacle.source: none` first (reverse blocked, forward capped). Then set `source: lidar` +
   `lidar.enabled: true`, restart, and on the gantry check that the guard slows/stops for a hand in front (status line in the Map card).
3. ARM (typed code), controller `groot`, **Joystick**: W/S/A/D/Q/E move only while held. **R / Space / Esc = STOP.** Release = zero.
4. Waypoints mode: click a goal on the map -> Send goal -> hold **HOLD TO RUN** or the **G** key. Release = stop. Cancel goal removes the path.
5. Deadman over Tailscale: note the link jitter in the plots; if the robot disarms on jitter, tell me the numbers before changing any timeout.

## Known gaps (do not skip)
- DLIO / Livox are written from memory of upstream and unbuilt. The map is advisory; the safety stage is the obstacle stage.
- Odometry is relative to where DLIO started; a goal is in that odom frame. A restart of DLIO moves the origin (clear map, re-send goals).
- YOLO: `detector.enabled: false` until weights exist (`~/g1_models/yolo11n-seg.onnx`). Needs an export (Ultralytics, AGPL-3.0).
- S1 limits are first-walk placeholders (`validated_on_robot: false`). Battery topic unknown.
