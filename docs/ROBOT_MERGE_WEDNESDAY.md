# What the robot agent can merge for Wednesday (take the pieces one at a time)

Nothing here has run on the robot. The robot's tree has newer local fixes: merge by hand, never overwrite a robot file.

## 1. Low-object obstacle guard: `onboard/nav/footprint_guard.py`
Tests: `tests/onboard/test_footprint_guard.py`.
Needs from this repo: `onboard/sensors/self_model.py` (and `skills/door_frames.py`, which its waist correction uses),
`onboard/manipulation/kinematics.py`, `onboard/pipeline/perception/ground.py` and `sensing.py`, `LEFT_LEG_JOINTS` / `RIGHT_LEG_JOINTS`
in `onboard/g1_layout.py`, `robots/g1/g1_29dof_with_hand_only_kinematics.urdf`.

Wiring (replaces `ObstacleStage(distance=LidarDistance(lidar))`):

    depth = DepthPoints(realsense_source)                      # this thread owns the camera: nothing else may read that pipeline
    guard = FootprintGuard(lidar, depth=depth, joints_fn=..., attitude_fn=..., pose_fn=...)
    worker = GuardWorker(guard).start()
    ObstacleStage(distance=worker)                             # /api/lidar3d: worker.view3d

* `joints_fn`: {joint name: rad} from rt/lowstate, None when lowstate is stale. `attitude_fn`: `sensors/hub.roll_pitch(imu quat)`, None when stale.
* `pose_fn`: (x, y, yaw) from DLIO, None when unhealthy. Without DLIO use `FootprintConfig(memory=False)`: then a low object is
  forgotten once it is too close to be seen.
* CLEAR MEMORY reaches the guard through `ObstacleStage.clear_memory` (2 lines added there: merge them too; the robot's stage is
  older, so check that it has this method and a CLEAR MEMORY control, and add them if not).
* Lidar points must be body frame, ground referenced, waist at zero (as LivoxSource gives them). Depth extrinsics: the robot's own values.

### Check standing still, BEFORE walking with it
1. Clear floor, 3 m: forward reading stays "nothing" for 60 s. Any cell near the robot is its own body: raise `leg_radius` / `arm_radius`.
2. A 15 cm box at 2.0, 1.2, 0.8 and 0.6 m: reading within 0.1 m each time.
3. Box placed at 1.2 m, then push it by hand to 0.5 m: reading follows or stays; never "nothing".
4. Cover the camera: reading must become "none" (stop). Same with the lidar unplugged or DLIO stopped.
5. Move arms and waist: no false cells.
6. With a box remembered inside 0.6 m, turn and move the robot with the remote: the cell must stay on the real box (checks DLIO's frame
   and yaw sign).
7. CLEAR MEMORY empties the cells.
8. `floor_z` in the guard status must not sit at +-0.04 (that means a mount or height error larger than the correction).
Then walk on an EMPTY floor first and watch for false cells before putting obstacles out.
Keep the old LidarDistance config available to switch back.

### Known problem: phantoms
A person passing closer than ~0.7 m (front, side or behind) leaves remembered cells where no sensor can see the floor again. The robot
stops (the safe direction) until CLEAR MEMORY. Keep people at least 1 m away.

### Not covered
An object already inside ~0.8 m at start-up may never be seen. Nothing low is seen behind the robot. No drop-offs or stairs down.

## 2. Walk-mode switch
`check_walk_mode` / `set_walk_mode` (groot_controller.py), `set_walk_mode` (operator_runtime.py), `POST /api/walk_mode {"mode": 1|2|"auto"}`
(web/server.py), `tests/onboard/test_walk_mode_switch.py`. Only while disarmed. RUN is not offered. With a speed limit below 0.8 m/s
only slow walk (1) or auto is accepted (mode 2 also needs `allow_walk_mode_2`); do not raise the limit for Wednesday: the guard's distances assume slow speeds.

## 3. Deadman and 3D guard view
`deploy/robot_patches/` and `docs/ROBOT_TEST_PLAN.md` (unchanged since 2 December).

## 4. Costmap view (view only): `deploy/robot_patches/robot_patch2_costmap.patch`
Applies on top of `robot_patch_deadman_and_lidar3d.patch`. New `runtime/costmap2d.py`, `MapView.arrays()`, `GET /api/costmap`, a
"costmap" tick box on the 3D map. Needs the map service (serve with `--autonomy`, lidar and DLIO), which was off on 2 December.
Nothing drives from it. Never run in a browser (script syntax checked only). The map only adds voxels: people who walked by stay as
dark "old" cells (not seen for 30 s) until the map is cleared. Under 5 ms per request on the dev PC with a full 60000-voxel map,
1 request per second; check the loop rate with the box ticked.

## Not ready
Click-to-go navigation is not ported to the robot tree. FAST-LIVO2 is not set up; stay with DLIO.
