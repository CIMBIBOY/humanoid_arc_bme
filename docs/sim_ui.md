# Live simulation view

One web page on the stack's own interfaces: the simulated G1 with the full onboard stack in a generated scene, in real time.

    ISAAC=<isaac-sim 6.0>/python.sh
    $ISAAC scripts/isaac/sim_ui.py --scene <scene dir> --host <127.0.0.1 | tailscale address> --yolo <yolo11n-seg.onnx>
    # prints  SIM_UI_READY http://<host>:<port>/#token=<token>   (port: a free one chosen by the kernel; add &view=sem or &view=lang to open a tab)

`--host` must be loopback or a Tailscale address (`command_gateway.check_bind_host`); every call except the page and STOP needs the
token. Without `--yolo` the simulator's segmentation stands in for the detector (the page says so). Run it through
`tools/guard/guarded_run.py` on a shared machine: the guard pauses the simulation when the machine is overloaded, and the page then
freezes and shows "connection lost" until it resumes.

The page is one 3D view with a side panel. The 3D view (three.js, served by this server from `assets/web/`; run `./setup.sh` once to fetch it) shows GROUND TRUTH:
the house and the G1 as meshes read once from the live USD stage (`isaac/ui/geometry.py`: grouped by rigid body, the robot reduced by
vertex clustering to about 107k triangles, 1.9 MB), every link and door panel posed from PhysX at 20 Hz (`isaac/ui/view3d.py`), and
both cameras' depth as points placed with the cameras' true poses (D435 orange, head camera blue). What the robot BELIEVES is drawn on
top: the estimated pose (blue ring), the lidar map built with it, the trail, the goal and the path it follows.

| part | content |
|---|---|
| 3D tools | Look (orbit, pan, zoom) · Go to (click the floor: a goal) · Path (click several points, Send path: the robot walks through them) · Doors (click a door: it swings open or shut) |
| 3D layers | camera depth, lidar map, estimated pose, trail, cut walls (walls, doors and windows cut at 0.6 m so the rooms stay visible; points above the cut are drawn faint), ceiling |
| 3D views | Follow (keeps the robot centred), Top (the whole house), Chase (behind the robot, looking where it walks), Free |
| Drive | Arm, Disarm, Reset robot, HOLD TO RUN, teleop pad (W A S D Q E), robot state including what the obstacle stage is doing (clear, slowed, holding) |
| Tell | the stack's command gateway: sentence -> understood command -> Confirm -> executes. Understanding: grammar only, grammar + Jev (fake), grammar + Jev outage |
| See | D435 and head camera colour and depth, the detector's masks on the D435, the stack's scene memory |
| World | the door tool as a list, the grasping status, what is real and what is a stand-in |
| Tests | fault injection (depth dropout, stale camera, pose lost, state link lost, controller exits) |

The door tool is a SIMULATION tool: it sets the hinge angle directly (kinematically, 1.2 rad/s, to 90 % of the hinge range), the way
a person would open the door. The robot has no door-opening skill. Picking: the scene's movable clutter (a can on a desk in the house scenes) is picked by the stack's own pick skill from
sentences ("pick up the can", then "place it on the left"; both walk, so confirm with accept_relaxations and keep the HOLD button down: a task moves the robot only while it is held).
SIM-ONLY: the picked object is glued to the hand while it is held (`isaac/grasp_assist.py`; named on the page under "What is real here"; `--finger-grasp` switches it off).
The glue applies only if the hand's tool point is within 10 cm of the object centre when the skill closes the fingers; otherwise the pick ends "closed on nothing" as it would without the assist.
Isaac 5.1 has no RTX lidar port: run with `HUMANOID_ARC_SIM_LIDAR=0` and an autonomy config copy with `runner.camera_obstacles: true` (`HAB_SIM_AUTONOMY_YAML`); a Fetch ("bring me the can") then fails at its back-off, which needs the lidar.

Operating: Arm (the two-step arm with the heartbeat check is done for you), then HOLD TO RUN (button, or W/A/S/D/Q/E: velocity teleop). The
runtime's deadman stays in force: no heartbeat or no HOLD means no motion; STOP (button, Esc, Space) needs no token; Disarm and Reset
robot are separate. "Fault tests" switch a sensor or link failure on while the robot walks.

What is simulated and what is real is listed on the page ("What is real here"): the locomotion policy is a stand-in behind the SONIC
interface, the pose is simulator truth plus noise (DLIO is not run), Jev is a fake with a placeholder schema.

Design notes: the simulator's main thread owns Kit; HTTP threads only read the newest snapshot and queue requests, except the
operator heartbeat and the command gateway, which are the robot's own thread-safe entry points. The heartbeat doubles as the state
feed (10 Hz). Images are JPEGs encoded on demand, one request in flight per image; the lidar map is sent once a second. The meshes are
sent once (`/api/geometry.bin`), the body poses at 20 Hz (`/api/poses`), the camera points at 4 Hz (`/api/points.bin`, int16 mm).
