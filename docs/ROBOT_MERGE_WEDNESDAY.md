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
9. WALKING check (standing checks cannot find this): on an empty floor walk straight at 0.35 m/s for 10 m with the guard on and `G1_MESSAGE_HOLD`
   unset. The guard must never stop or cap the robot ("blocked", "capped", "no reading") with nothing ahead. In Isaac with the simulator's
   camera (its frames are 0.5-0.9 s old, the real ones should be about 0.1-0.2 s) the guard flagged the robot's own swinging feet (cells 7-11 cm
   high under and beside the body) and stopped it at 0.0-0.2 m with nothing there; with the joint angles of the frame's time that did not happen.
   If it happens on the robot: raise `leg_radius` (0.11) in `FootprintConfig` first, and check how old the lidar and depth frames are.
   Standing, the simulator's camera showed no false cell ahead in six arm poses, and 10/15/20 cm boxes were read at 0.45-2.0 m, about 5 cm short.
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

## 5. Click-to-go (do this LAST): `deploy/robot_patches/robot_patch3_click_to_go.patch`
Applies after patches 1 and 2. Click a goal on the 3D map, SEND GOAL, ARM, then press and keep holding HOLD TO RUN or G. A* on the lidar
voxel map (35 cm clearance, never through unseen space), the existing path follower on the DLIO pose, automatic replanning (at most 15).
Walks at 0.31-0.35 m/s (the robot does not step below 0.3). Tested only in a 2D kinematic simulator (`scripts/sim2d_click_to_go.py`):
no gait, no balance, no DLIO drift. Three Sonnet safety reviews (the last: go for a first short trial).

`robot_tree` is a reconstruction: the page calls a goal function (`set_goal_odom`) that was not in it. If the robot has its own
`runtime/path_follow.py` with that function, COMPARE, do not overwrite.

Needs: `g1_limits_today.yaml` (with g1_limits.yaml, vx 0.2, nothing walks); serve with `--autonomy`, lidar, DLIO and the MAP ON
(`config/sonic.yaml` has `mapping: false`, which sets G1_NO_MAP=1: every goal is then refused); the obstacle guard ON (with it off:
do not use click-to-go).

Check first, standing: loop rate with the map on (it was 44-46 Hz before and the page showed "No control loop"); the map floor sits on
the grid in the 3D view (a review found it may be drawn ~0.8 m high, which would put clicked goals in the wrong place); DLIO healthy;
the costmap view matches the room.

First trial: empty closed room, no stairs, glass or objects lower than ~20 cm (the planner cannot see them); goals 1-2 m away and at
least 0.7 m from walls; one browser tab; second person on the vendor remote; nobody in the path. CLEAR MAP after people walked by.
Expect a stop of about 1.5 s at each replan.

## 6. Cheaper map (merge BEFORE using the map on the robot): `deploy/robot_patches/robot_patch4_map_cpu.patch`
Independent of patches 2 and 3 apart from line context: one function in `runtime/mapview.py` (`unique_voxels`) replaces
`np.unique(axis=0)`; same output. Dev PC, 20000-point scans: 7.8 -> 2.3 ms CPU per scan, longest delay to a 50 Hz thread 7.8 -> 1.3 ms.
NOT measured on the Jetson, and not shown to explain the 44-46 Hz seen with the map on: check the loop rate standing, map off and on.

## 7. Review fixes: `deploy/robot_patches/robot_patch5_review_fixes.patch` (with patch 3; apply the patches in the order 1 to 5)
Third Sonnet review: GO for the first short trial. These four small fixes came out of it (not reviewed again). The route state now shows
in its own line next to the goal message. In the trial: use MAP GOALS, not the typed waypoint panel (its follower still runs while HOLD
is released); after any DLIO restart send the goal again.

## 8. Long routes and boxes: `deploy/robot_patches/robot_patch6_long_routes.patch` (after patch 5)
Routes keep 45 cm from obstacles (35 cm where nothing wider fits); gentler turn thresholds; keeps walking through a replan; a goal the
map has not reached yet (up to 30 m) gets a partial route, extended while walking; the limit of 15 replans now counts since the last metre
of progress. Speed stays 0.31-0.35 m/s unless `G1_GOAL_SPEED=0.5` is set when serving (see section 9: not before stopping distance is measured).
2D simulator only. For the first trial the rules of section 5 stand: goals 1-2 m, in view.

## 9. `deploy/robot_patches/robot_patch7_partial_route_fixes.patch` (ALWAYS with patch 6, never patch 6 alone)
A Sonnet review of patch 6: a part route could creep across floor the map had never seen (drop, hole), and the speed carry never ran.
Fixed: part routes only for goals the map has not seen, ending on seen floor. These fixes were not reviewed again. Review verdict for the
first short trial: GO with G1_GOAL_SPEED unset, goals on clearly mapped floor, release HOLD if the page says "part of the way".
NO on the real robot for long part-route goals until re-reviewed, and NO for 0.5 m/s until stopping distance is measured. G1_GOAL_SPEED
also does nothing in the container as deployed (deploy/go.sh passes only G1_NO_MAP), and it needs limits with wz 0.5 (g1_limits_today).

## 10. `deploy/robot_patches/robot_patch8_speed_and_explore.patch` (after patch 7)
- **Click-to-go walks at 0.5 m/s** (user's decision, 2026-12-07; the guard starts slowing at about 0.92 m). Never above the limits file.
  Slower: `G1_GOAL_SPEED=0.35` before `deploy/sonic` / `deploy/go.sh` (now passed into the container). Not measured on the G1: how far it
  travels after the command goes to zero.
- A goal with no route through mapped space, but possibly one through unseen space, walks to the edge of the mapped area that leads on and
  extends from there; known walls sealing the goal off still refuse it. A goal is dropped after walking 3x its distance + 10 m.
- Fixed: standing near something made every route look blocked (endless replans).
The 0.5 default and exploring replace the "G1_GOAL_SPEED unset / only mapped floor" advice of sections 8-9.

## 11. `deploy/robot_patches/robot_patch9_long_goal_review_fixes.patch` (after patch 8; apply 1 to 9 in order)
Review of 7+8 said NO-GO for long goals: planning could stall the 50 Hz loop past its 0.15 s deadline; exploring walked onto the lip of
a drop; routes could cross never-seen strips. Fixed (re-review pending). Not measured on the Jetson: tick gaps while planning, loop rate
with the map on. Even so: no stairs, docks or pits reachable in the trial area.
Simulator with SONIC walking (not the robot): most trials ended on the 20 deg tilt limit within a few metres. Walking with click-to-go
commands is NOT validated; first trial at G1_GOAL_SPEED=0.35, short goals, someone on the remote.

## 12. `deploy/robot_patches/robot_patch10_gap_and_edge_fixes.patch` (after patch 9; apply 1 to 10)
Fixes a re-sent goal near a gap routing across it; wider margin at drop corners; pits with a visible bottom are not floor; honest
cancel message. Re-review of patch 9: conditional GO for long goals ONLY in a flat, level, closed area. No stairs, pits, steps of
10 cm or more, or open edges (barrier them with something 0.15-1.3 m tall). Not detected: pits narrower than ~0.4 m.
Before the first walk, standing: the map's floor must start at 1.1 m or less around the robot (farther = every goal refused) and look
flat out to the goal distance (a 0.5 degree tilt can refuse a 20 m goal). Log control-tick gaps during a 30 m goal. 5 m, then 10 m.

Isaac with SONIC walking, sensor rendering off, lidar points from geometry (rn7, patch 9 code, 0.35 m/s): 6/6 goals reached, box in
the way or dropped mid-walk, closest 0.39 m, tilt max 14 deg. Paths wavy and stop-and-go.

## 13. `deploy/robot_patches/robot_patch11_drop_edge_fixes.patch` (after patch 10; apply 1 to 11)
Drop-related findings of the patch 10 check: no crossing from the lip; a pit touching the lidar's blind disc is not crossed; 45 cm back
from unseen floor on part routes too. Conditions of section 12 stay. NOT reviewed again.
**Doorways: do not send click-to-go through a door narrower than 1.2 m.** 2D sim with pose noise: 0.86 m 0/20, 1.0 m about half,
1.2 m 20/20; in Isaac the 0.86 m door failed 3/3. Cause: noisy points stay in the map and narrow the opening.

## 14. `deploy/robot_patches/robot_patch12_steer_delay.patch` (after patch 11; apply 1 to 12)
Click-to-go steers for where the robot will be 0.4 s ahead (it reacts late); no prediction while the obstacle guard holds it.
ON by default. `G1_STEER_DELAY=0` turns it off (0 .. 0.6 s). NOT reviewed, NOT run on the robot.
Isaac, 0.35 m/s, box routes: 9/9, about 18 s instead of 33 s, closest 34 cm. 2D sim: one room gives up with a simulated delay that passed
without it, and one long run passed at 20 cm (earlier worst about 27 cm). The real robot delivers less turn than asked: if it swings or
passes closer than with it off, set 0.

Walking sway: the robot sways about +-5 cm at about 0.8 Hz when walking straight (rough estimate from the 2 Dec leg joints). That is the
gait, not navigation.

## 15. OPTIONAL, leave OFF: `deploy/robot_patches/robot_patch13_message_hold_off.patch` (after patch 12)
`G1_MESSAGE_HOLD=1` keeps the walking message unchanged until the request changes enough (the SONIC deploy replans on any change).
Default off = behaviour as before. Reviewed (Sonnet). **Do not switch it on for click-to-go:** Isaac, same routes: speed peaks lower
(95th percentile 0.64 -> 0.49 m/s at a 0.35 command) but passed boxes closer (smallest 34 cm -> 20 cm; body radius used: 25 cm) and slower.

## 16. `deploy/robot_patches/robot_patch14_turn_lead.patch` (after patch 13): the once-a-second loop, replaces section 15's "leave off"
With `G1_MESSAGE_HOLD=1`: walking message held, turns sent 0.7 s ahead (`G1_TURN_LEAD_S`, 0 = no lead; do not use 1.0: closer to boxes),
routes try 0.55 m clearance, then 0.45, then 0.35, less slowing in gentle bends. Default (unset) = as patch 12. Never run on the robot.
Isaac, 0.35 m/s, 9 trials: 9/9; ripple 5.6 -> 4.7 cm (SONIC alone: 4.1); speed 95th percentile 0.64 -> 0.50 m/s; smallest box distance
34 -> 34 cm, typical 49 -> 42 cm; time unchanged. The clearance fallback fix came after that run (unit and 2D tests only).
Order at the robot: 1) click-to-go WITHOUT the switch. 2) teleop with `G1_MESSAGE_HOLD=1 G1_GOAL_SPEED=0.35`, open space; status must show
`message_hold: true`. 3) click-to-go with it, one box. Watch for: overshoot when a turn ends (about 13 deg possible), twitching of the
direction in tight bends. If either, `G1_MESSAGE_HOLD` unset.

## Speed on Wednesday
Slow walk (mode 1), 0.35 m/s first. In Isaac the robot's speed at a 0.35 command peaks near 0.64 m/s while steering: **the guard's
distances assume it is never faster than commanded**, so keep extra distance from people and measure the real speed. Normal walk
(mode 2) needs 0.8 m/s or more; run: no. Below 0.3 m/s the robot does not step. Style walks (scare etc.): demo teleop at most.
Cheap test: teleop straight 6 s each at 0.35, 0.5, 0.6 m/s and compare smoothness.

## Not ready
FAST-LIVO2 is not set up; stay with DLIO. This navigation was tested in Isaac with SONIC only with a lidar calculated from geometry and a
near-perfect pose; the Isaac walks used the OLD obstacle guard, not the footprint guard of section 1.

## 17. `deploy/robot_patches/robot_patch15_page_fixes.patch`: against the robot's `friday-demo` (b8ddee0), NOT against patch 14
Found by running the robot's merged page (friday-demo) on the dev PC with fake sensors (lidar and footprint guard), in a browser engine:
* **The status reply held a bare `Infinity`** (the obstacle stage's "nothing in range": `distance`, `cap`, the follower's `obstacle_cap`). A browser
  cannot parse it, so the top bar stayed on `DISARMED` with dashes while the robot was armed and walking. The same line exists in the checkpoint code
  (`obstacle_info = res.to_dict()`), so it may have happened on the robot before. Patch: `server.py` turns non-finite numbers into null. Verified:
  strict JSON parse of the status, and the top bar shows `ARMED: MOVING`, loop and heartbeat. Test: `tests/onboard/test_web_json.py`.
* `app.js`: the guard overlay crashed (`g.distance.toFixed` on null) and "clear" was shown for a missing reading; now "NO READING" when the scan is stale.
Not patched, to know about: the guard line never shows the guard's failure reason (`scan.guard.reason`, e.g. "pose jumped: ... clear the memory");
`clear_obstacle_memory` is defined twice in `operator_runtime.py` (the second wins); with the lidar guard CLEAR MEMORY answers "cleared" but does
nothing; reloading the page drops a loaded route (the new tab starts in Joystick); the map grid is drawn at `pose.z - 0.834` while the lidar voxel
floor is at `pose.z` (check "the map floor sits on the grid" standing, as in section 5); an inline style in index.html is refused by the CSP.
In the fake world the footprint guard saw a 12 cm box at 2.5 m and stopped the robot at about 0.5 m; the lidar guard did not see it at all.
Footprint mode: the planner's map cannot see objects under 0.15 m, so the route passed close to the low box and the robot stopped and turned
several times before it got by (70 s).

## 18. Patch 16: two speed switches (off unless set; applies on friday-demo b8ddee0, with or without patch 15)
`deploy/robot_patches/robot_patch16_walk_start_and_floor_switches.patch`, sha256 42b873a6cbc60cf65574bd994b13c9533ad780fe604a5c198df1c6e38c46d316.
* `G1_WALK_START=1`: a walk starts at 0.3 m/s instead of ramping up from zero (the robot does not step below 0.3). Expected to save about 1.5 s per start. Measured alone in Isaac with the OLD (robot-equivalent) stage: rn18 reached 8 of 9 goals and rn19 7 of 9; in the `boxes` route some trials never recovered ('no way through after 15 replans'); the cause is unexplained (Opus review 2026-12-10). Do not turn it on at the robot until that is explained.
* `G1_WALK_FLOOR=1`: keep walking at 0.3 or more through moderate turns instead of slowing below it. Isaac: 15.5 s against 17.9 s, 9/9 reached, closest pass 0.31 m against 0.345 m.
* Both are passed through `deploy/go.sh` and `deploy/sonic` (the tmux window environment). Unset = today's behaviour. Nothing in the obstacle stage or the guard changes.
* CORRECTION (2026-12-09): the "dead end" seen in Isaac (stopped at a reading below `turn_clearance_m` 0.45: no walking, turning refused) belongs to the isaac6 obstacle stage (679 lines). The ROBOT branch stage (friday-demo, 139 lines) has no turn clearance: a pure turn always passes while the sensor is healthy, only translation is blocked inside `d_margin` 0.5 m. So the robot can turn away, but it will also turn with something 0.2-0.3 m from the body axis; the Isaac measurement (docs/project_notes/obstacle_measured_sim.md) says a turn in place needs 0.40-0.45 m pelvis-axis-to-wall for zero contact of any link. The first Isaac start-switch failure (1 of 9) was with the isaac6 stage; later runs on the old stage (rn18, rn19) also had unrecovered boxes-route trials, so the start switch is NOT cleared on the robot's stage.

## 19. Patch 17: the push guard (someone moves the robot while it walks) - OFF by default

`deploy/robot_patches/robot_patch17_push_guard.patch` (against b8ddee0, applies after patch 16; sha256 584afd989d2205699e525993072dcd57b67c4443f0edcbffaf51455cf3e57f27).
What it does: compares the walking command with the real motion (the localizer's pose, stamp checked at 0.3 s) over 0.5 / 1.0 / 1.5 s windows. If someone pushes, pulls,
holds or turns the robot (sideways, back, forward-on, turned by hand, or held while commanded >= 0.3 m/s forward, 5 s after the walk started) the runtime commands zero and stays armed and
standing (the same state as a lost heartbeat). Walking again needs the operator to release every key / HOLD once. Logged as `pushed_stop`; `rt.pushed` holds the reason (not on the page yet).
Not judged while a non-navigation skill permit drives (doors).
**It is OFF unless `G1_PUSH_GUARD=1`.** Reason: replaying it over 125 recorded Isaac click-to-go trials (no pushes) it still stops 43 of them falsely (rn14 3/9, rn15 2/9, rn16 1/9, rn17 1/9, rn18 1/9, rn19 0/9; mostly `held_back`), after the arc/turn lag fixes (it was 93/125 before). The real robot's DLIO pose, torso sway and latency are unmeasured.
Measured in Isaac with the true pose (straight walk 0.35 m/s, 6 pushes 20-100 N: all detected 0.45-0.95 s after the push began; 1 in-runtime run: command zero 0.65 s after the push, stood with the key held, walked after release). N=1 per push type.
Robot checks if you turn it on (you at the robot, vendor remote in hand, nothing else near): (a) walk 10 m at 0.35 m/s: no `pushed_stop`; (b) a click-to-go route with a turn: no `pushed_stop` (if it stops by itself send the log); (c) walk, push gently from the side with a hand: it stops and stands; (d) hold the key: it stays standing; release, press: it walks.
Not covered: commands below 0.3 m/s, pure turns below ~0.4 rad/s, a held robot commanded sideways or backwards.
