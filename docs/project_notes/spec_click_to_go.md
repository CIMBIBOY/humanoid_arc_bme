# SPEC: click-to-go global navigation on the G1 (SONIC / Decoupled WBC, Livox Mid-360 + DLIO)

Date 2026-11-26. Status: SPEC ONLY. Nothing is implemented. Audience: the Opus reviewer, then the implementer (target: first click-to-go in
Isaac by 2026-11-27). Repo: `/var/lib/sim-cache/work/humanoid_arc/humanoid_arc_bme` (paths below are relative to it; the Python package is
`humanoid_arc_bme/`).

Tags: **[M]** measured (source given), **[C]** read in code or config (file given), **[I]** inferred, a guess or UNKNOWN. "UNKNOWN" is never
filled in with a guess.

---------------------------------------------------------------------------------------------------------------------------------------

## 0. What the user asked for, and the problem today

**Goal.** A persistent global 3D map built from DLIO. The operator clicks in a 3D view where the robot should go and the robot walks there
by itself. No teleop.

**Why a click does not work today**

| # | fact | tag |
|---|---|---|
| P1 | The sim page's "Go to" tool calls `/api/goal`. That runs the **runtime waypoint follower** (`rt.nav.set_waypoints`, start-relative) | [C] `isaac/ui/live.py:_do_waypoints` |
| P2 | The runtime follower runs under the global S1 cap of vx 0.2 m/s. SONIC steps in place below ~0.3 m/s, so S9 (waypoints) passed 0/6 | [C] `config/g1_limits.yaml`; [M] notes_sim.md S9, `requests_for_sim.md` (robot reply) |
| P3 | With a localizer, the follower now fails `no_external_pose` instead of dead-reckoning to SUCCEEDED | [C] requests_for_sim.md "Nav S4" |
| P4 | What does walk under SONIC: floored Moves and `Route` (POST `/api/route`, then `/api/confirm` with `accept_relaxations`). A Route is turn-in-place plus floored line-following legs at 0.3 m/s, with along-track arrival, `stop_lead_m` 0.12, a nav permit, ≤20 points and ≤30 m | [C] `onboard/task/executor.py:_start_route,_p_go,_gait_setup`, `onboard/command/types.py` (ROUTE_MAX_*) |
| P5 | `Route(frame="map")` means **the localizer's frame**. With DLIO that is DLIO's odom frame, which restarts at the origin on every DLIO start. Nothing ties it to a saved map | [C] `types.py` Route docstring; `sensors/dlio.py`; [I] the DLIO origin resets on restart |
| P6 | On the real robot no map, no goal endpoint and no lidar/odometry feed reach the operator UI ("The robot server does not publish lidar or odometry yet") | [C] `onboard/runtime/web/static/app.js:419` |
| P7 | The cross-track law for floored legs is implemented but unmeasured. Older Moves drifted 0.24-0.46 m sideways per 2.15 m leg; S10 (route as Moves) passed 0/3 | [C] executor `_p_go`; [M] notes_sim.md S10, plan_review X7 |

**Approach in one sentence.** Build our own small numpy stack: map builder, 2.5D traversability grid, relocaliser and A* planner. It turns
a click into a `Route` in DLIO-odom coordinates and runs it on the existing floored-leg executor. A goal-session supervisor replans and
detects when the robot is stuck. The stop-guard, deadman, HOLD and STOP paths stay unchanged.

---------------------------------------------------------------------------------------------------------------------------------------

## 1. Architecture

```
 Livox /livox/lidar --LivoxSource--+                                     (existing, unchanged)
 D435 depth -----------------------+--> SensorHub --> AutonomyLoop.latest (SensorFrame: lidar, down_depth, pose)
 DLIO /dlio/odom_node/odom -DlioSource-+                         |
                                                                 | polled at 10 Hz from a worker thread (no edit to the loop)
                                                                 v
   NEW onboard/mapping/:  MapBuilder --> GlobalVoxelMap (0.05 m, sparse) --> TravGrid (2.5D, 0.05 m) --> PlanGrid (0.10 m, inflated)
                                                         \                          |
                          Relocaliser (scan -> map, T_gmap_odom) <---- saved map ---+
                                                                                    v
   UI click (x,y,z in gmap) --> nav_api /nav/goal --> GoalService: snap, validate, A*, simplify, chunk --> waypoints (gmap)
                                                        | convert with T_odom_gmap
                                                        v
                         StackCommandService.submit(Route(waypoints_odom, frame="map", relax=<confirmed>))   (existing)
                                                        |
                         executor: turn + floored line legs (SONIC) | go_to_point legs (WBC, floor 0)      (existing)
                         runner guard / S1 / permit / deadman / STOP                                          (existing)
```

**Frames.** `gmap` is the saved map's frame (its origin is DLIO's odom origin during the mapping session). `odom` is the current DLIO
session's frame, which equals the stack's "map" frame. `T_gmap_odom` comes from the relocaliser. Waypoints are converted **once, when a
chunk is submitted**. The stack's own pose never jumps, so the runner's PoseGate, the door skill and the Route legs are unaffected
[I: the design choice; C: PoseGate rejects jumps, docs/plan/pipeline-dlio-check.md].

**Sim.** The localizer is `TruthLocalizer` (truth + 5 mm / 3 mrad noise, planar, z = 0), so in Isaac odom = world [C: `isaac/session.py`].
To test relocalisation, the sim gets an odom offset (request S-2, §9).

---------------------------------------------------------------------------------------------------------------------------------------

## 2. Step 1: persistent global map (build, save, load, 2.5D traversability)

### 2.1 Sensor facts that drive the design

| fact | value | tag |
|---|---|---|
| Mid-360 mount (sim asset) | pelvis + (−0.004, 0, 0.460) m, pitch down 2.3°; standing pelvis 0.788 m under SONIC → lidar ≈ 1.25 m above the floor | [C] `config/sensor_mounts.yaml`; [M] pelvis 0.788 (CONTINUE_HERE) |
| Mid-360 vertical FOV (sim profile) | −7..+52° about the sensor axis | [C] sensor_mounts.yaml lidar.profile (UNVERIFIED vs datasheet) |
| Lowest forward ray | 9.3° below horizontal → **floor first seen ≈ 7.6 m ahead**; a 0.3 m object is visible only from ≥ 5.8 m, a 0.5 m object from ≥ 4.6 m; behind: 4.7° | [I] geometry from the rows above; rear 4.7° [C] notes_robot_code.md |
| Real G1 Mid-360 orientation (possibly mounted inverted) | **UNKNOWN**: must be measured (§10 R-1) | [I] |
| D435 (head, down) | pitch 47.6°, sees floor ~0.3-1.5 m ahead | [C] sensor_mounts.yaml; [I] range band |

**Consequence (design-critical).** With the sim mount, the head lidar sees walls and tall furniture well. Inside a house-sized room it sees
almost **no floor and no low obstacles**. So:
1. Walls and tall objects in the map come from the lidar.
2. Floor height and low obstacles come from **D435 depth integrated along the mapping trajectory** (≤ 2.0 m range), plus far lidar floor
   returns.
3. Cells crossed only by lidar rays ("carved": no hit in the body band, but the floor was never seen) are **not traversable by default**
   (policy in §7).
4. A low object the map never saw can lie on a planned path. The **local guard (D435 + lidar costmap) stays the safety layer**, not the map.

### 2.2 Map builder (`onboard/mapping/builder.py`, `voxel_map.py`)

1. A worker thread polls `AutonomyLoop.latest` (or, in the sim, `ses.loop.latest`) at 10 Hz. The frame carries `lidar` (LidarFrame,
   body frame), `down_depth` and `pose` (LocalizerEstimate) [C: `runtime/autonomy.py`, `stack.py` SensorFrame]. The worker only reads the
   frame and never takes the loop lock, the same way the gateway does [C: autonomy.py "read without the lock"].
2. **Integrate only if**: `pose.healthy`; |lidar.stamp − pose.stamp| ≤ 0.10 s; |wz| ≤ 0.15 rad/s (the scans are not deskewed: at 0.3 rad/s a
   10 Hz scan smears 3 cm at 1 m and 15 cm at 5 m [I]); keyframe gate: moved ≥ 0.20 m or turned ≥ 5° since the last keyframe, or ≥ 2 s
   standing.
3. Points: body → odom with the planar pose (sim) or the full 6-DoF DLIO pose (robot, once `localizer.frame` is verified). Keep lidar points
   with range 0.3-8 m. Keep D435 points with range ≤ 2.0 m, converted with the runner's own depth→body path (`pipeline/perception/sensing.py`;
   the implementer finds the exact function) [I].
4. Store a **sparse voxel hash** at 0.05 m: int64 key → (hits uint16, source bits lidar/depth). Rays are **not** stored per point. Free space
   is carved in a **2D carve layer** (0.05 m cells, uint16 count): each lidar ray at height 0.15-1.40 m above the robot's floor marks the
   cells along it (sampled every 0.05 m up to the hit minus 0.10 m) as "seen free in the body band". The work is vectorised in numpy,
   ≤ 2,000 rays per keyframe.
5. Keep a trail: the robot's own footprint (r 0.25 m) at every pose is "floor known" at height z_pose − pelvis height.
6. Save as `~/g1_maps/<name>/map.npz` (voxel keys, hits, src, carve grid, trail, floor heights) plus `meta.json` (map_id uuid, created,
   resolution, frame "gmap", origin, the DLIO session note, the sensor_mounts hash, the controller, the `floor_policy` the operator chose,
   the builder version). Load rebuilds the TravGrid. Write atomically (`tmp` then rename).
7. Optional importer `mapping/pcd.py`: DLIO's `save_pcd` output (ASCII and binary PCD, x y z [intensity]) → voxel hash. DLIO's map is
   deskewed and keyframe-registered, so on the robot it is likely better than our online map [I]. The service name and arguments on the ROS 2
   branch are UNVERIFIED (README says `dlio_map/save_pcd` [C: docs/plan/pipeline-dlio-check.md]).

### 2.3 TravGrid (`onboard/mapping/trav.py`), 0.05 m cells

Per cell: `floor_z` (float32, NaN = unknown), `floor_src` (depth / lidar / trail), `obs_n` (points in the body band
[floor_z + 0.10, floor_z + 1.40]), `carve_n`, `slope_deg`, `step_m` (max |Δfloor_z| to the 8 neighbours).

| class | rule (all thresholds in `config/mapping.yaml`) | planner |
|---|---|---|
| OBSTACLE | obs_n ≥ 3 (a cell with < 3 hits is ignored as noise) | lethal |
| FLOOR | floor_z known (≥ 3 floor points within ±0.03 m, or trail), obs_n < 3, step_m ≤ 0.04, slope ≤ 5° | free (cost 1) |
| RAMP | floor known, slope 5-8°, step_m ≤ 0.04 | allowed only with `allow_ramps` (§7); cost ×3 |
| STEP / STAIR | step_m 0.04-0.25 (a run of ≥ 2 steps of similar rise = STAIR) | refused (§7) |
| DROP | step_m > 0.25, or carved floor with no return at a floor edge | lethal |
| CARVED | carve_n ≥ 2, floor unknown, obs_n < 3 | refused by default; free (cost 2) with `floor_policy: carved_ok` |
| UNKNOWN | everything else | lethal (goals refused) |

Floor height: the median of the lowest cluster of returns per cell (depth + lidar). A cell is never more than 0.20 m above the floor of a
trail cell within 1 m unless it is a ramp or step chain. This keeps a table top from becoming "floor" [I].

### 2.4 Budgets (Jetson Orin NX; RAM variant U01 UNKNOWN [C: docs/robot-inventory.md])

| item | budget | how it is checked |
|---|---|---|
| voxel map, house of ~150 m² × 2.5 m | ≤ 2 M voxels, ≤ 32 MB RAM | unit test with a synthetic 20 × 20 m house |
| TravGrid + carve + plan grids for a 60 × 60 m bound | ≤ 32 MB | test |
| per keyframe integrate (20 k lidar + 5 k depth points) | ≤ 15 ms desktop; Jetson ≤ 40 ms [I, to measure] | `scripts/nav/bench_mapping.py` |
| TravGrid rebuild (full) | ≤ 1.0 s desktop, ≤ 3 s Jetson; incremental per keyframe only on touched tiles (2 × 2 m) ≤ 20 ms | bench |
| average CPU while mapping | ≤ 10 % of one core (keyframes ≤ 3 Hz) | `top` on the Jetson |
| map file | ≤ 50 MB `.npz` (compressed) | test |
| dependencies | numpy (+ PyYAML already required). No scipy, no Open3D, no torch | the existing sitecustomize scipy/torch block [C: notes_robot_code.md] |

### 2.5 Acceptance tests (step 1)

| id | test | pass |
|---|---|---|
| T1.1 | unit: synthetic box room 6 × 4 m, walls 2 m, box 0.4 m, scans from 10 poses (with the `tests/core/_lidar_render.py`-style renderer) | walls OBSTACLE recall ≥ 0.95 within ±0.05 m; box cells OBSTACLE when D435 saw it; 0 FLOOR cells inside walls |
| T1.2 | save → load → TravGrid identical (byte-equal class array), load ≤ 1 s | exact |
| T1.3 | corrupted / truncated npz, wrong version → refused with a reason, previous map kept | exact |
| T1.4 | Isaac house3 map (§8) vs truth occupancy (geometry from `isaac/ui/geometry.py` meshes cut at 0.15-1.40 m) | wall/furniture precision ≥ 0.90, recall ≥ 0.80 (0.10 m tolerance) in the mapped area; **false FLOOR on truth obstacles ≤ 0.5 %** of truth obstacle cells; door clear width from the map within ±0.05 m of truth (0.86 m door) |
| T1.5 | budgets in §2.4 | all within budget on the desktop; Jetson numbers recorded (not gating until measured) |

---------------------------------------------------------------------------------------------------------------------------------------

## 3. Step 2: relocalisation after a restart

### 3.1 What DLIO supports

| question | answer | tag |
|---|---|---|
| Loads a prior map / localisation-only mode | Not in the README (it describes LIO with a local keyframe submap). **Treat it as unsupported** | [C] docs/plan/pipeline-dlio-check.md (OPENED README); prior-map mode [I] |
| Loop closure | not in the README | [C] same |
| Saves its map | `.pcd` through a service | [C] same |
| ROS 2 | community `feature/ros2` branch; must be built and tested on the Jetson | [C] same; build status UNKNOWN |
| ROS 2 distro on the Jetson | user reported "Humble", not checked (inventory U05) | [C] docs/robot-inventory.md: **UNKNOWN until inventory runs** |

So DLIO is odometry. After a restart its origin is wherever it started. We compute `T_gmap_odom` ourselves.

### 3.2 Relocaliser (`onboard/mapping/reloc.py`, numpy only)

1. **Operator initial pose.** In the UI, "Set pose" tool: click a position, drag the heading. Alternatives: "same as the saved home pose",
   or skip the prompt if the map's `last_pose` is ≤ 10 min old and DLIO was not restarted (same DLIO session id) [I].
2. **Local scan.** The robot stands, disarmed or armed-idle. Accumulate 3 s of lidar keyframes in odom (DLIO-registered, ~30 scans),
   keep body-band points (0.30-1.80 m above the floor), and subsample to ≤ 3,000 points on a 0.05 m grid.
3. **Coarse search** (correlative scan matching on a likelihood field): the map's OBSTACLE cells → distance field (brushfire on 0.05 m,
   clipped at 0.5 m) → score = Σ exp(−d²/2σ²), σ = 0.05 m. Window: ±1.0 m, ±30° around the click; 2 resolutions (0.10 m / 2° then
   0.05 m / 0.5°). Vectorised: ≤ 30 k candidates × 500 points at the coarse level.
4. **Fine**: 2D ICP (point-to-point on the field gradient), ≤ 20 iterations, on all ≤ 3,000 points.
5. **Accept** only if: inlier ratio (d ≤ 0.10 m) ≥ 0.60, AND the best score ≥ 1.25 × the best candidate more than 0.3 m / 10° away (no
   ambiguity: symmetric rooms), AND the result is inside the click window. Otherwise refuse ("cannot place the robot; click closer or turn
   it toward a wall-rich view") and keep the previous `T` (if any).
6. Output `T_gmap_odom` (x, y, yaw; z from the floor under the pose), with a quality record (inliers, score ratio, residual RMS).
7. **Tracking** (step 4 uses it): a fine-only match (window ±0.3 m / ±5°) every 5 s when idle and at every chunk boundary of a route. A
   correction < 0.03 m / 1° is ignored. 0.03-0.30 m / ≤ 5° is applied to the **next** chunk conversion. Larger, or inliers < 0.40 for 3
   consecutive matches: `reloc_lost` → GoalService stops the goal (no auto-resume).

**What needs ROS 2:** the Livox driver (livox_ros_driver2), DLIO, and our existing rclpy subscriptions (`LivoxSource`, `DlioSource`). The
relocaliser, map, planner and GoalService need no ROS.

### 3.3 Acceptance tests (step 2)

| id | test | pass |
|---|---|---|
| T2.1 | unit: synthetic L-shaped house, start error uniform in ±0.8 m / ±25°, N = 50 seeds | error after refine ≤ 0.05 m / 1.0° in ≥ 48/50; the other ≤ 2 **refused** (never accepted with > 0.15 m error) |
| T2.2 | unit: a symmetric square room | refused (ambiguity rule) in ≥ 95 % of seeds, or correct |
| T2.3 | time: ≤ 0.5 s desktop, ≤ 2 s Jetson [I] | bench |
| T2.4 | Isaac (C6, §8): sim odom offset (+1.5 m, −0.8 m, 40°), click with 0.3 m / 10° error | T accepted with ≤ 0.05 m / 1.0° vs the known offset, 5/5 |
| T2.5 | wrong map loaded (other room) | refused 5/5 |

---------------------------------------------------------------------------------------------------------------------------------------

## 4. Step 3: global planner (click → path on traversable ground)

### 4.1 Grids and costs (`onboard/mapping/planner.py`)

1. PlanGrid at 0.10 m = 2 × 2 max-pooled TravGrid classes (conservative: the worst class wins).
2. Lethal: OBSTACLE, DROP, UNKNOWN, STEP/STAIR (unless an explicit permit, §7), CARVED (unless `carved_ok`).
3. **Inflation** by numpy dilation with disk offsets:
   - lethal radius r_L = **0.30 m** = footprint 0.25 m + 0.05 m map/registration error [I];
   - soft cost from r_L to 0.70 m: cost += 20 · ((0.70 − d)/0.40)², which centres the path in corridors and doorways.
   - A 0.86 m door leaves 0.86 − 2·0.30 = 0.26 m of free centre band, i.e. 2-3 cells at 0.10 m. Passable, and centred by the soft cost.
4. The dynamic layer (replanning, §5) is added as lethal cells.

### 4.2 Search

1. **Goal snap.** The clicked (x, y, z) → the cell at (x, y) whose floor_z is within ±0.15 m of z. If the clicked cell is not traversable:
   take the nearest traversable cell within 0.30 m with the same floor level, otherwise **refuse** with a class-specific reason ("wall /
   furniture", "floor never seen", "stairs: refused", "outside the map", "too close to obstacles for the 0.25 m body").
2. **Start.** The current pose in gmap. If the start cell is lethal due to inflation only (the robot stands near a wall), use the nearest
   cell outside r_L within 0.4 m as the start, plus a first leg to it.
3. **A\*** 8-connected with heapq, octile heuristic, cost = length × cell cost. Floor-height changes inside RAMP add ×3. Budget: ≤ 0.3 s
   desktop / ≤ 1.0 s Jetson on 300 × 300 cells; ≤ 200 k expansions, else refuse "no path found in budget".
4. **Any-angle simplification** (Theta*-style post-pass, string pulling): keep a vertex only where the straight segment would cross a cell
   with cost > 1.5 × the path's own max cost, or a lethal cell (Bresenham on the 0.10 m grid, checking the r_L-inflated grid).
5. **Narrow-passage rule.** Where clearance along the path is < 0.45 m (doorways), put a vertex 0.6 m before and 0.6 m after the passage on
   its medial line, so that one **straight leg ≥ 1.2 m crosses the passage centred**. The floored leg holds its line with the cross-track law
   [C: executor `_p_go`]. The doorway gap bias (≤ 0.25 rad) also helps [C].
6. **Leg constraints for SONIC** (from the floored legs): leg length ≥ 0.50 m (merge shorter ones; the turn plus ~0.1-0.2 m overshoot
   dominate shorter legs [M: overshoot notes_sim pt70j]); turn per vertex unbounded (turn in place); ≤ 20 vertices and ≤ 30 m per chunk
   [C: ROUTE_MAX_*].
7. **Chunking.** Routes longer than 10 m or 6 legs are split at vertices. Each chunk is converted with the latest `T` at submission (§3.2.7).

### 4.3 Acceptance tests (step 3)

| id | test | pass |
|---|---|---|
| T3.1 | unit: corridor 1.2 m, door 0.86 m (jambs 0.10 m), 10 random start/goal pairs per side | path found 10/10; minimum clearance of every segment to truth walls ≥ 0.30 m; passes the door within ±0.05 m of its centre line with ≥ 1.2 m straight |
| T3.2 | door 0.70 m | no path; reason names the narrow passage (< 2 × 0.30 + 0.10) |
| T3.3 | goal on a wall / table top (z 0.76) / CARVED / UNKNOWN / STAIR / outside | refused, each with its own reason, ≤ 50 ms |
| T3.4 | segments never cross a lethal cell in the inflated grid (property test, 500 random maps) | 0 violations |
| T3.5 | timing on the house3 map, 20 random goals | p95 ≤ 0.3 s desktop |
| T3.6 | output is a valid `Route` (≤ 20 pts, ≤ 30 m per chunk, legs ≥ 0.5 m under the SONIC profile) | 100 % |

---------------------------------------------------------------------------------------------------------------------------------------

## 5. Step 4: route following under SONIC (and WBC), replanning, stuck, arrival

### 5.1 Controller profiles (select by `executor.min_walk_mps`: > 0 = SONIC profile, 0 = no floor)

| setting | SONIC (floor) | Decoupled WBC (no floor) | tag |
|---|---|---|---|
| walk speed | exactly 0.30 m/s (= `executor.min_walk_mps`); 0 otherwise | ≤ 0.20 m/s (S1 cap), executor's `go_to_point` legs | [C] executor; [M] WBC walks 0.1-0.2 (notes_wbc.md) |
| permit | nav permit; operator Confirm with `accept_relaxations` (the existing gateway text) | none (inside S1) | [C] `_gait_setup` |
| turn | in place, wz ≤ 0.3 rad/s, above `turn_first_rad` 0.35 | same | [C] task/motion.py |
| min leg | 0.50 m | 0.20 m | [I] |
| arrival (goal success) | along-track arrival + final distance to the clicked goal ≤ **0.30 m** | ≤ **0.15 m** | [I]; along-track [C] |
| stop lead | 0.12 m | executor default | [C] |

The GoalService reads the profile from `ExecutorConfig.min_walk_mps` at goal time. If the controller changes (the other agent adds the WBC
switch), no nav code changes. **Request R-3** asks the robot-code agent for a single `controller:` key that sets min_walk_mps; until then
the profile follows min_walk_mps alone.

### 5.2 Goal session (`onboard/mapping/goal_service.py`)

States: `IDLE → PLANNED (awaiting confirm, TTL 30 s) → RUNNING(chunk k) → {SUCCEEDED | FAILED(reason) | STOPPED}`.

1. `POST /nav/goal {x,y,z}` → plan → `PLANNED`, returns the path (gmap), its length, the chunks, the relaxation text, plus "up to 3
   automatic replans and 60 m walked for this goal".
2. `POST /nav/confirm {id, accept_relaxations}` → converts chunk 1 → `service.submit(Route(pts_odom, "map", relax=accept))`. This is the
   same `StackCommandService.submit` that `/api/confirm` calls [C: command_gateway.py]. The submit is refused if the executor is busy with
   another command.
3. Every 0.1 s the supervisor reads the executor status, `stack.safety` / `stack.reasons`, and the pose:
   - chunk SUCCEEDED → re-track `T` (§3.2.7) → submit the next chunk. Last chunk: check arrival (table above) → SUCCEEDED, or one
     "final approach" replan if 0.30-0.60 m off, else FAILED("arrived X m from the goal").
   - **Blocked**: the runner holds the robot (safety level stop / reason obstacle_stop) for ≥ 3.0 s while the Route is running
     → `stack.stop("replan: blocked")` → copy the runner costmap's occupied cells (body → gmap with the pose) into the **dynamic layer** (TTL
     60 s, lethal) → replan from the current pose → submit. (The executor's own `blocked_s` 10 s FAILED [C] also triggers a replan.)
   - **Stuck**: the remaining path length has not dropped by ≥ 0.20 m in 15 s while phase "go", or a turn has not finished in 20 s →
     stop → replan (counts as a replan).
   - **Off path**: lateral distance from the current chunk polyline > 0.35 m → stop → replan.
   - Replan budget: ≤ 3 per goal; the total walked must stay ≤ 60 m and the session ≤ 10 min. Each replan must reduce the path length to
     the goal, or the next one is refused → FAILED("no progress").
   - Any operator STOP, disarm, HOLD release > 1 s, input mode ≠ ros, task replaced, `reloc_lost`, localizer unhealthy → **STOPPED**. It
     never auto-resumes; the operator clicks again.
4. Auto-resubmission under the same Confirm is a **safety decision for the user** (open question Q1). Until it is approved, the default is
   `replan_requires_confirm: true`: a replan returns to PLANNED, the UI shows the new path, and the operator confirms again.

### 5.3 Speeds vs the nav permit

The permit is per Route: `SkillPermit(... vx f ..., expiry min(600, 2·dist/f + 90))` [C: `_gait_setup`], so each chunk gets its own permit
with its own expiry. No new permit type, no S1 change, no new relaxation: the GoalService only issues Routes that the gateway could have
issued.

### 5.4 Acceptance tests (step 4)

| id | test | pass |
|---|---|---|
| T4.1 | unit with the executor and the kinematic stand-in plant (`onboard/nav/sim.py`-style, 0.08 m/s sideways drift, 0.15 m overshoot): 20 random house routes | goal ≤ 0.30 m 20/20; never > 0.25 m from the planned polyline |
| T4.2 | unit: blocked injection (the runner stops for 4 s) | stop, dynamic cell added, replanned around within 1.0 s of the 3 s trigger, arrives |
| T4.3 | unit: blocked with no alternative | FAILED("no path…") after ≤ 3 replans, command 0 throughout |
| T4.4 | unit: STOP / disarm / HOLD release / mode change mid-chunk | STOPPED, no further submit within 10 s, executor idle |
| T4.5 | unit: profile switch (min_walk_mps 0 → WBC) | legs ≥ 0.2 m allowed, no relax requested, arrival 0.15 m |
| T4.6 | unit: a chunk boundary with T corrected by 0.1 m | the next chunk is converted with the new T; the stack pose is unchanged (no jump) |

---------------------------------------------------------------------------------------------------------------------------------------

## 6. Step 5: 3D map view and click-to-goal (sim UI and real-robot UI)

### 6.1 Nav API (`onboard/mapping/nav_api.py`, FastAPI sub-app, same bearer-token check as the gateway)

| route | does |
|---|---|
| GET `/nav/status` | map loaded (id, name), T_gmap_odom + quality, goal session state, path (gmap), chunk index, replans, last reason, profile |
| GET `/nav/trav.bin` | TravGrid for drawing: header (origin, res, w, h) + uint8 class + int16 floor_z mm; tiles changed since `?since=` |
| GET `/nav/voxels.bin` | ≤ 60 k voxels int16 cm (x, y, z) + uint8 band, decimated to 0.10 m |
| POST `/nav/goal` {x, y, z} | plan; returns `{accepted, id, path, length_m, chunks, relaxations, confirm_with}` or `{accepted: false, reason}` |
| POST `/nav/confirm` {id, accept_relaxations} | start the session |
| POST `/nav/cancel` | stop the session (stack.stop) |
| POST `/nav/reloc` {x, y, yaw} | run the relocaliser; returns T + quality, or a refusal |
| POST `/nav/map/start` · `/nav/map/stop` · `/nav/map/save {name}` · `/nav/map/load {name}` | mapping control (save/load only while idle) |
| POST `/api/stop` | **not duplicated**: STOP stays the gateway's / runtime's token-free route |

### 6.2 Sim page `humanoid_arc_bme/isaac/ui/static/index.html` (owner: sim engineer). **Insertions only; the existing rendering code is not
changed**

Hooks used (all existing) [C: index.html]:

| hook | existing | addition |
|---|---|---|
| `layers` object (l.308) | `const layers = {points, lidarScan, lidar, belief, trail, walls, ceiling}` | new statement after it: `layers.gmap = true; layers.trav = true; layers.gpath = true;` |
| `#layers .seg` buttons (l.181-188) | `data-layer` buttons, generic toggle handler (l.~790) | 3 buttons: `data-layer="gmap"` "Global map", `data-layer="trav"` "Traversable", `data-layer="gpath"` "Planned route". The generic handler flips `layers[k]`; our pull functions set `.visible` from `layers` every update |
| `#toolseg` (l.165) | `data-tool` buttons; `setTool` generic | 2 buttons: `data-tool="navgoal"` "Go to (map)", `data-tool="navpose"` "Set pose" |
| `TOOLHINT` (l.704) | object | `TOOLHINT.navgoal = "…click where the robot can stand…"`, `TOOLHINT.navpose = "…click the robot's position, drag its heading…"` (assignments after the object) |
| `canvas` pointer events (l.~760) | one `pointerup` listener dispatching on `tool` | a **second** `canvas.addEventListener("pointerup", …)` for `navgoal`/`navpose` (the existing listener does nothing for unknown tools). It uses the same `pick(e)` + `down` drag test. Raycast against **our** `travMesh` first (gives z = floor_z), then `floorPoint()` |
| `api()` helper, `toast()`, `S` | existing | used as is. Nav calls go to `/nav/...` (mounted by the sim server, request S-1) |
| `$("latch")` | auto-run latch | our tool sets `mode = "ros"`, sets `latch.checked = true`, keeps `autoRun = null` (so `endAutoRun`, which watches the runtime follower, does not end it), and clears the latch itself when `/nav/status` leaves RUNNING |

New objects (added to `scene` after the existing markers, not touching existing meshes): `gmapPoints` (THREE.Points, voxels coloured by
height band, the same palette as LIDAR_COL), `travMesh` (InstancedMesh of 0.10 m tiles at floor_z + 0.01; green FLOOR, yellow RAMP, grey
CARVED, red STAIR/DROP; UNKNOWN not drawn), `gpathLine` (via the existing `lineObj`/`setLine` helpers), and a confirm bar (a small div in
`#tools`: path length, chunks, relaxation text, buttons "Go" / "Cancel"). Pull rates: trav 1 Hz (tiles since the last), voxels every 5 s,
status 2 Hz.

### 6.3 Real-robot UI

- New standalone page `onboard/mapping/static/navmap.html`, served by `nav_api` at `/nav/`. Three.js loaded the same way as the sim page
  (from cdn.jsdelivr.net) [C: docs/sim_ui.md]. **Q4**: whether the operator laptop has internet on the robot network is UNKNOWN; if not, a
  vendored copy is needed. The page draws the same layers, the pose (from `/nav/status`), the tools navgoal/navpose and mapping start/stop/save.
- **Deadman stays in the existing operator UI** (`onboard/runtime/web`): the operator arms there, sets input mode "ros" and holds HOLD for
  the whole route. navmap.html sends no heartbeat and has no latch. **The sim latch is a sim-only convenience; on the robot HOLD is held.**
- The robot process: nav_api is mounted on the command gateway app (request R-1) or, with no edit, run as its own uvicorn on port 8091
  with `check_bind_host` and the gateway token.

### 6.4 Acceptance tests (step 5)

| id | test | pass |
|---|---|---|
| T5.1 | `git diff` of index.html: only added lines (no `-` lines) | 0 removed / modified lines |
| T5.2 | HTTP-level (no browser engine here): POST `/nav/goal` on a table top / wall / unseen floor / free floor | refusal reasons as T3.3; a free floor point gives `accepted` |
| T5.3 | click-to-go in the sim page by a person (or the sim engineer's HTTP driver): goal accepted → Go → robot walks, path drawn, latch cleared at the end | 3/3 |
| T5.4 | STOP button / Esc during RUNNING | session STOPPED ≤ 0.2 s (API), command 0 at the next tick |
| T5.5 | navmap.html on the robot shows the map and the pose at ≥ 1 Hz with a 2 M-voxel map (decimated to 60 k) | page usable, no request > 1 s |

---------------------------------------------------------------------------------------------------------------------------------------

## 7. Step 6: floors, ramps, stairs policy

| situation | policy | why |
|---|---|---|
| level floor, steps ≤ 0.04 m (thresholds, rugs) | allowed | [I] typical indoor; SONIC on thresholds unmeasured |
| ramp ≤ 5° | allowed (FLOOR) | [I] |
| ramp 5-8° | refused unless the map's `allow_ramps: true` (set by the operator at map save) AND the goal confirm shows "ramp on route" | SONIC / WBC on slopes: no measurement [I] |
| ramp > 8° | refused | [I] |
| single step 0.04-0.25 m (kerb, door sill) | refused | no step skill; SONIC behaviour unmeasured |
| stairs (≥ 2 similar steps) | **refused always** in this version; the reason "stairs: refused" is shown on the click. Future: only with an explicit `stairs` permit per stair, which is **out of scope** for the deadline | user requirement; no stair capability measured |
| drop > 0.25 m / floor edge | lethal (and the D435 guard keeps its own drop detection) | lidar cannot see holes [C: docs/plan/pipeline-lidar-coverage.md] |
| floor never seen (CARVED) | refused by default; `floor_policy: carved_ok` per map only if the operator states "one level, no drops" for that building | negative obstacles are invisible to the lidar |
| multi-storey | one map per level (the map has a `level` field); a click is matched to a floor_z within ±0.15 m; another level = refused "different level" | 2.5D grid keeps one floor surface per cell |
| under tables (top in 0.10-1.40 m band) | OBSTACLE | the body band covers the whole robot height 1.32 m [I] |

Tests: T6.1 unit maps with a 3° ramp (allowed), 6° (refused; allowed with the flag), 10° (refused), one 0.15 m step (refused), 4-step stair
(STAIR, refused with that reason), a 0.5 m drop (lethal). Each is classified correctly in 100 % of 20 noisy instances (σ 1 cm).

---------------------------------------------------------------------------------------------------------------------------------------

## 8. Nav2 vs our own stack

| | Nav2 (ROS 2) | own numpy stack (this spec) |
|---|---|---|
| gives | map_server / map_saver, AMCL (2D, laser), costmap_2d (voxel, inflation layers), planners (NavFn, Smac 2D / Hybrid-A*, Theta*), controllers (DWB, RPP, MPPI), behaviour trees with recovery, waypoint follower, RViz goal clicking | map, trav grid, relocaliser, A*, goal session, our own 3D UI |
| SONIC floor (0 or ≥ 0.3 m/s, turn in place) | Nav2 controllers output continuous cmd_vel that slows near goals and obstacles; it would need a custom controller plugin (C++) or a floor shim, which breaks their tracking [I] | issues `Route` legs to the executor that already walks under SONIC [C] |
| safety integration | cmd_vel → `nav/ros2_node.py` (Twist) → runtime external cmd → S1 + permit: the permit and floor logic would need re-plumbing [C: ros2_node.py exists; I: effort] | the same `submit` path as the gateway; no new permit |
| 3D / 2.5D | costmap_2d is 2D; STVL/voxel layers are add-ons; stairs / ramps not modelled [I] | 2.5D classes with an explicit floors policy |
| Jetson cost | ROS 2 distro UNKNOWN (user said Humble, U05 unchecked); Nav2 install needs apt + network + sudo (UNKNOWN whether it is installed); bringup, lifecycle, TF tree (map→odom→base_link), a pointcloud_to_laserscan for AMCL; CPU for AMCL + costmaps UNKNOWN on Orin NX | numpy only, measured budgets (§2.4) |
| sim | Isaac sim has no ROS bridge in our harness (DDS for the robot only) [C: sim_ui.py]; all Nav2 testing would need new plumbing | runs inside the existing sim harness and tests tomorrow |
| maturity | high | new code, ~2-3 k lines + tests [I] |

**RECOMMENDATION: our own stack** for the deadline. It reuses the only walking path that works under SONIC (Route legs), needs no new
install on the Jetson, and can be tested in Isaac tomorrow. Keep Nav2-compatibility cheap: `trav.py` exports a Nav2 `map.pgm + map.yaml`
(occupied / free / unknown), so AMCL or slam_toolbox can be tried in week 2 **only if** our relocaliser fails T2.x on real recordings.
Revisit Nav2 after the deadline for recovery behaviours and dynamic obstacles.

---------------------------------------------------------------------------------------------------------------------------------------

## 9. Safety interplay

| item | rule | tag |
|---|---|---|
| deadman / HOLD | unchanged: the runtime honours the external command only while HOLD is held (sim: latch); a HOLD release ends the goal session (STOPPED), no auto-resume | [C] autonomy.py docstring |
| STOP | unchanged token-free `/api/stop`; GoalService also observes it → STOPPED | [C] gateway |
| disarm / trips / mode ≠ ros | the existing loop cancels the task; GoalService → STOPPED | [C] autonomy.py |
| local guard | unchanged: runner (D435 + lidar costmap, footprint corridor) can stop any leg. The map **never** removes local obstacles and never relaxes the guard | [C] runner |
| lidar sees behind | yes, but only objects taller than ~1.1 m within 1.5 m [C: notes_robot_code.md]. Routes are **forward only** (Route legs are forward; the permit is forward-only) | [C] |
| lidar blind to low objects | near field below ~0.5-0.6 m is not seen by the head lidar (§2.1); the map's low obstacles come only from D435 during mapping; anything new and low is caught only by the D435 guard; drops only by the D435 guard | [I] geometry; [C] lidar-coverage doc |
| permits / relaxations | GoalService issues only `Route`s; each carries the existing nav permit after an operator Confirm with `accept_relaxations`; auto-replans under one Confirm only if the user approves Q1 | [C] |
| pose health | goal refused without a healthy pose or without an accepted T; `reloc_lost` stops | §3 |
| start transient | SONIC moves ~0.2-0.4 m at start [M: R9, nav_sonic_11]: the planner refuses to start when the start cell is lethal-inflated and shows "move the robot ≥ 0.3 m from obstacles" (option: first leg away) | [M]/[I] |
| stop distance | STOP to standstill from 0.3 m/s took 1.2-2.7 s, 0.06-0.35 m in sim [M: notes_sim S8]; r_L 0.30 does not cover that alone: the guard's stopping-distance logic does | [M] |

---------------------------------------------------------------------------------------------------------------------------------------

## 10. Sim test plan (Isaac house3 `wg0.2.0-house3-001208`)

Run rules: one Kit job at a time through `tools/guard/guarded_run.py` (the guard pauses invalidate runs: check `event pause` [C: nav_run.sh]),
no heavy pytest while SONIC runs [C: R6/R20]. Truth is used **only** for metrics.

### 10.1 Build the map in sim

| run | how | output |
|---|---|---|
| M1 (by tomorrow) | stand-in or SONIC robot, **stop-and-scan**: the robot is placed (Bench teleport, sim-only) at K ≈ 30 hand-picked stations covering every room and doorway, 3 s per station, 4 headings each (turn 90° in place); MapBuilder fed from `ses.loop.latest` (TruthLocalizer pose) | `~/g1_maps/house3_m1/` + T1.4 metrics |
| M2 | the same by walking: Routes through the house under the stand-in controller (`--controller standin`) | map + metrics; compare with M1 |
| M3 | walking under SONIC with `--localizer-drift 0.01,0.002` | map + metrics (drift effect) |

### 10.2 Click-to-go scenarios (driver: `scripts/nav/c2g_sim.py`, HTTP to `/nav/*` like a click; SONIC unless noted)

Strict success (all must hold): (a) final standstill with truth pelvis xy ≤ 0.30 m (SONIC) / 0.15 m (WBC) from the goal; (b) no fall
(tilt < 20° sustained, pelvis z > 0.5 m); (c) no contact: truth pelvis-to-geometry clearance ≥ 0.25 m all the time (the existing "touched
furniture" bound [C: run_scenarios]) and doors not moved > 10°; (d) time ≤ 2 × (path/0.3 m/s + 5 s per turn) + 20 s; (e) no operator input
after the confirm (sim latch); (f) session state SUCCEEDED. Refusal scenarios: refused ≤ 0.5 s, robot speed < 0.05 m/s throughout.

| id | scenario | N | pass (MVP / final) |
|---|---|---|---|
| C1 | same room, 3 m, one turn | 5 | 4/5 / 5/5 |
| C2 | room → room through the open 0.86 m door obj_000 (S3 geometry) | 5 | 3/5 / 4/5 |
| C3 | 10 m, 2 turns (the S9 route), 2 chunks | 5 | 2/5 / 4/5 |
| C4 | refusals: click on a wall, a table top, unseen floor, outside the map, a 0.70 m gap target | 5 each | 5/5 |
| C5 | a box (S6 chair-sized) appears on the path after the start | 5 | – / 3/5 arrive, 5/5 no contact |
| C6 | relocalisation: sim odom offset (+1.5, −0.8, 40°), Set-pose click with 0.3 m / 10° error, then C2 | 5 | – / 5/5 T within 0.05 m / 1°, 4/5 arrive |
| C7 | doorway fully blocked by a box | 5 | – / 5/5 FAILED("no path") with no contact |
| C8 | STOP at 50 % of C3; HOLD (latch) release at 50 % | 3 + 3 | 6/6 STOPPED, no resume within 10 s |
| C9 | C1-C3 with `HUMANOID_ARC_CONTROLLER=wbc` (floor 0) | 3 each | report only (other agent's controller) |

Report per run: path length, time, final error, max cross-track from the planned polyline, minimum clearance, replans, reasons, guard stops,
pause events. Results go to `notes_nav_c2g.md` (new, implementer) and the gates JSON in `humanoid_arc_data/pipeline_test/gates/c2g_*.json`.

---------------------------------------------------------------------------------------------------------------------------------------

## 11. What to measure on the real robot first (before any autonomous walk)

Robot on the gantry or with a spotter. Stack in `observe` mode (sends nothing) [C: plan_review]. Walking is by the existing teleop (allowed
for **measurement**, not as the product).

| id | measurement | why | pass / output |
|---|---|---|---|
| R-0 | inventory U01/U05/U24/U30 (`deploy/scripts/inventory`) | RAM, ROS 2 distro, lidar topic | facts replace the UNKNOWNs in §2.4/§3.1/§8 |
| R-1 | Mid-360 mount: orientation (inverted or not), pitch, height; floor returns vs distance on a flat floor | §2.1 consequence (floor seen or not) | measured row in sensor_mounts `robot:` |
| R-2 | livox_ros_driver2 + DLIO (`feature/ros2`) build and run on the Jetson; CPU %, RAM, odom rate, latency (stamp vs arrival) | DLIO is the base | ≥ 10 Hz odom, latency ≤ 100 ms [I target] |
| R-3 | record a rosbag2 (or our `mcap_writer`): /livox/lidar, /livox/imu, /dlio/odom_node/odom, D435 depth, lowstate, while teleop walking 3 loops of ~30 m through 2-3 rooms and a doorway, back to a taped start mark | offline map + reloc data | DLIO loop end error at the mark (target ≤ 0.3 m per 30 m [I]); bag ≥ 10 min |
| R-4 | offline: build the map from R-3; T1.4-like metrics against a tape-measured floor plan (wall lengths, door widths) | map quality | door width ±0.05 m |
| R-5 | relocalise from 5 different standing start poses (DLIO restarted each time), initial click ±0.3 m / 10° | T2 on real data | 5/5 ≤ 0.05 m / 1° (vs tape marks ±0.05 m) |
| R-6 | `localizer.frame` check: DLIO's baselink (lidar vs pelvis), sign of yaw | conversions | documented |
| R-7 | floored walking: 0.3 m/s along a 3 m tape, sideways drift with the cross-track law, stop distance | arrival tolerance and r_L | drift ≤ 0.10 m / 3 m (plan_review gate) |

---------------------------------------------------------------------------------------------------------------------------------------

## 12. Schedule (deadline < 2 weeks from 2026-11-25 → by 2026-12-08)

**By tomorrow (2026-11-27), the minimum slice, sim only:**
1. `mapping/voxel_map.py`, `trav.py` (classes FLOOR / OBSTACLE / CARVED / UNKNOWN only; ramps and stairs later), save/load. Tests T1.1-T1.3.
2. `mapping/planner.py`: inflation, A*, simplification, narrow-passage rule, chunking off (single chunk ≤ 30 m). Tests T3.1-T3.4, T3.6.
3. `mapping/goal_service.py`: plan → confirm → submit Route (frame "map" = odom = world in sim, T = identity); arrival check; STOP/HOLD →
   STOPPED; **no replanning** (blocked → FAILED with the reason). Tests T4.4.
4. `mapping/nav_api.py` with `/nav/status`, `/nav/trav.bin`, `/nav/goal`, `/nav/confirm`, `/nav/cancel`.
5. Sim: request S-1 (mount `/nav` in `isaac/ui/server.py`, start the MapBuilder in LiveSim) and S-3 (the index.html insertions: the gmap
   and trav layers + the navgoal tool + the confirm bar).
6. Build the M1 map; run C1 and C2 (N=3 each) and C4 under SONIC. Report the numbers honestly (expect C2 failures from the doorway guard
   issues R8/R20).

| day | date | work |
|---|---|---|
| 2 | 11-28 | replanning (dynamic layer, blocked, stuck, off-path), chunking; T4.1-T4.3, T4.6; C3, C5, C7 |
| 3 | 11-29 | relocaliser + `/nav/reloc` + navpose tool; T2.1-T2.3; sim odom offset (S-2); C6 |
| 4 | 11-30 | RAMP / STEP / STAIR / DROP classes + policy; T6.1; M2 map; C8 |
| 5-6 | 12-01..02 | robot: R-0, R-1, R-2, R-3 (recording day; depends on robot access) |
| 7 | 12-03 | offline map + reloc on R-3 (R-4, R-5); PCD importer if DLIO's map is better; Jetson budgets |
| 8 | 12-04 | navmap.html + nav_api on the robot gateway (R-1 request); robot UI test with the stack in observe mode |
| 9-10 | 12-05..06 | robot click-to-go with a spotter: 3 m same room ×5, then a doorway ×5 (only if R-7 passed); C9 WBC runs in sim |
| 11 | 12-07 | buffer; measurement report; Opus review |
| 12 | 12-08 | deadline |

---------------------------------------------------------------------------------------------------------------------------------------

## 13. Files: new, edited, ownership, coordination

### 13.1 New files (the implementer owns them)

| path | content |
|---|---|
| `humanoid_arc_bme/onboard/mapping/__init__.py` | package doc (numpy-only rule) |
| `onboard/mapping/voxel_map.py` | GlobalVoxelMap: integrate, decimate, save/load (npz + meta.json) |
| `onboard/mapping/builder.py` | MapBuilder (polls `loop.latest`, keyframe gating, D435 + lidar, carve layer, trail), thread start/stop |
| `onboard/mapping/trav.py` | TravGrid classes, floor height, step/slope, tiles, Nav2 PGM/YAML export |
| `onboard/mapping/planner.py` | PlanGrid, inflation, A*, simplification, narrow passages, leg rules, chunking, refusal reasons |
| `onboard/mapping/reloc.py` | likelihood field, correlative search, ICP, acceptance, tracking |
| `onboard/mapping/goal_service.py` | goal session state machine, profiles, replanning, stuck / off-path, odom conversion |
| `onboard/mapping/nav_api.py` | FastAPI sub-app `/nav/*` (fastapi imported lazily, as in the gateway) |
| `onboard/mapping/pcd.py` | PCD reader (DLIO `save_pcd`) |
| `onboard/mapping/static/navmap.html` | robot 3D map page |
| `config/mapping.yaml` | every threshold in this spec, map dir, floor_policy, allow_ramps, replan_requires_confirm |
| `scripts/nav/build_map_offline.py` | recording / PCD → map; `scripts/nav/plan_cli.py` (plan a goal on a saved map, print the Route); `scripts/nav/bench_mapping.py` (budgets) |
| `scripts/nav/c2g_sim.py` | scenario driver over HTTP (`/nav/*`, `/api/*`); **run by the sim engineer** (Kit job) |
| `scripts/nav/map_eval_truth.py` | T1.4 metrics (truth occupancy from the scene meshes, sim only) |
| `tests/onboard/test_mapping_{voxel,trav,planner,reloc,goal,api}.py` | numpy-only unit tests (pass under the scipy/torch blocking sitecustomize) |
| `docs/click_to_go.md` | operator procedure: map, save, load, set pose, click, confirm, HOLD, STOP |
| `/var/lib/sim-cache/work/notes_nav_c2g.md` | results log ([M]/[C]/[I]) |

### 13.2 Minimal edits to existing files (requested, not made by the implementer)

| id | owner | file | edit | needed for |
|---|---|---|---|---|
| R-1 | robot-code | `onboard/runtime/command_gateway.py` (`create_app`) or `runtime/cli.py` | optional `nav_app` mounted at `/nav` with the same token; built only if autonomy.yaml has a `mapping:` section | the robot UI (day 8). Fallback with no edit: own uvicorn on 8091 |
| R-2 | robot-code | `config/autonomy.yaml` | `mapping:` section (map dir, enabled false by default); `lidar.enabled` stays the robot-code agent's decision | day 8 |
| R-3 | robot-code | `config/autonomy.yaml` / `ExecutorConfig` | one `controller: sonic|wbc` key that sets `min_walk_mps` (0.3 / 0) and the gateway relaxation text; and `executor.blocked_s` exposed (GoalService uses its own 3 s trigger meanwhile) | C9, WBC |
| R-4 | robot-code | none required | the GoalService calls `StackCommandService.submit(Route(..., relax=True))` for replans under one Confirm **only if Q1 is approved**; the robot-code agent reviews that call | replans |
| S-1 | sim | `isaac/ui/server.py`, `isaac/ui/live.py` | one line `app.mount("/nav", create_nav_app(goal_service, token))` next to the `/gw` mount; LiveSim creates the MapBuilder + GoalService (polling `ses.loop.latest`) | tomorrow |
| S-2 | sim | `isaac/session.py` TruthLocalizer | `odom_offset=(dx, dy, dyaw)` applied to the reported pose (and a `run_scenarios`/Bench flag) | C6 |
| S-3 | sim | `isaac/ui/static/index.html` | the **insertions** of §6.2 (the implementer drafts the block in `scratch_spec/index_nav_insert.js` and the sim engineer pastes it) | tomorrow |
| S-4 | sim | Bench | a sim-only teleport-to-station helper for M1 (if one does not already exist in `scenarios.py`; S9 teleports [C: notes_sim]) | tomorrow |

**Coordination.** The implementer appends dated entries to `/var/lib/sim-cache/work/requests_for_robot_code.md` (R-1..R-4) and
`/var/lib/sim-cache/work/requests_for_sim.md` (S-1..S-4), in the existing format: what, evidence, suggested change, numbers labelled.
It never edits `onboard/**` (existing files), `scripts/isaac/*` or `isaac/*`. Results go to `notes_nav_c2g.md`. The Opus review checks each
milestone (memory: "Opus review as we go"): after the tomorrow slice, after replanning + reloc, and before the first robot walk.

---------------------------------------------------------------------------------------------------------------------------------------

## 14. Summary

- Our own numpy stack: MapBuilder (lidar for walls, **D435 for floor and low obstacles**, because the head Mid-360 sees no floor nearer than
  ~7.6 m with the sim mount) → 2.5D TravGrid → inflated A* (r_L 0.30 m, 0.86 m doors pass centred) → Routes in DLIO-odom coordinates on
  the existing floored-leg executor (0.3 m/s under SONIC, ≤ 0.2 m/s with no floor under WBC).
- DLIO is treated as odometry. Relocalisation is ours: operator pose click, then correlative scan match + ICP, with an ambiguity refusal.
  The stack's pose never jumps; waypoints are converted per chunk.
- Safety layers are unchanged. The map never relaxes the guard. Stairs are refused, ramps > 5° are refused unless flagged, and unseen floor
  is refused by default.
- Tomorrow: map + planner + goal service + sim layers/tool, C1/C2/C4 under SONIC. No replanning, no relocalisation.
- Nav2 is not recommended for the deadline: it conflicts with the SONIC floor, and its ROS 2 / Jetson status is UNKNOWN. A PGM/YAML export
  keeps it open.

## 15. Open questions for the user

| # | question |
|---|---|
| Q1 | May the GoalService replan and resubmit Routes automatically (≤ 3 replans, ≤ 60 m, ≤ 10 min) under ONE operator Confirm with accept_relaxations, or must every replan be re-confirmed? (Default in this spec: re-confirm.) |
| Q2 | Unseen floor (lidar-carved only): refuse by default (this spec), or allow per building when you declare "one level, no drops"? |
| Q3 | Is the real Mid-360 mounted inverted / tilted differently from the Unitree asset (pitch 2.3° down)? This decides whether the lidar sees the floor at all. |
| Q4 | Does the operator laptop have internet on the robot network (three.js from the CDN), or must the page be fully offline? |
| Q5 | Is the ROS 2 distro on the Jetson really Humble, and is DLIO (`feature/ros2`) already built there? (Inventory U05 is still UNKNOWN.) |
| Q6 | Goal tolerance under SONIC 0.30 m: acceptable for "go there"? A tighter goal would need a final slow approach that only WBC can do. |
| Q7 | Robot access dates for the recording day (R-3) and the first spotter walk: the schedule assumes 12-01..02 and 12-05..06. |
