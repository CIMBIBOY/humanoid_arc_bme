# navmap interfaces (implementer A -> implementer B).  Stable: names below will not change.
numpy only (+ stdlib; PyYAML optional). No Kit, no onboard imports. All units metres / radians unless a name says `_deg`.
Frames: `gmap` = saved-map frame; `odom` = current localizer ("map" of the stack) frame. Arrays are indexed `[iy, ix]`.
Inputs are points in the SENSOR or BODY frame plus a FULL pose (position + rotation), or points already in the map frame (no sensor geometry / FOV assumed anywhere).
The yaw-only pose `(x, y, z, yaw)` of `integrate` is DEPRECATED (it drops roll/pitch: R26).

## config.py
`NavMapConfig` (dataclass, all defaults = spec values). `NavMapConfig.from_dict(d)`, `.from_yaml(path)`, `.to_dict()`.
Key fields: resolution 0.05, mount "inverted"|"upright" (tag stored in every map), lidar_floor_primary (True inverted / False upright; upright
floor evidence only from depth points + trail), body_origin_height_m 0.788, floor_policy "carved_ok"|"refuse", carved_cost 3.0 (>=3 enforced),
allow_ramps False, r_lethal 0.30, soft_radius 0.70, min_clear_band_m 0.14 (door >= ~0.74 nominal), narrow_clear_m 0.45, edge_rel 0.5, edge_window_m 0.30, gap_scan_half_m 0.30,
step_max_m 0.04, drop_m 0.25, ramp_deg 5, steep_deg 8, raised_m 0.40, min_leg_m 0.5, chunk_max_m 25, chunk_max_pts 20,
goal_snap_m 0.30, goal_z_tol 0.15, max_expansions 200000.

## mask.py
`SelfHitMask(radius_by_az: ndarray[n], az0=-pi)`; `.filter(points_body) -> points_body` drops points whose horizontal range < radius at their azimuth.
Optional input of `GlobalMap.integrate(mask=...)`. `SelfHitMask.uniform(r, n=72)`.

## voxel_map.py
`GlobalMap(cfg=None)`
- `integrate(points_body (N,3), pose [DEPRECATED yaw-only: drops roll/pitch, see integrate_posed], source="lidar"|"depth", sensor_origin_body=(0,0,0), mask=None, max_rays=2000, floor_z_under_robot=None) -> dict` stats (n_in, n_used, t_ms).
  Body frame is rotated/translated by `pose`; range filter 0.3..8 m lidar, <=2 m depth (cfg). Lidar rays carve the 2D carve layer (cells crossed in the body band,
  counted once per call).
- `integrate_map_frame(points_map (N,3), origin_map (3,), source, floor_z_under_robot, mask=None, max_rays=2000)` same, points already in gmap.
- `add_trail(x, y, floor_z, radius=0.25)` robot footprint = known floor.
- `to_trav() -> TravGrid`; `n_voxels`, `memory_bytes()`, `meta` (dict: map_id, created, mount, resolution, frame "gmap", level_z, notes).
- `save(dir)` -> writes `map.npz` (format_version 1, sparse, compressed, sha256 check) + `meta.json`, atomic (tmp+rename).
- `GlobalMap.load(dir) -> GlobalMap`; raises `MapFormatError(reason)` (corrupt / truncated / wrong version / missing); never mutates anything else (caller keeps its old map).

### Full-pose integration (R26, use this)
- `integrate_posed(points (N,3), position (3,), rotation=None, frame="sensor"|"body", source="lidar"|"depth", sensor_origin=(0,0,0), mask=None, max_rays=2000,
  floor_z_under_robot=None, level=False, up_prior=(0,0,1), floor_anchor="pose"|"ref") -> dict`
  `position` + `rotation` (3x3 | 4x4 | quaternion x,y,z,w | None) = T_map_frame (p_map = R p + t), frame = the one the points are in (sensor: DLIO's lidar pose;
  body: base pose, `sensor_origin` = sensor position in the body). Self-hit mask is applied in the points' own frame. Default floor ref = position z - cfg.sensor_origin_height_m
  (1.25) / - body_origin_height_m (0.788), or the levelled fit; pass `floor_z_under_robot` when known.
  Stats: n_in, n_used, t_ms, integrated, level_status ("off"|"ok"|too_few_points|no_plane|plane_too_small|tilt_exceeds), level_tilt_deg, floor_z_fit, n_floor_inliers.
- `level=True`: per-frame gravity levelling for an UNRELIABLE rotation: rotate by `rotation` (or, if None, by the minimal rotation taking `up_prior` (the up direction in the
  sensor frame, e.g. (0,0,-1) inverted) to +z), fit the frame's dominant floor plane (RANSAC + SVD, `levelling.fit_floor_plane`, robust to walls/boxes, a clearly lower plane wins
  over a table top), rotate so it is horizontal. Gates: cfg.level_max_tilt_deg 20, level_min_points 300, level_min_inliers 200: a refused frame integrates NOTHING (integrated False,
  level_status says why). Levelling cannot recover yaw: it removes the tilt with the minimal rotation, so a residual twist of ~tilt_roll*tilt_pitch/2 (<= ~0.6 deg at 9 deg tilt) remains
  -> prefer a trusted full rotation when DLIO has one. `floor_anchor="ref"` shifts the frame in z so the fitted floor lies at `floor_z_under_robot` (pose z drift).
- `floor_layer_split() -> {"frac", "n_floor_cols", "n_split_cols"}`: fraction of floor-like columns (thin first run) with a second confirmed run 0.05..0.35 m above. Healthy map: ~0.
  Heuristic (low tables / 0.1-0.35 m steps count too); read it on room scenes. To read it from the sim: `gm.floor_layer_split()["frac"]`; > 0.05 = tilt not removed.
- `levelling.py`: `to_rotation`, `rpy_to_rot(roll, pitch, yaw)` (Rz Ry Rx), `quat_to_rot`, `rot_between`, `level_rotation`, `fit_floor_plane`, `tilt_deg`.

## trav.py
Class codes (uint8): UNKNOWN 0, FLOOR 1, OBSTACLE 2, CARVED 3 (floor never seen, lidar rays crossed), RAMP 4, STEP 5, STAIR 6, DROP 7, RAISED 8 (table top / raised surface),
STEEP 9. `CLASS_NAMES`. `classify(floor_z, floor_known, obs_n, carve_n, level_z, cfg) -> (cls, step_m, slope_deg)` shared by map and Scene.
`TravGrid`: attrs `origin_x, origin_y, res, cls (H,W) u1, floor_z f4 (NaN unknown), obs_n u1, carve_n u1, slope_deg, step_m, level_z, meta`.
`.shape`, `.world_to_cell(x,y)->(ix,iy)`, `.cell_to_world(ix,iy)->(x,y)`, `.in_bounds(ix,iy)`, `.class_at(x,y)` (UNKNOWN outside),
`.floor_z_at(x,y)`, `.save(path.npz)`, `TravGrid.load(path)`, `.summary() -> dict`, `.pack(decimate=2) -> bytes` header `<4sfffII` magic b"TRV1", origin_x, origin_y, res, w, h then
u8 class[h*w] then int16 floor_z mm[h*w] (-32768 unknown) (B may use or ignore).

## truth_raster.py  (fallback, tests; tagged meta["source"]="TRUTH-GEOMETRY"; never for metrics)
`Scene(bounds=(x0,y0,x1,y1))`: `.wall(x0,y0,x1,y1)`, `.box(x0,y0,x1,y1,height)`, `.floor_patch(rect, z)`, `.ramp(rect, axis, z0, z1)`, `.stairs(rect, axis, n, rise)`,
`.drop(rect)`, `.unseen(rect)` (CARVED: floor never seen), `.unknown(rect)`, `.door_wall(...)` helper `.wall_with_door(x, y0, y1, door_y0, door_y1)`.
`.rasterise(cfg=None, res=0.05) -> TravGrid`.

## planner.py
`Planner(trav, cfg=None)`; build once per map (+ dynamic layer): distance transform at 0.05 m, A* on 0.10 m stride, string pulling on the 0.05 grid.
`.plan(start_xy, goal_xyz, dynamic_lethal_xy=None, dynamic_radius=0.15, start_yaw=None, min_leg_m=None) -> PlanResult`  (`min_leg_m`: 0.5 SONIC / 0.2 WBC; default cfg.min_leg_m)
`PlanResult` (dataclass): `ok: bool`, `reason: str` (human), `code: str` (machine; see below), `goal_xy` (snapped), `waypoints: list[(x,y)]` (gmap, EXCLUDING start,
including goal), `dense: ndarray (M,2)`, `length_m`, `legs: list[Leg]`, `carved_fraction`, `min_clearance_m`, `narrow: list[dict]` (centre, width_m),
`vertex_turn_clearance_m: list[float]`, `snapped_m`, `t_ms`, `to_dict()` (JSON-safe).
`Leg(a, b, length_m, heading, kind "normal"|"passage"|"approach")`.
Codes: ok, goal_outside_map, goal_wall, goal_raised, goal_unseen_unknown, goal_carved_refused, goal_stairs, goal_step, goal_drop, goal_ramp_refused, goal_steep,
goal_too_close, goal_other_level, start_outside_map, start_blocked, narrow_passage, no_path, budget.
`.clearance_at(x,y) -> float` (m from body centre to nearest lethal cell edge, capped 1.0). `.turn_ok(x,y,radius=0.30) -> (bool, clearance)` (turn-in-place footprint vs the MAP;
needed because sides/rear are blind to live sensors).  `.free_at(x,y) -> bool`.

## routes.py
`MapOdomTransform(x,y,yaw)`: T_gmap_odom (gmap = T * odom). `.odom_to_gmap(xy)`, `.gmap_to_odom(xy)`, `.pose_odom_to_gmap((x,y,yaw))`, `.compose_guess(...)`,
`MapOdomTransform.identity()`, `.to_dict()`. Immutable; replace, never mutate.
`to_chunks(plan, T, start_odom_xy, mode="per_leg"|"chain", max_len=25, max_pts=20) -> list[list[(x,y)]]` odom waypoints per Route. "per_leg" (default, review F1): one
waypoint per Route except legs of kind "passage" are submitted after their approach vertex as their own Route. Each chunk <= max_pts and <= max_len from the previous end.
`route_json(chunk) -> {"waypoints":[[x,y]...], "frame":"map"}` matches POST /api/route body.

## reloc.py
`Relocaliser(trav_or_map, cfg=None)` builds likelihood field from OBSTACLE cells.
`.relocalise(scan_xy_odom (N,2), guess: MapOdomTransform, window_xy=1.0, window_yaw_deg=30, robot_xy_odom=None) -> RelocResult`  (search is over the ROBOT pose: pass the robot's odom xy; `guess` from `guess_from_click`); `RelocResult(accepted, T (MapOdomTransform|None), reason,
inlier_ratio, score_ratio, rms, correction)`. Refuses when ambiguous (score_ratio < 1.25: strongest distinct refined mode), inliers < 0.75 (stricter than spec 0.60, see tests), or result at the window edge. Never raises on bad data.
`.track(scan_xy_odom, current: MapOdomTransform) -> TrackResult(status "ok"|"ignore"|"apply_next"|"lost", T_new, dxy, dyaw_deg, inlier_ratio)`: fine window +-0.3 m/+-5 deg;
corrections <0.03 m/1 deg ignored; <=0.30 m/<=5 deg `apply_next`; else/low inliers `lost` (B counts 3 consecutive).
`guess_from_click(click_gmap (x,y,yaw), robot_pose_odom (x,y,yaw)) -> MapOdomTransform`.
`scan_band_xy(points_odom (N,3), floor_z, lo=0.30, hi=1.80, max_pts=3000, res=0.05) -> (M,2)`.
No pose jump: nothing here changes the stack pose; output is a fixed transform B applies at the next chunk conversion.

## Implementation notes (as built)
- Relocaliser = correlative search (0.10 m/2 deg then 0.025 m/0.5 deg then 0.0125 m/0.125 deg) on a bilinear likelihood field; there is NO separate ICP stage.
- Planner: inflation uses an exact clipped EDT at 0.05 m measured to cell EDGES; passable = d >= r_lethal AND within band/2 of a cell with d >= r_lethal + band/2
  (min_clear_band_m 0.14 -> doors >= ~0.74 m nominal; 0.86 passes, 0.70 refused at every grid phase tested). A* on a stride-2 (0.10 m) grid with soft cost + class cost
  (CARVED x3, RAMP x3); string pulling on the 0.05 grid, a shortcut may not raise class cost (unseen floor) by more than 2 % nor soft cost by more than 50 %.
- Blurred wall edges (R28): `obs_n` is the obstacle likelihood. An OBSTACLE cell whose hit count is below `edge_rel` (0.5) x the local peak count
  (square window `edge_window_m` 0.30 m) is blur fringe and is NOT lethal (the true edge is where the count crosses half the peak; `edge_rel` 0
  restores "every obstacle cell is lethal"). Uniform (sharp) counts have no fringe, so sharp maps behave as before. Non-OBSTACLE blocked classes
  (step/steep/unknown...) stay hard. Verified on synthetic maps blurred by 1 and 2 cells at four grid phases: 0.86 and 0.90 m doors pass, 0.66 and
  0.70 m refuse, anything with a raster gap >= 0.78 passes, < 0.74 refuses.
- `narrow[i].width_m` is measured with sub-cell precision: the perpendicular is the direction (+-30 deg) of the narrowest crossing, the obstacle
  edge on each side is where the bilinear-interpolated occupancy (hit count / local peak) crosses 0.5, and the width is the MEDIAN over scan
  lines within +-`gap_scan_half_m` (0.30) along the passage axis (outermost lines at the door faces are dropped). Not a minimum over cells.
- Narrow passages are only runs with obstacles within 0.6 m on BOTH sides (a corner is not a passage). Leg kind "passage" = A->B straight leg 0.6 m before/after.
- First-leg-away exception: if the start is inside the inflation band, legs[0].kind == "approach" and the leg after it may be < min_leg.
- trav.classify fills one-cell holes in seen floor and uses a 3x3 median of floor_z for step_m (noise); RAISED (> level + 0.40 m flat surface), STEEP (> 8 deg) added.
- Upright mount: floor evidence only from voxels that received depth points (bit 7) or the trail; map.meta["mount"] and TravGrid.meta["mount"] carry the tag.

## GoalService progress measure (walked_m)
`walked_m` (status, `end` event, distance cap) is anchor-based: the anchor pose moves only when the pose has left it by `GoalConfig.walk_deadband_m`
(0.05 m); then the anchor-to-pose distance is added. Localizer jitter of a standing robot never leaves the deadband, so it adds nothing (60 s of
5 mm noise at 20 Hz: < 0.1 m; real 3 m of motion: 3 m +-0.1). A single-tick pose jump >= 1 m re-anchors without counting. `raw_path_m` (status/`end`
event) is the old sum of every pose step, for logging only; no decision uses it. The leg "stuck" rule uses remaining distance to the leg target
(0.20 m improvement per `stuck_window_s`), unaffected by jitter.

## Runner stops, blocked cells, retries (c2g_sonic_m3 follow-up)
- Stop evidence: the gateway status may carry `nearest_cell` (also accepted under `stop.nearest_cell` / `stop_event.nearest_cell`):
  `{"xy": [x, y], "z": [lo, hi], "n_points": n, "frame": "odom"|"gmap"}` (frame defaults to odom). Absent = the old costmap copy is used, but
  only its cells within the disc around the costmap cell nearest the robot.
- A `blocked` stop adds only a disc of `blocked_disc_m` (0.35 m) around that cell, on a 0.10 m grid, at most `blocked_max_cells` (40) cells, minus
  cells within `start_footprint_m` (0.40 m) of the robot and minus cells within `doorway_guard_m` (0.60 m) of a narrow passage (`plan.narrow[].centre`
  of any plan of the session) unless the same stop already happened there twice. If the plan with the added cells fails and the robot moved
  < 0.3 m, the cells of that stop are dropped again and the map-only plan is used (event `blocked_cells_dropped`).
- Blocked cells expire after `blocked_ttl_s` (20 s) or when the robot is > `blocked_far_m` (1.5 m) away (checked before every replan). Floor-missing ("drop")
  cells are not expired.
- Progress rule: "the replan must be >= 0.5 m shorter" only applies when the robot moved >= `moved_min_m` (0.3 m) since the previous plan. Otherwise the same
  plan is retried after `retry_wait_s` (3 s), at most `max_retries` (2) times without counting as a replan (events `replan_retry_wait`, `retry`;
  `Session.retries`); the third try applies the rule. A counted replan resets the retries.
- Persistent obstacle: `persist_stops` (3) stops with the same cause (the sorted stop reasons) within `persist_radius_m` (0.5 m) of the same place
  (reported cell, else the robot) within `persist_window_s` (15 s) end the session FAILED "persistent obstacle at (x, y)" (event `persistent_obstacle`).
  This is checked before the replan cap.
- Agreed gateway fields (robot-code): `status()["nearest_cell"]` = `{xy, z: [zmin, zmax]|null, n_points, frame: "odom" (or "body" on a tick without an accepted pose),
  source: camera_obstacle|camera_drop|costmap|lidar|memory}`, null without an obstacle_stop; the same dict at `status()["guard"]["nearest_cell"]`
  (the reader takes the top-level one, else the guard's). A body-frame cell is rotated into odom with the current yaw. `status()["guard"]` is copied
  into the `replan` / `replan_failed` events (`guard`), together with `jamb` (bool).
- `turn_only` among the stop reasons while the leg phase is "turn" (and `guard.turn_allowed` is not false) does NOT start the blocked timer and never
  replans; in a "go" phase, or with turn_allowed false, it counts as a normal stop.
- Doorway jamb: a stop whose cell is within `doorway_guard_m` (0.6 m) of a narrow passage centre, source camera_obstacle / costmap / lidar, z up to 1 m
  (or unknown) is a jamb in the guard footprint: the replan event says "jamb in footprint" (`detail`, `jamb: true`) and adds no cells (the map already has the wall).
- End reasons for disarm / fault copy the executor message: "disarmed (tilt_limit: 21.3 deg > 20 deg)" instead of "disarmed".
- Executor leg end (`stop_settle`): the executor brakes at the leg end, stays RUNNING in phase `stop_settle` (zero command) until the pose has settled, then
  reports SUCCEEDED ("settled X m from the goal"). The service therefore judges a leg done only on that SUCCEEDED and uses the pose of THAT tick (the settled
  pose) for: the goal tolerance (0.30 m sonic / 0.15 m wbc), the 0.30-0.60 m final-approach replan, and as the start of the next leg (`leg_start_odom`; every
  leg may begin from rest with a turn). While the phase is `stop_settle` the service starts no blocked timer, never replans on stuck / off-path / safety stop, and
  keeps the stuck clock reset (it restarts with the next leg). A `leg_done` event records the settled pose and the executor message.
