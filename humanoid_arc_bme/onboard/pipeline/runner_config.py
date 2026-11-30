"""Value types and configuration of the PipelineRunner: the tick input/output, the safety status and the validated config.

Split out of runner.py so the runner holds only the behaviour. Everything here is re-exported from `runner`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, GraspCandidate, LocalizerEstimate
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.validation import is_num as _is_num

OK, SLOW, STOP = "ok", "slow", "stop"
STAGES = ("pose", "depth", "costmap", "guard", "grasp", "total")
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SafetyStatus:
    level: str                      # "ok" | "slow" | "stop"
    reasons: tuple[str, ...] = ()

    @property
    def stop(self) -> bool:
        return self.level == STOP


@dataclass(frozen=True)
class TickInput:
    stamp: float
    forward_depth: DepthFrame | None
    down_depth: DepthFrame | None
    pose: LocalizerEstimate | None
    roll: float
    pitch: float
    rgb: np.ndarray | None = None
    command: tuple[float, float, float] = ZERO   # (vx, vy, wz)
    lidar: LidarFrame | None = None              # body-frame Livox scan; adds near-field detection only
    self_points: np.ndarray | None = None        # (M, 3) body-frame points on the robot's own arms (sensors/self_model.arm_points); lidar
                                                 # returns within lidar_arm_radius_m of them are the robot itself (an inverted head lidar sees them)


@dataclass(frozen=True)
class TickOutput:
    command_out: tuple[float, float, float]
    safety: SafetyStatus
    clearance: object | None        # ground.ClearanceResult or None
    grasp_candidates: list[GraspCandidate] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    lidar: object | None = None     # lidar.LidarClearance of this tick (None = no usable lidar); .near_observed says if the near field was seen
    stop_detail: dict | None = None  # with obstacle_stop: the limiting source (camera_obstacle | camera_drop | costmap | lidar | memory), every
    #                                  source's distance, the nearest costmap cell (xy, z range, points, n_camera / n_lidar), turn_allowed


@dataclass(frozen=True)
class RunnerConfig:
    hold_ticks: int = 3             # ticks a stop persists after its cause clears
    a_stop: float = 0.3             # placeholder deceleration (m/s^2), see nav/obstacle.py
    d_margin: float = 0.3
    corridor_half_width: float = 0.35
    # How the costmap's nearest obstacle in the corridor is measured. "inflated" (default, unchanged): inflated cells (inflation_radius,
    # 0.30 m) inside |y| <= corridor_half_width, i.e. anything within ~0.65 m of the path counts, and an obstacle BESIDE the robot is reported
    # at the x where its inflation enters the corridor (the 0.2-0.4 m "phantom" in Isaac: walls 0.6 m to the side, nothing ahead).
    # "footprint": raw occupied cells inside |y| <= footprint_half_width_m (body half width + lateral margin), so a side wall is an obstacle
    # only if it is inside the swept body. Less lateral margin: an operator/user decision (docs/door_robot_protocol.md).
    costmap_corridor: str = "inflated"
    footprint_half_width_m: float = 0.37   # 0.27 m body half width (GUESS) + 0.10 m
    # Held object (pick / carry): footprint mode only, while PipelineRunner.set_carry(True) the corridor half width grows by this much (a box held
    # in front with both arms is wider than the body). SIM number to confirm on the robot; 0 = no change. The object's own lidar / camera
    # returns (it is in the sensor view) are NOT removed by this: a request, see the pick REPORT.
    carry_extra_half_width_m: float = 0.10
    # footprint mode only: True = the old reading (cell centre minus inflation_radius 0.30 m, i.e. a cost-map obstacle stopped the robot ~0.30 m
    # earlier than a camera / lidar one: a wall at raw 0.73 m read 0.43 = d_stop). False (default, 2026-11-28) = the cell's near edge as the
    # distance from the body axis, the same reference as the camera and lidar terms and the stage's d_stop / hard floor.
    footprint_subtract_inflation: bool = False
    # 2026-11-28 (operator decision after the Isaac click-to-go review): False (default) = the stop distance comes from the LIDAR and the cost map
    # (built from lidar points, with the 30 s memory) only. The camera still fits the floor / gates ground_ok and is used in approach mode, but its
    # obstacle and drop distances and its points are NOT used for stopping or mapping (the camera produced phantom stops at 0.32-0.43 m).
    # True = the old fusion (camera corridor + camera points in the cost map). NOTE False means no camera drop / step detection.
    camera_obstacles: bool = False
    # Costmap only: points lower than near_body_min_z_m above the fitted floor within near_body_radius_m of the body are not obstacles
    # (Isaac R16: floor-height returns beside the feet, z -0.08..+0.10 m, became a phantom 0.3-0.4 m away). 0 = off (old behaviour).
    # The camera corridor analysis (drops, steps, low objects ahead) is NOT affected.
    near_body_min_z_m: float = 0.0
    # Costmap heights measured from THIS frame's fitted floor plane instead of the IMU-gravity-aligned z: with SONIC's sway the torso
    # camera tilts a few degrees and floor points 0.6-0.7 m away rise above the 0.10 m band (Isaac R17 S3: floor-level points at 0.68 m
    # became an obstacle). False = old behaviour. Without a floor fit this frame the aligned z is used.
    costmap_floor_relative: bool = False
    # Near the body the camera sees every cell every frame: a costmap cell within near_fresh_radius_m counts only if THIS frame put points in
    # it (Isaac R20: the S2/S3 'blocked' stops were cells at |y| 0.33 m, 0.3-0.4 m ahead, with NO points in the current frame - the 1 s
    # decay memory of floor misfits / swinging feet, body-fixed while the robot moves). 0 = off (old behaviour).
    near_fresh_radius_m: float = 0.0
    # local avoidance / replan painting only see cells re-observed within this many seconds (0 = the whole memory, old behaviour). The cost map is a body-frame grid with decay_s memory that is
    # NOT moved with the robot: while walking and swaying, old cells smear (p42: 59% of cells near a 0.3 m box were >0.2 s old and formed 0.6 m streaks). 2026-11-29, sim only so far.
    avoid_fresh_s: float = 0.0
    near_body_radius_m: float = 0.6
    # Costmap only, the WHOLE map (Isaac X7 / R22 a: the floor phantom moved just outside the 0.6 m band, cells at (0.525, +-0.325) with
    # points z -0.07..+0.12 above the fitted floor): a cell is an obstacle only if a point in it stands at least this high above the floor
    # (with costmap_floor_relative: min of the fitted-floor and the IMU-aligned height, so a misfit of either alone does not lift floor
    # points). <= 0.14 so a 0.15 m box still stops the robot. 0 = off: the costmap's own 0.10 m band (old behaviour). The camera corridor
    # analysis (drops, steps, low objects) is NOT affected.
    costmap_min_obstacle_z_m: float = 0.0
    # Sim P4 click-to-go: under SONIC the arms hang forward and the down camera sees the robot's own hands at 0.22-0.33 m ahead, 0.2-0.33 m to
    # the side, 0.61-0.68 m above the floor (7/10 trials stopped 'no motion'). camera_self_box = (x_min, x_max, y_half, z_lo, z_hi), body
    # frame, z above the floor: depth points inside it are the robot's arms (camera clearance AND costmap). A REAL obstacle inside the box is
    # not seen by the camera (e.g. a table edge 0.4-0.9 m high within 0.45 m); the lidar guard and the arm skeleton mask are separate.
    # None = off (old behaviour); autonomy.yaml turns it on.
    camera_self_box: tuple | None = None
    # Floor-fit gate hysteresis (sim c2g 2026-11-28): fail closed after ground_fail_ticks consecutive failed fits, recover after
    # ground_recover_ticks good ones; 1 / 1 = the old behaviour (at once). A tick inside the grace uses the last good distance minus
    # 0.5 m/s * elapsed (<= 0.5 s). The fit thresholds are NOT relaxed.
    ground_fail_ticks: int = 1
    ground_recover_ticks: int = 1
    # LIDAR self-hit side bands (sim c2g g1-g3: the lidar sees SONIC's own hands 0.30-0.38 m ahead, 0.14-0.27 m to the side, z 0.6-1.36):
    # ((x_min, x_max, y_inner, y_outer, z_min, z_max), ...) body frame, z above the floor, applied to |y| on BOTH sides, lidar points
    # only. Never the centre line: y_inner >= 0.10. () = off (old behaviour); autonomy.yaml sets the hand band.
    lidar_self_bands: tuple = ()
    camera_arm_radius_m: float = 0.0  # depth-camera points within this of the arm skeleton (TickInput.self_points) are the robot itself
    #                                   (Isaac X7 R22 b: a stop on a cell at hand height, 0.43 m off-axis). 0 = off (old behaviour)
    max_range: float = 3.0          # how far ahead the guard camera is trusted; a floor the camera cannot see beyond this reads as a drop edge
    approach_clearance_m: float = 0.12   # approach mode: stop when the RAW nearest obstacle (no robot-radius inflation) is this close (body front ~0.10 m ahead of the pelvis origin; UNMEASURED)
    approach_max_speed: float = 0.06     # approach mode: speed cap (m/s)
    approach_ground_frac: float = 0.12   # approach mode: floor share of the lower band needed to fit the ground (default 0.3). A table
                                         # fills the view near it; the fit's height prior (floor at body-origin height) still refuses a tabletop
    approach_plane_age_s: float = 300.0  # approach mode: reuse the last good floor plane this long when the fit fails (a table fills the view)...
    approach_plane_travel_m: float = 1.0 # ...and only while the robot is within this distance of where it was fitted
    guard_camera: str = "forward"   # "forward" (neck camera) or "down" (down-tilted camera only: set max_range to its real floor look-ahead
                                    # and require_lidar=True, so the Livox covers what the camera cannot see)
    points_max_range: float = 6.0
    points_stride: int = 2
    min_valid_fraction: float = 0.5
    max_events: int = 500
    timing_window: int = 2000
    grasp_max_range: float = 1.5
    memory_ttl_s: float = 30.0      # how long an obstacle that left the camera's view stays remembered
    memory_lateral_margin: float = 0.2
    max_stamp_jump_s: float = 1.0   # larger forward jump of the tick stamp = clock fault -> latched bad_stamp
    max_depth_age_s: float = 0.3    # |tick stamp - depth frame stamp| limit
    # Absolute output envelope; defaults equal config/g1_limits.yaml base_vel_max (a test pins the equality). Not
    # imported from api/safety.py because that module has no default Limits and the yaml needs pyyaml.
    max_vx: float = 0.2
    max_vy: float = 0.1
    max_wz: float = 0.3
    # Turn-in-place exception (see module docstring). PLACEHOLDERS until the footprint is measured.
    turn_clearance_m: float = 0.45  # no inflated-occupied cell within this radius of the body centre
    turn_wz_max: float | None = None  # None -> max_wz / 2
    # Lidar fusion (see module docstring). Lidar only ADDS detection; the camera requirements are unchanged.
    require_lidar: bool = False     # True: a missing/stale/invalid lidar, or an unobserved near field, is a hard stop
    max_lidar_age_s: float = 0.3    # |tick stamp - lidar frame stamp| limit
    lidar_min_near_ground_points: int = 10   # floor returns in corridor x in (0.3, 1.2) needed to call the near field observed
    lidar_min_near_coverage: float = 0.8     # and the fraction of 0.1 m x-bins of that range holding a floor return
    lidar_self_radius_m: float = 0.25  # PLACEHOLDER body exclusion cylinder radius for lidar returns (0 disables), heights 0.05..1.5 m
    camera_self_radius_m: float = 0.0  # body exclusion cylinder for DEPTH-CAMERA points, same shape as the lidar's (0 disables = the behaviour
    #                                    before 2026-11-14). A down-tilted head camera sees the robot's own feet, legs and hands; without the
    #                                    mask they are obstacles 0.1-0.3 m ahead and the robot never moves (found in Isaac: the CPU simulator
    #                                    does not render the robot). UNMEASURED on the robot: set it from recorded frames of the standing and
    #                                    walking robot; an obstacle nearer than this radius is not seen by the camera.
    lidar_h_min: float = 0.10       # obstacle threshold above the ground for lidar returns (m); 0.10 = lidar noise margin
    # The "near field observed" band (floor returns in the corridor at x in lidar_near_x). (0.3, 1.2) assumed a lidar that sees the floor
    # right ahead. The real Mid-360 is INVERTED (user report 2026-11-26): at ~1.24 m with rays down to about -54 deg it first sees the floor
    # ~0.9 m ahead, so (0.3, 1.2) can never reach the coverage and the near field always reads unobserved (with require_lidar: a hard
    # stop). Set the band from the mount geometry (sensors/lidar_mount_check.floor_start_m; autonomy.yaml).
    lidar_near_x: tuple = (0.3, 1.2)
    lidar_waist_correct: bool = True  # the stack re-expresses lidar points with the measured waist (sensors/self_model.waist_correct): the
    #                                    lidar is on the torso, the extrinsic is for the waist at zero (autonomy.yaml true; default True since 2026-11-28)
    camera_waist_correct: bool = True  # the stack re-expresses the DEPTH CAMERA pose with the measured waist (stack._camera_in_body): the camera
    #                                    is rigid with the torso, roll/pitch come from the pelvis IMU, the extrinsic is for the waist at zero. Without it
    #                                    a leaning torso tilts the fitted floor (sim 2026-11-28: up to 18.8 deg -> ground_not_ok flapping). With it ON, missing /
    #                                    non-finite / stale joint state drops the depth frame for the tick (fail closed: no_down_depth, speed cap 0)
    lidar_arm_radius_m: float = 0.0  # mask lidar returns within this of TickInput.self_points (the robot's arms). 0 = off (the old
    #                                  behaviour). Needed with the inverted lidar, which looks down onto the hands (autonomy.yaml 0.10)

    @property
    def turn_wz(self) -> float:
        return self.max_wz / 2.0 if self.turn_wz_max is None else float(self.turn_wz_max)


def _validate_cfg(c) -> None:
    """Every knob is checked here (the guard is built from them): NaN a_stop would disable the speed cap, NaN
    hold_ticks the sticky stop. Raises ValueError naming the knob."""
    if not isinstance(c, RunnerConfig):
        raise ValueError("cfg: expected a RunnerConfig")
    if not (_is_num(c.avoid_fresh_s) and 0.0 <= c.avoid_fresh_s <= 5.0):
        raise ValueError("avoid_fresh_s: 0..5 s")
    if not (_is_num(c.near_fresh_radius_m) and 0.0 <= c.near_fresh_radius_m <= 1.0):
        raise ValueError("near_fresh_radius_m: 0..1 m")
    if not (_is_num(c.near_body_min_z_m) and 0.0 <= c.near_body_min_z_m <= 0.14) or not (_is_num(c.near_body_radius_m) and 0.0 < c.near_body_radius_m <= 1.0):
        raise ValueError("near_body_min_z_m: 0..0.14 m (a 0.15 m box must still stop the robot), near_body_radius_m: (0, 1] m")
    if c.costmap_corridor not in ("inflated", "footprint"):
        raise ValueError(f"costmap_corridor: inflated | footprint, got {c.costmap_corridor!r}")
    if not _is_num(c.footprint_half_width_m) or not 0.2 <= c.footprint_half_width_m <= 1.0:
        raise ValueError("footprint_half_width_m: must be in [0.2, 1.0]")
    if not _is_num(c.carry_extra_half_width_m) or not 0.0 <= c.carry_extra_half_width_m <= 0.5:
        raise ValueError("carry_extra_half_width_m: must be in [0, 0.5]")
    if not isinstance(c.footprint_subtract_inflation, bool):
        raise ValueError("footprint_subtract_inflation: bool")
    if not isinstance(c.camera_obstacles, bool):
        raise ValueError("camera_obstacles: bool")
    pos = ("a_stop", "corridor_half_width", "max_range", "points_max_range", "grasp_max_range", "memory_ttl_s",
           "max_stamp_jump_s", "max_depth_age_s", "max_lidar_age_s", "lidar_h_min", "max_vx", "max_vy", "max_wz", "turn_clearance_m")
    for n in pos:
        v = getattr(c, n)
        if not _is_num(v) or v <= 0.0:
            raise ValueError(f"{n}: must be a finite number > 0, got {v!r}")
    if not _is_num(c.approach_ground_frac) or not 0.0 < c.approach_ground_frac <= 1.0:
        raise ValueError(f"approach_ground_frac: must be in (0, 1], got {c.approach_ground_frac!r}")
    for n in ("approach_clearance_m", "approach_max_speed", "approach_plane_age_s", "approach_plane_travel_m"):
        v = getattr(c, n)
        if not _is_num(v) or v <= 0.0:
            raise ValueError(f"{n}: must be a finite number > 0, got {v!r}")
    if c.camera_self_box is not None:
        b = c.camera_self_box
        if not (isinstance(b, (tuple, list)) and len(b) == 5 and all(_is_num(v) for v in b) and b[0] < b[1] and b[2] > 0 and b[3] < b[4]
                and b[1] <= 0.6 and b[2] <= 0.5):
            raise ValueError("camera_self_box: (x_min < x_max <= 0.6, 0 < y_half <= 0.5, z_lo < z_hi)")
        if not (b[3] >= 0.15 and b[3] > c.costmap_min_obstacle_z_m):
            raise ValueError("camera_self_box: z_lo >= 0.15 m and above costmap_min_obstacle_z_m (a box standing on the floor keeps a visible strip)")
    from humanoid_arc_bme.onboard.nav.self_bands import parse_bands
    parse_bands(c.lidar_self_bands)
    for n in ("ground_fail_ticks", "ground_recover_ticks"):
        v = getattr(c, n)
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            raise ValueError(f"{n}: an integer 1..5 (ticks), got {v!r}")
    nx = c.lidar_near_x
    if not (isinstance(nx, (tuple, list)) and len(nx) == 2 and _is_num(nx[0]) and _is_num(nx[1]) and 0.0 <= nx[0] < nx[1]):
        raise ValueError(f"lidar_near_x: expected (lo, hi) with 0 <= lo < hi, got {nx!r}")
    if not (_is_num(c.costmap_min_obstacle_z_m) and 0.0 <= c.costmap_min_obstacle_z_m <= 0.14):
        raise ValueError("costmap_min_obstacle_z_m: 0..0.14 m (a 0.15 m box must still stop the robot)")
    for n in ("d_margin", "memory_lateral_margin", "lidar_self_radius_m", "camera_self_radius_m", "lidar_arm_radius_m", "camera_arm_radius_m"):
        v = getattr(c, n)
        if not _is_num(v) or v < 0.0:
            raise ValueError(f"{n}: must be a finite number >= 0, got {v!r}")
    if c.turn_wz_max is not None and (not _is_num(c.turn_wz_max) or not 0.0 < c.turn_wz_max <= c.max_wz):
        raise ValueError(f"turn_wz_max: must be None or a finite number in (0, max_wz], got {c.turn_wz_max!r}")
    if not _is_num(c.min_valid_fraction) or not 0.0 <= c.min_valid_fraction <= 1.0:
        raise ValueError(f"min_valid_fraction: must be in [0, 1], got {c.min_valid_fraction!r}")
    if c.guard_camera not in ("forward", "down"):
        raise ValueError(f"guard_camera: must be 'forward' or 'down', got {c.guard_camera!r}")
    if type(c.lidar_waist_correct) is not bool:
        raise ValueError(f"lidar_waist_correct: must be a bool, got {c.lidar_waist_correct!r}")
    if type(c.camera_waist_correct) is not bool:
        raise ValueError(f"camera_waist_correct: must be a bool, got {c.camera_waist_correct!r}")
    if type(c.require_lidar) is not bool:
        raise ValueError(f"require_lidar: must be a bool, got {c.require_lidar!r}")
    if not _is_num(c.lidar_min_near_coverage) or not 0.0 < c.lidar_min_near_coverage <= 1.0:
        raise ValueError(f"lidar_min_near_coverage: must be in (0, 1], got {c.lidar_min_near_coverage!r}")
    for n, lo in (("lidar_min_near_ground_points", 1), ("hold_ticks", 0), ("max_events", 1), ("timing_window", 1), ("points_stride", 1)):
        v = getattr(c, n)
        if type(v) is not int or v < lo:   # rejects bool, float, NaN, numpy ints
            raise ValueError(f"{n}: must be an int >= {lo}, got {v!r}")
