from __future__ import annotations
from dataclasses import dataclass, fields, asdict


@dataclass
class NavMapConfig:
    resolution: float = 0.05
    tile_cells: int = 40
    z_min: float = -0.60
    z_max: float = 2.60
    vox_z: float = 0.025
    mount: str = "inverted"            # tag only + default for lidar_floor_primary; never a geometry assumption
    lidar_floor_primary: bool = True   # False (upright sim): floor evidence only from depth points and the trail
    body_origin_height_m: float = 0.788  # body-frame origin height above the floor (pelvis) used when floor_z_under_robot is not given
    sensor_origin_height_m: float = 1.25  # default sensor height above the floor for integrate_posed(frame="sensor") when floor_z_under_robot is not given
    level_max_tilt_deg: float = 20.0      # per-frame floor levelling refuses a fitted floor tilt above this
    level_inlier_tol_m: float = 0.03
    level_min_points: int = 300
    level_min_inliers: int = 200
    lidar_range: tuple = (0.3, 8.0)
    depth_range: tuple = (0.0, 2.0)
    carve_band: tuple = (0.15, 1.40)   # ray height above the robot floor that counts as "seen free in the body band"
    carve_step_m: float = 0.05
    carve_stop_before_hit_m: float = 0.10
    # classification
    floor_min_hits: int = 3
    obs_min_hits: int = 3
    obs_band: tuple = (0.10, 1.40)     # above cell floor
    carve_min: int = 2
    step_max_m: float = 0.04
    drop_m: float = 0.25
    ramp_deg: float = 5.0
    steep_deg: float = 8.0
    raised_m: float = 0.40
    slope_half_window_cells: int = 5
    # policy
    floor_policy: str = "carved_ok"    # "carved_ok" | "refuse"
    carved_cost: float = 3.0
    allow_ramps: bool = False
    # planner
    r_lethal: float = 0.30
    soft_radius: float = 0.70
    soft_gain: float = 20.0
    min_clear_band_m: float = 0.14
    narrow_clear_m: float = 0.45
    edge_rel: float = 0.5              # an obstacle cell whose hit count is below edge_rel x the local peak is blur fringe: not lethal (0 = every obstacle cell is lethal)
    edge_window_m: float = 0.30        # radius in which the local peak hit count is taken
    gap_scan_half_m: float = 0.30      # passage width = median over perpendicular scan lines within +-this along the passage axis
    narrow_standoff_m: float = 0.60
    plan_stride: int = 2
    min_leg_m: float = 0.5
    chunk_max_m: float = 25.0
    chunk_max_pts: int = 20
    goal_snap_m: float = 0.30
    goal_z_tol: float = 0.15
    start_snap_m: float = 0.40
    max_expansions: int = 200000

    def __post_init__(self):
        if self.floor_policy not in ("carved_ok", "refuse"):
            raise ValueError("floor_policy must be carved_ok or refuse")
        if self.mount not in ("inverted", "upright"):
            raise ValueError("mount must be inverted or upright")
        self.carved_cost = max(3.0, float(self.carved_cost))

    @classmethod
    def from_dict(cls, d: dict) -> "NavMapConfig":
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        if "mount" in kw and "lidar_floor_primary" not in kw:
            kw["lidar_floor_primary"] = kw["mount"] == "inverted"
        return cls(**kw)

    @classmethod
    def from_yaml(cls, path) -> "NavMapConfig":
        import yaml
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_dict(self) -> dict:
        return asdict(self)
