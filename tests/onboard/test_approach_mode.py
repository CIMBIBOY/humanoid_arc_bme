"""Close approach lets the guard walk nearer; the default is unchanged."""
import math

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, approach


def test_walks_nearer_only_when_switched():
    s = ObstacleStage(None)
    speed_at = lambda d: math.sqrt(2 * s.a_stop * max(0.0, d - s.d_margin))
    assert speed_at(0.6) < 0.3
    approach(s)
    assert speed_at(0.46) >= 0.3 and speed_at(0.40) < 0.3 and s.hard_floor_m == 0.20


def test_the_robot_config_forgets_a_near_point_after_clear_readings():
    """operator 2026-12-14: nothing flagged for a few seconds = the guard lets go, also below 0.40 m."""
    from pathlib import Path

    import yaml

    from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, configure

    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "robot_runtime.yaml").read_text())["obstacle_stage"]
    now, reading = [0.0], [0.32]
    stage = ObstacleStage(lambda *a: reading[0], clock=lambda: now[0])
    configure(stage, cfg)

    def run(seconds):
        got = None
        for _ in range(int(seconds * 20)):
            now[0] += 0.05
            stage._tick += 1
            got = stage._read(1)
        return got

    assert run(1.0) == 0.32
    reading[0] = float("inf")
    assert run(2.0) == 0.32            # still remembered
    assert run(2.0) == float("inf")    # forgotten
