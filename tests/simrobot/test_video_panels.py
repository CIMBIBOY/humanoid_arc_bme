"""video_panels: the pipeline column of the demo video (pure numpy / PIL, no Isaac)."""

import numpy as np

from humanoid_arc_bme.isaac import video_panels as V


def test_costmap_draws_cells_path_and_robot_heading_up():
    # robot at (1, 2) facing +y (yaw 90 deg); an obstacle 1 m straight ahead of it must appear ABOVE the centre
    img = V.costmap_image(400, [(1.0, 3.0)], (1.0, 2.0, np.pi / 2), path=[(1.0, 2.0), (1.0, 4.0)], goal=(1.0, 4.0))
    assert img.shape == (400, 400, 3) and img.dtype == np.uint8
    red = np.argwhere((img[..., 0] > 200) & (img[..., 1] < 80))
    assert len(red) and red[:, 0].mean() < 200 and abs(red[:, 1].mean() - 200) < 6
    cyan = np.argwhere((img[..., 2] > 200) & (img[..., 0] < 100))
    assert len(cyan) and cyan[:, 0].max() <= 200 + 4          # the path runs from the robot upwards


def test_column_has_the_requested_size_with_and_without_data():
    font = V.load_font(17)
    col = V.compose_column(640, 1080, V.state_lines({}), None, None, None, font)
    assert col.shape == (1080, 640, 3) and col.dtype == np.uint8
    cm = V.costmap_image(300, [], (0, 0, 0))
    rgb = np.full((480, 640, 3), 120, np.uint8)
    col2 = V.compose_column(640, 1080, V.state_lines({"task": {"command": "go to the table"}}), cm, rgb, rgb, font)
    assert col2.shape == (1080, 640, 3) and not np.array_equal(col, col2)


def test_state_lines_name_the_command_supervisor_and_detections():
    st = {"task": {"command": "walk forward", "state": "RUNNING", "phase": "walk", "message": ""}, "supervisor": "WALKING", "mode": "teleop",
          "parser": {"mode": "grammar", "source": "local"}, "detections": {"d435": [{"label": "chair", "confidence": 0.8}, {"label": "chair", "confidence": 0.6}]},
          "detector": {"name": "YOLO"}, "truth": {"z": 0.74, "fallen": False}, "safety": {"label": "OFF (grab)"}}
    txt = "\n".join(V.state_lines(st, {"state": "RUNNING"}))
    for w in ("walk forward", "WALKING", "chair", "RUNNING", "YOLO", "safety: OFF (grab)"):
        assert w in txt


def test_fit_text_cuts_to_the_width():
    f = V.load_font(17)
    s = V.fit_text("x" * 200, f, 300)
    assert f.getlength(s) <= 300 and s.endswith("...")


def test_panel_source_gather_is_a_reference_grab_and_render_draws_from_it():
    import types

    import numpy as np

    img = np.full((48, 64, 3), 90, np.uint8)
    live = types.SimpleNamespace(snap={"frame": 7, "state": {"pose": {"x": 1.0, "y": 2.0, "yaw": 0.3}, "truth": {"z": 0.79}},
                                       "images": {"d435_depth": img, "d435_rgb": (lambda: img)}, "cloud": {"scan": [100, 200, 1, 150, 250, 2]}})
    src = V.PanelSource(live, costmap_cells=lambda: [(1.2, 2.1)])
    data = src.gather()
    assert data["state"] is live.snap["state"] and data["images"] is live.snap["images"] and data["frame"] == 7     # nothing computed, nothing copied
    col = src.render(data, 640, 1080)
    assert col.shape == (1080, 640, 3) and col.dtype == np.uint8 and col.std() > 5
    assert np.array_equal(src.column(640, 1080), col)                                                                # the live path draws the same column
