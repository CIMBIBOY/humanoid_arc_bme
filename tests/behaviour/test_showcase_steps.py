"""The showcase take's step sequencer and the SIM-ONLY push trigger (no Isaac, no HTTP)."""
from __future__ import annotations

import json
import math

import pytest

from humanoid_arc_bme.isaac import sim_push as SP
from humanoid_arc_bme.isaac.showcase_steps import Step, StatusFile, StepFailed, StepTimeout, run_steps, wait_until


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_wait_until_returns_value_and_times_out():
    c = Clock()
    n = {"i": 0}

    def pred():
        n["i"] += 1
        return "up" if n["i"] == 4 else None
    assert wait_until(pred, 10, "x", poll_s=1, clock=c, sleep=c.sleep) == "up"
    with pytest.raises(StepTimeout, match="not within 3 s"):
        wait_until(lambda: None, 3, "state", poll_s=1, clock=c, sleep=c.sleep)


def test_wait_until_fail_if_ends_at_once():
    c = Clock()
    with pytest.raises(StepFailed, match="fault") as ei:
        wait_until(lambda: None, 100, "walk", poll_s=1, clock=c, sleep=c.sleep, fail_if=lambda: "fault" if c.t >= 2 else None)
    assert not isinstance(ei.value, StepTimeout) and c.t == 2


def ok(_ctx):
    return "fine"


def boom(_ctx):
    raise StepFailed("no")


def timeout(_ctx):
    raise StepTimeout("late")


def bug(_ctx):
    raise KeyError("k")


def test_run_steps_logs_results_and_continues(tmp_path):
    c, lines = Clock(), []
    st = StatusFile(tmp_path / "s" / "status.json")
    steps = [Step("a", "A", ok), Step("b", "B", boom), Step("c", "C", timeout), Step("d", "D", bug), Step("e", "E", ok)]
    tl = run_steps(steps, None, c, st, log=lines.append, wall=c)
    assert [e["result"] for e in tl.entries] == ["ok", "failed", "timeout", "failed", "ok"]
    assert tl.entries[3]["detail"].startswith("KeyError")
    assert tl.ok("a") and not tl.ok("b")
    last = json.loads((tmp_path / "s" / "status.json").read_text())
    assert last["state"] == "done" and last["of"] == 5
    assert (tmp_path / "s" / "status.json.txt").read_text() == "[5/5] Take finished (done)"
    assert any("SHOWCASE 2/5 b failed" in ln for ln in lines)


def test_abort_skips_the_rest(tmp_path):
    seen = []
    steps = [Step("a", "A", lambda _c: seen.append("a")), Step("b", "B", boom, on_fail="abort"), Step("c", "C", lambda _c: seen.append("c"))]
    tl = run_steps(steps, None, Clock(), log=lambda *_: None)
    assert seen == ["a"] and [e["result"] for e in tl.entries] == ["ok", "failed", "skipped"]
    assert tl.entries[2]["detail"] == "after b failed"


def test_status_text_while_running(tmp_path):
    p = tmp_path / "st.json"
    seen = []
    steps = [Step("a", "Doing A", lambda _c: seen.append(json.loads(p.read_text())))]
    run_steps(steps, None, Clock(), StatusFile(p), log=lambda *_: None)
    assert seen[0]["state"] == "running" and seen[0]["text"] == "Doing A" and p.with_name("st.json.txt").exists()


def test_bad_on_fail():
    with pytest.raises(ValueError):
        Step("a", "A", ok, on_fail="retry")


# ----------------------------------------------------------------------------------------------------------- the SIM-ONLY push
def test_push_vector_directions():
    for yaw in (0.0, math.pi / 2, 2.0):
        fx, fy = math.cos(yaw), math.sin(yaw)
        assert SP.push_vector(yaw, "forward", 2.0) == pytest.approx((2 * fx, 2 * fy, 0.0))
        assert SP.push_vector(yaw, "backward", 2.0) == pytest.approx((-2 * fx, -2 * fy, 0.0))
        assert SP.push_vector(yaw, "left", 1.0) == pytest.approx((-fy, fx, 0.0))
        assert SP.push_vector(yaw, "right", 1.0) == pytest.approx((fy, -fx, 0.0))
    with pytest.raises(ValueError):
        SP.push_vector(0.0, "up", 1.0)


def test_push_file_roundtrip_and_refusals(tmp_path):
    f = tmp_path / "push.json"
    pf = SP.PushFile(f)
    assert pf.take() is None
    SP.drop_push(f, "backward", 2.4)
    assert pf.take() == {"dir": "backward", "speed": 2.4} and not f.exists() and pf.take() is None
    SP.drop_push(f, "up", 1.0)
    assert "error" in pf.take()
    SP.drop_push(f, "left", 9.0)
    assert "error" in pf.take()
    f.write_text("{}")
    assert "error" in pf.take()
    f.write_text("not json")
    assert "error" in pf.take() and not f.exists()


# ----------------------------------------------------------------------------------------------------------- scene goals
SCENE = {"rooms": [{"id": "r0", "rect": [0, 0, 6, 4]}, {"id": "r1", "rect": [6, 0, 9, 4]}],
         "objects": [{"id": "t0", "class": "desk", "mobility": "fixed"}, {"id": "t1", "class": "desk", "mobility": "fixed"},
                     {"id": "c0", "class": "clutter", "mobility": "movable", "role": "can", "support": "t0", "room": "r0", "pose": [1.0, 2.0, 0.6]},
                     {"id": "c1", "class": "clutter", "mobility": "movable", "role": "book", "support": "t1", "room": "r1", "pose": [8.0, 1.0, 0.6]},
                     {"id": "c2", "class": "clutter", "mobility": "movable", "role": "cup", "support": None, "room": "r1", "pose": [7.0, 1.0, 0.0]},
                     {"id": "chair", "class": "chair", "mobility": "movable", "support": "t1", "room": "r1", "pose": [7.0, 2.0, 0.0]}]}


def test_pick_target_prefers_another_room():
    from humanoid_arc_bme.isaac.showcase_steps import pick_target, room_of
    assert room_of(SCENE["rooms"], 4.0, 3.0) == "r0" and room_of(SCENE["rooms"], 20, 20) is None
    t = pick_target(SCENE, (4.0, 3.0))
    assert t["id"] == "c1" and t["role"] == "book" and not t["same_room"] and t["support"] == "t1"
    assert pick_target(SCENE, (8.0, 3.0))["id"] == "c0"                   # robot in r1: the other room is r0
    assert pick_target(SCENE, (4.0, 3.0), prefer="c0")["id"] == "c0"
    assert pick_target({"rooms": [], "objects": []}, (0, 0)) is None


def test_ring_goals_start_with_the_robot_side_and_the_sentences_parse():
    from humanoid_arc_bme.isaac.showcase_steps import ring_goals
    from humanoid_arc_bme.onboard.command.grammar import LocalGrammarParser
    parse = LocalGrammarParser().parse
    from humanoid_arc_bme.onboard.command.types import Move, Pick, Place
    g = ring_goals((0.0, 0.0), (5.0, 0.0))
    assert len(g) == 48 and g[0] == pytest.approx((1.0, 0.0)) and all(math.hypot(*p) in (pytest.approx(1.0), pytest.approx(1.2), pytest.approx(0.85)) for p in g)
    assert isinstance(parse("go forward 1 meter"), Move) and isinstance(parse("pick up the can"), Pick) and isinstance(parse("pick up the mug"), Pick) and isinstance(parse("place it on the front"), Place)


def test_push_direction_picks_the_longer_free_run():
    from humanoid_arc_bme.isaac.showcase_steps import push_direction
    rooms = [{"id": "r0", "rect": [0.0, 0.0, 6.0, 4.0]}]
    assert push_direction(rooms, 5.0, 2.0, 0.0)[0] == "backward"          # facing the east wall: back is open
    assert push_direction(rooms, 1.0, 2.0, 0.0)[0] == "forward"
    d, runs = push_direction(rooms, 3.0, 2.0, math.pi / 2)                  # facing north, 2 m of room each way
    assert runs == {"forward": 2.0, "backward": 2.0}
    assert push_direction(rooms, 50.0, 50.0, 0.0)[0] == "backward"


def test_leg_sentences_parse_and_point_at_the_target():
    from humanoid_arc_bme.isaac.showcase_steps import leg_sentences
    from humanoid_arc_bme.onboard.command.grammar import LocalGrammarParser
    from humanoid_arc_bme.onboard.command.types import Move, Turn
    parse = LocalGrammarParser().parse
    turn, move, d = leg_sentences(0, 0, 0.0, 0.0, 4.0)
    assert turn == "turn left 90 degrees" and move == "go forward 2.5 meters" and d == pytest.approx(4.0)
    assert isinstance(parse(turn), Turn) and isinstance(parse(move), Move)
    assert leg_sentences(0, 0, math.pi / 2, 0.0, 1.0)[0] is None                      # already facing it
    assert leg_sentences(0, 0, 0.0, 1.0, -1.0)[0] == "turn right 45 degrees"
    assert leg_sentences(0, 0, 3.0, 0.0, 0.0)[:2] == (None, None)                    # arrived
    assert isinstance(parse(leg_sentences(0, 0, 0.0, -3.0, 0.1)[0]), Turn)             # about 178 degrees: within the grammar's pi


# ---------------------------------------------------------------------------------------------------- where to stand (pure geometry)
def _desk_scene():
    """A room 5 x 4 m; a desk (1.2 x 0.6 m, top 0.75 m) rotated -90 deg at (0.4, 1.9); a mug 0.14 m from its +x edge; a wall-side cabinet."""
    q = [0.7071068, 0.0, 0.0, -0.7071068]
    desk = {"id": "d", "class": "desk", "mobility": "fixed", "pose": [0.4, 1.9, 0.0, *q], "aabb": [[-0.6, -0.3, 0.0], [0.6, 0.3, 0.75]],
            "room": "r", "support": None, "support_surfaces": [{"rect": [-0.6, -0.3, 0.6, 0.3], "z": 0.75, "cover": 1.0}]}
    mug = {"id": "m", "class": "clutter", "mobility": "movable", "role": "mug", "pose": [0.55, 1.5, 0.75, 1, 0, 0, 0], "room": "r", "support": "d"}
    return {"rooms": [{"id": "r", "rect": [0.0, 0.0, 5.0, 4.0]}], "objects": [desk, mug]}


def test_pick_stand_faces_the_object_from_the_open_edge():
    from humanoid_arc_bme.isaac.showcase_steps import pick_stand, pick_target
    sc = _desk_scene()
    t = pick_target(sc, (3.0, 1.0))
    st = pick_stand(sc, t)
    assert st is not None
    # the desk's near edge is east of the mug: the stand is east, looking west, 1.3 m out; the dock point is the stance's reach from the object
    assert st["stand"][0] == pytest.approx(0.55 + 1.3, abs=0.01) and st["stand"][1] == pytest.approx(1.5, abs=0.01)
    assert abs(abs(st["yaw"]) - math.pi) < 0.01
    assert math.hypot(st["dock"][0] - 0.55, st["dock"][1] - 1.5) == pytest.approx(math.hypot(0.42, 0.18), abs=0.01)


def test_pick_stand_none_when_the_object_is_not_near_an_edge():
    from humanoid_arc_bme.isaac.showcase_steps import pick_stand
    sc = _desk_scene()
    sc["objects"][0]["aabb"] = [[-0.6, -0.6, 0.0], [0.6, 0.6, 0.75]]          # a 1.2 m square desk
    centre = {"id": "m", "xy": (0.4, 1.9), "support": "d", "room": "r"}      # in the middle: 0.6 m from every edge, the stance reaches 0.34 m in
    assert pick_stand(sc, centre) is None


def test_place_spot_is_free_and_reachable():
    from humanoid_arc_bme.isaac.showcase_steps import pick_stand, place_spot
    sc = _desk_scene()
    p = place_spot(sc, "d")
    assert p is not None and math.hypot(p[0] - 0.55, p[1] - 1.5) >= 0.15
    assert pick_stand(sc, {"xy": p, "support": "d", "room": "r"}) is not None
