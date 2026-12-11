"""Object memory: k-of-n confirmation on expected-in-view frames, merging, misses, staleness, the body-frame view."""

import math

from humanoid_arc_bme.onboard.command.resolve import matching
from humanoid_arc_bme.onboard.command.types import Fetch
from humanoid_arc_bme.onboard.perception.object_memory import MemoryConfig, ObjectMemory
from humanoid_arc_bme.onboard.perception.scene import SceneObject

POSE = (0.0, 0.0, 0.0)


def obj(x, y, label="mug", color="red", z=0.8):
    return SceneObject(label, color, 0.9, (x, y, z), 100, None, math.hypot(x, y))


def feed(mem, frames, pose=POSE, t0=1.0, dt=0.2):
    """One frame per element (a list of objects, [] = nothing detected); returns the stamp of the last frame."""
    for i, scene in enumerate(frames):
        mem.observe(t0 + i * dt, pose, scene)
    return t0 + (len(frames) - 1) * dt


def test_k_of_n_two_hits_do_not_confirm_three_of_four_do():
    m = ObjectMemory()
    now = feed(m, [[obj(1.0, 0.0)], [], [obj(1.0, 0.0)]])
    assert m.confirmed(now) == []                           # 2 hits in 3 frames
    now = feed(m, [[], [obj(1.0, 0.0)]], t0=now + 0.2)      # hit, miss, hit, miss, hit
    assert len(m.confirmed(now)) == 1                       # 3 hits in the last 5


def test_the_same_scene_stamp_is_one_frame():
    m = ObjectMemory()
    for _ in range(10):                                     # ten control ticks served the same perception frame
        m.observe(1.0, POSE, [obj(1.0, 0.0)])
    assert m.entries[0].hits == 1 and m.confirmed(1.0) == []


def test_detections_merge_by_label_colour_and_distance_and_average():
    m = ObjectMemory()
    feed(m, [[obj(1.00, 0.0), obj(1.0, 0.0, color="blue"), obj(1.6, 0.0)], [obj(1.04, 0.0)], [obj(0.96, 0.02)]])
    by = {(e.label, e.color, round(e.xyz[0], 1)): e for e in m.entries}
    assert set(by) == {("mug", "red", 1.0), ("mug", "blue", 1.0), ("mug", "red", 1.6)}
    red = by[("mug", "red", 1.0)]
    assert red.hits == 3 and abs(red.xyz[0] - 1.0) < 0.02 and red.first == 1.0 and red.last == 1.4


def test_positions_are_kept_in_the_map_frame():
    m = ObjectMemory()
    feed(m, [[obj(1.0, 0.0)]] * 1, pose=(2.0, 1.0, math.pi / 2))     # one metre ahead of a robot facing +y
    assert [round(v, 6) for v in m.entries[0].xyz[:2]] == [2.0, 2.0]


def test_an_entry_out_of_view_collects_no_misses_and_is_kept_when_the_robot_turns_away():
    m = ObjectMemory()
    now = feed(m, [[obj(1.0, 0.0)]] * 3)
    feed(m, [[]] * 10, pose=(0.0, 0.0, math.pi), t0=now + 0.2)       # looking the other way: nothing is learned about the mug
    (e,) = m.entries
    assert e.misses == 0 and len(m.confirmed(now + 2.2)) == 1


def test_n_misses_in_view_remove_the_entry():
    m = ObjectMemory()
    now = feed(m, [[obj(1.0, 0.0)]] * 3)
    feed(m, [[]] * 4, t0=now + 0.2)
    assert len(m.entries) == 1 and m.entries[0].misses == 4          # still remembered after four
    feed(m, [[]], t0=now + 1.0)
    assert m.entries == []                                           # the fifth miss in view: gone


def test_a_range_outside_the_reliable_view_is_not_a_miss():
    m = ObjectMemory()
    now = feed(m, [[obj(2.5, 0.0)]] * 3)
    feed(m, [[]] * 8, t0=now + 0.2)
    assert m.entries[0].misses == 0


def test_stale_entries_are_not_returned_and_are_purged():
    m = ObjectMemory(MemoryConfig(stale_s=30.0))
    now = feed(m, [[obj(1.0, 0.0)]] * 3)
    assert len(m.confirmed(now)) == 1 and m.confirmed(now + 31.0) == []
    m.observe(now + 40.0, (0.0, 0.0, math.pi), [])
    assert m.entries == []


def test_as_scene_is_the_confirmed_entries_in_the_body_frame_nearest_first():
    m = ObjectMemory()
    now = feed(m, [[obj(1.0, 0.0), obj(1.5, 0.0, color="blue")]] * 3)
    view = m.as_scene(now, (1.0, 0.5, math.pi))                      # the robot walked and turned around: both mugs are now behind it
    assert [o.color for o in view] == ["red", "blue"]
    assert abs(view[1].position_body[0] + 0.5) < 1e-9 and abs(view[1].position_body[1] - 0.5) < 1e-9
    assert [o.color for o in matching(Fetch("mug", "blue"), view)] == ["blue"]       # the command resolver reads it like a camera scene


def test_forget_removes_only_the_named_object_near_the_place():
    m = ObjectMemory()
    now = feed(m, [[obj(1.0, 0.0), obj(1.0, 0.0, color="blue"), obj(1.8, 0.0)]] * 3)
    m.forget("mug", "red", (1.02, 0.0), 0.15)
    assert sorted((e.color, round(e.xyz[0], 1)) for e in m.entries) == [("blue", 1.0), ("red", 1.8)]
    assert len(m.confirmed(now)) == 2
