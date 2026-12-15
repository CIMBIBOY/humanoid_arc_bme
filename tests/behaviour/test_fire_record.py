"""The guard's flight recorder (humanoid_arc_bme/behaviour/fire_record.py): nothing is written without a fire; a fire writes one npz with the
seconds before and after it; the supervisor feeds it from the guard's choke point and a recorder failure never reaches the control tick."""
from __future__ import annotations

import numpy as np

from fakes import make, run, to_sonic
from humanoid_arc_bme.behaviour.fire_record import FireRecorder


def _sup(tmp_path, **kw):
    rec = FireRecorder(tmp_path, **kw)
    sup, ns = make(recorder=rec)
    to_sonic(sup, ns)
    return sup, ns, rec


def test_nothing_is_written_without_a_fire(tmp_path):
    sup, ns, rec = _sup(tmp_path)
    run(sup, ns, 3.0)
    assert rec.written == [] and list(tmp_path.glob("fire_*.npz")) == [] and rec.flush() is None


def test_a_fire_writes_pre_and_post_seconds(tmp_path):
    sup, ns, rec = _sup(tmp_path, pre_s=1.0, post_s=2.0)
    ns.guards[-1].fire_at = ns.clock.t + 1.5
    run(sup, ns, 1.6)
    assert sup.state == "FALL_REFLEX" and rec.written == []          # fired, the post window still running
    run(sup, ns, 2.0)
    (path,) = rec.written
    d = np.load(path)
    t_fire = float(d["t_fire"])
    assert d["guard_e0"].shape == (2,) and str(d["reason"]) == "tilt" and d["q"].shape[1:] == (29,) and d["quat"].shape[1:] == (4,) and d["gyro"].shape[1:] == (3,)
    assert 0.9 <= t_fire - d["t"][0] <= 1.0 + 0.04 and d["t"][-1] - t_fire >= 2.0       # a second before, two seconds after
    before, after = d["t"] < t_fire, d["t"] >= t_fire
    assert np.allclose(d["q_cmd"][before][-1], 0.3)                  # what SONIC sent last before the fire
    assert np.isnan(d["q_reflex"][before]).all() and np.allclose(d["q_reflex"][after][0], 0.1)    # the reflex output from the fire on


def test_guard_e0_is_the_value_at_the_fire_not_after_a_re_arm(tmp_path):
    rec = FireRecorder(tmp_path, post_s=0.5)
    g = type("G", (), {"e0": np.array([0.01, 0.02]), "feat": {}, "stepping": False, "state": "armed"})()
    rec.push(1.0, np.zeros(29), [1, 0, 0, 0], np.zeros(3), None, g, None)
    rec.fired(1.0, "tilt")
    g.e0 = None                                                      # the reflex ended, the guard was re-armed
    rec.push(1.6, np.zeros(29), [1, 0, 0, 0], np.zeros(3), None, g, None)
    assert np.allclose(np.load(rec.written[0])["guard_e0"], [0.01, 0.02])


def test_flush_writes_a_fire_still_being_recorded(tmp_path):
    sup, ns, rec = _sup(tmp_path, post_s=60.0)
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.5)
    assert rec.written == [] and rec.flush() is not None and len(rec.written) == 1 and rec.flush() is None


def test_a_failing_recorder_is_reported_once_and_does_not_stop_the_tick(tmp_path):
    class Broken:
        def push(self, *a):
            raise OSError("disk")

        def fired(self, *a):
            pass

    sup, ns = make(recorder=Broken())
    to_sonic(sup, ns)
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.5)
    assert sup.state == "FALL_REFLEX" and "fire_record" in sup.noted
