"""A realtime session never runs faster than the wall clock (G1Sim._pace): a stall leaves it behind, it does not sprint to catch up, because
the runtime's operator deadman and the deploy's view of rt/lowstate would otherwise see simulated time race ahead of wall time."""
from __future__ import annotations

from humanoid_arc_bme.isaac.sim import MAX_CATCHUP_S, G1Sim


class _World:
    def add_physics_callback(self, *_):
        pass


class _Wall:
    """A fake wall clock: sleeping advances it; `stall` makes the wall clock jump without any simulated time passing."""

    def __init__(self):
        self.now, self.slept = 1000.0, 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s
        self.slept += s

    def stall(self, s: float) -> None:
        self.now += s


def make():
    """A realtime sim whose pacing anchor is set by its first step; returns it with the fake wall clock and the anchor's wall time."""
    wall = _Wall()
    sim = G1Sim(_World(), robot=None, realtime=True)
    sim._clock, sim._sleep = wall.clock, wall.sleep
    step(sim, wall)
    return sim, wall


def behind(sim, wall) -> float:
    """Wall seconds elapsed since the anchor minus simulated seconds since it (> 0 = the session is behind the wall clock)."""
    return (wall.now - sim._wall0) - sim.t


def step(sim, wall, work_s: float = 0.0):
    """One physics step: `work_s` of wall time spent computing it, then the pacing."""
    wall.stall(work_s)
    sim.n += 1
    sim.t = sim.n * sim.dt
    return sim._pace()


def test_a_fast_loop_sleeps_to_wall_time():
    sim, wall = make()
    for _ in range(200):
        step(sim, wall, work_s=0.1 * sim.dt)
    assert abs(behind(sim, wall)) < 1e-6 and wall.slept > 0


def test_after_a_stall_simulated_time_does_not_sprint():
    sim, wall = make()
    for _ in range(100):
        step(sim, wall, work_s=0.2 * sim.dt)
    t0, w0 = sim.t, wall.now
    lag = step(sim, wall, work_s=0.5)                                   # a render stall of 0.5 s
    assert lag > MAX_CATCHUP_S and abs(sim.slipped_s - lag) < 1e-9
    for _ in range(200):                                               # afterwards: 1 simulated s takes 1 wall s, not less
        step(sim, wall, work_s=0.2 * sim.dt)
    assert (wall.now - w0) >= (sim.t - t0) - 1e-6
    assert (wall.now - w0) - (sim.t - t0) >= 0.5 - 2 * sim.dt - 1e-6     # the stall was not made up


def test_a_small_lag_is_caught_up_without_slipping():
    sim, wall = make()
    for _ in range(10):
        step(sim, wall, work_s=0.2 * sim.dt)
    step(sim, wall, work_s=MAX_CATCHUP_S / 2)                          # jitter below the catch-up allowance
    assert sim.slipped_s == 0.0
    for _ in range(20):
        step(sim, wall, work_s=0.2 * sim.dt)
    assert abs(behind(sim, wall)) < 1e-6                                 # back in step with the wall clock


def test_simulated_time_never_gains_on_the_wall_clock():
    sim, wall = make()
    marks = []
    for k in range(600):
        step(sim, wall, work_s=(0.3 if k % 97 == 50 else 0.3 * sim.dt))
        marks.append((sim.t, wall.now))
    for i in range(0, 600, 7):                                          # any two steps: simulated progress <= wall progress + the catch-up allowance
        for j in range(i + 1, 600, 13):
            assert marks[j][0] - marks[i][0] <= marks[j][1] - marks[i][1] + MAX_CATCHUP_S + 1e-6
