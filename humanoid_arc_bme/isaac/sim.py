"""G1Sim: a world, the simulated G1, its controller link and (optionally) its sensors, advanced in lockstep.

Everything that must happen at the physics rate (publishing rt/lowstate, running the controller, applying rt/lowcmd, sampling the
IMU, the stack's 20 Hz tick) runs in ONE callback before each physics step. That leaves the outer loop free to advance the simulator
the way its sensors need: Isaac's RTX sensors only produce data for a render that happens in the same app update that advances
simulated time, so with sensors one outer step is one lidar slice (several physics steps and one render); without sensors it is one
physics step and nothing is rendered.

Two ways to run the controller side, same messages either way (`lowlevel.py`):
  lockstep   `controller` has `step(LowState, SimState, now) -> LowCmd | None` (the deploy stand-in), called here at the control
             rate. Deterministic and as fast as the machine allows: what sweeps use.
  external   `controller=None`: another process reads rt/lowstate and writes rt/lowcmd through the link (`dds.DdsLink`) at its own
             wall-clock rate, exactly as the real deploy would; pass `realtime=True` so simulated time keeps pace with it.
"""

from __future__ import annotations

import time

from humanoid_arc_bme.isaac.lowlevel import LoopbackLink
from humanoid_arc_bme.isaac.rates import CONTROL_HZ, PHYSICS_HZ


MAX_CATCHUP_S = 0.02     # a realtime session may run this far (simulated s) behind the wall clock and catch up; further behind it slips instead


class G1Sim:
    def __init__(self, world, robot, link=None, controller=None, rig=None, physics_hz: int = PHYSICS_HZ, control_hz: int = CONTROL_HZ,
                 realtime: bool = False):
        self.world, self.robot, self.link, self.controller, self.rig = world, robot, link if link is not None else LoopbackLink(), controller, rig
        self.dt, self.decim = 1.0 / physics_hz, physics_hz // control_hz
        self.realtime, self._wall0 = realtime, None
        self.slipped_s = 0.0                   # realtime: simulated time that was NOT caught up after a stall (the session fell behind the wall clock)
        self._clock, self._sleep = time.perf_counter, time.sleep       # injectable for tests
        self.t, self.n = 0.0, 0
        self.state = self.sim_state = None
        self._last_cmd = None
        self._every: list = []                 # [(period in physics steps, fn)]: called before the physics step that starts each period
        self.step_times: list[float] = []      # wall time of each outer step (physics step, or lidar slice with its render)
        self.steps_per_outer = 1 if rig is None else rig.steps_per_slice(self.dt)
        self.on_frame = None                   # called with (self) after each complete 10 Hz sensor frame
        world.add_physics_callback("g1sim", self._before_physics)

    render_paused = False
    recorder = None                            # isaac.recorder.Recorder: renders its camera on its own frame schedule of simulated time
    cmd_filter = None                          # callable(LowCmd) -> LowCmd applied to each new rt/lowcmd before the motors (sim experiments only)
    _filtered = None

    def every(self, seconds: float, fn) -> None:
        """Call `fn(self)` every `seconds` of simulated time, in the physics callback (exact timing whatever the render cadence)."""
        self._every.append((max(1, round(seconds / self.dt)), fn))

    def prof_snapshot(self) -> dict:
        """Cumulative wall-time accounting (s): callbacks by name, the pacing sleep, the outer steps, the worst lag behind the wall clock."""
        p = self.__dict__.setdefault("prof", {"cb": {}, "sleep": 0.0, "outer": 0.0, "outer_n": 0, "phys_n": 0, "lag_max": 0.0, "render_outer": 0.0, "render_n": 0})
        return {"cb": dict(p["cb"]), **{k: v for k, v in p.items() if k != "cb"}}

    def _before_physics(self, _step_size) -> None:
        prof = self.__dict__.setdefault("prof", {"cb": {}, "sleep": 0.0, "outer": 0.0, "outer_n": 0, "phys_n": 0, "lag_max": 0.0, "render_outer": 0.0, "render_n": 0})
        cb = prof["cb"]
        _pc = time.perf_counter
        for k, fn in self._every:
            if self.n % k == 0:
                _a = _pc()
                fn(self)
                nm = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "fn")
                cb[nm] = cb.get(nm, 0.0) + (_pc() - _a)
        _a = _pc()
        if self.n % self.decim == 0:
            self.state, self.sim_state = self.robot.state(self.t, self.dt * self.decim)
            self.link.write_state(self.state, self.sim_state)
            if self.controller is not None:
                cmd = self.controller.step(self.state, self.sim_state, self.t)
                if cmd is not None:
                    self.link.write_cmd(cmd)
        cmd = self.link.read_cmd()
        fresh = cmd is not None and cmd is not self._last_cmd
        self._last_cmd = cmd
        if cmd is not None and self.cmd_filter is not None:              # e.g. SonicDeploy arm override (X3): applied once per new command
            if fresh or self._filtered is None:
                self._filtered = self.cmd_filter(cmd)
            cmd = self._filtered
        self.robot.apply(cmd, self.t, fresh)
        if self.rig is not None:
            self.rig.sample_imu(self.t, self.dt)
        cb["link+controller+imu"] = cb.get("link+controller+imu", 0.0) + (_pc() - _a)
        prof["phys_n"] += 1
        self.n += 1
        self.t = self.n * self.dt
        if self.realtime:
            _a = _pc()
            lag = self._pace()
            if lag <= 0:
                prof["sleep"] += _pc() - _a
            else:
                prof["lag_max"] = max(prof["lag_max"], lag)
                if lag > 0.05:
                    prof["lag_gt50ms"] = prof.get("lag_gt50ms", 0) + 1
                if lag > 0.1:
                    prof["lag_gt100ms"] = prof.get("lag_gt100ms", 0) + 1

    def _pace(self) -> float:
        """Realtime sessions: hold simulated time to the wall clock. Ahead of it: sleep. Behind it: never sprint to catch up. A stall (a render,
        a busy machine) leaves the session behind; the clocks of everything in it (the runtime's heartbeat deadman, the stack, the deploy's
        view of rt/lowstate) must not see simulated time race ahead of the wall clock, so beyond MAX_CATCHUP_S the wall anchor slips to now and
        the lost time is counted in `slipped_s` (the session's real-time factor is simulated s over wall s; it falls below 1 by what slipped).
        Returns the lag behind the wall clock before the correction (s, > 0 = behind)."""
        now = self._clock()
        self._wall0 = self._wall0 or (now - self.t)
        lag = (now - self._wall0) - self.t
        if lag <= 0:
            self._sleep(-lag)
        elif lag > MAX_CATCHUP_S:
            self._wall0 += lag
            self.slipped_s += lag
        return lag

    def step(self) -> None:
        """One outer step: a physics step (no sensors), or one lidar slice = several physics steps and a render (with sensors)."""
        a = time.perf_counter()
        rec = self.recorder
        rec_due = rec is not None and rec.due(self.t)
        if rec_due:
            rec.before_render(self)
        if self.rig is None or self.render_paused:                      # render_paused: no sensor frames (no ~80 ms render stall) - Bench sets it
            self.world.step(render=rec_due)                               # around the SONIC hold release, where a stall can tip the starting robot
        else:
            self.rig.before_render()
            self.world.step(render=True)
            if self.rig.after_render(self.t) and self.on_frame is not None:
                self.on_frame(self)
        if rec_due:
            rec.after_render(self)
        self.step_times.append(time.perf_counter() - a)
        prof = self.__dict__.setdefault("prof", {"cb": {}, "sleep": 0.0, "outer": 0.0, "outer_n": 0, "phys_n": 0, "lag_max": 0.0, "render_outer": 0.0, "render_n": 0})
        prof["outer"] += self.step_times[-1]
        prof["outer_n"] += 1
        if self.rig is not None and not self.render_paused:
            prof["render_outer"] += self.step_times[-1]
            prof["render_n"] += 1

    def rtf(self) -> float:
        """Real-time factor from the MEDIAN outer-step time: a job the machine guard pauses, or a busy machine, stretches single
        steps by seconds and would make a mean meaningless. With sensors this includes the renders."""
        st = sorted(self.step_times)
        return self.dt * self.steps_per_outer / st[len(st) // 2] if st else float("nan")

    def advance(self, seconds: float, every: float | None = None, fn=None) -> None:
        """Run `seconds` of simulated time; with `every` and `fn`, also call `fn(self)` at that period for the duration."""
        entry = (max(1, round(every / self.dt)), fn) if every and fn is not None else None
        if entry:
            self._every.append(entry)
        end = self.n + round(seconds / self.dt)
        while self.n < end:
            self.step()
        if entry:
            self._every.remove(entry)
