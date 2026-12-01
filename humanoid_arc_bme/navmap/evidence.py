"""World-frame obstacle EVIDENCE for the planner (pure python).

The runner's cost map is a 1 s body-frame memory: it smears while the robot sways, so painting it into a plan (replan_live_cells, p59-p62) put
ghosts on the goal and closed passages. This layer keeps what the cost map reports in the MAP frame instead: each 0.10 m cell counts the
number of separate observations (>= min_dt apart) and the time span they cover. A cell is evidence only after `min_hits` observations over
at least `min_span_s` (a one-tick ghost or a smear that moves with the body never gets there) and is dropped `memory_s` after its last
sighting (a box that was taken away fades; there is no free-space clearing yet: a known limitation).
"""
from __future__ import annotations


class ObstacleEvidence:
    def __init__(self, res: float = 0.10, min_hits: int = 3, min_span_s: float = 0.4, min_dt_s: float = 0.1, memory_s: float = 20.0,
                 max_cells: int = 6000):
        self.res, self.min_hits, self.min_span_s, self.min_dt_s, self.memory_s, self.max_cells = res, int(min_hits), min_span_s, min_dt_s, memory_s, int(max_cells)
        self.d: dict = {}          # (ix, iy) -> [hits, first_t, last_t]

    def reset(self) -> None:
        self.d.clear()

    def _key(self, x, y):
        return (int(x // self.res), int(y // self.res))

    def observe(self, cells, now: float) -> None:
        """cells: [(x, y)] map frame, the occupied cells of ONE cost-map snapshot (already restricted to what the caller trusts)."""
        seen = {self._key(x, y) for x, y in cells}
        for k in seen:
            e = self.d.get(k)
            if e is None:
                if len(self.d) < self.max_cells:
                    self.d[k] = [1, now, now]
            elif now - e[2] >= self.min_dt_s:
                e[0] += 1
                e[2] = now
        if len(self.d) > self.max_cells // 2:
            self.expire(now)

    def expire(self, now: float) -> None:
        for k in [k for k, e in self.d.items() if now - e[2] > self.memory_s]:
            del self.d[k]

    def confirmed(self, now: float) -> list:
        """[(x, y)] cell centres with enough evidence, not expired."""
        h = self.res / 2.0
        return [(k[0] * self.res + h, k[1] * self.res + h) for k, e in self.d.items()
                if e[0] >= self.min_hits and e[2] - e[1] >= self.min_span_s and now - e[2] <= self.memory_s]
