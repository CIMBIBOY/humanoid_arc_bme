"""navmap/evidence.py + the service's use of it (2026-11-30)."""
from humanoid_arc_bme.navmap.evidence import ObstacleEvidence
from humanoid_arc_bme.navmap.service import GoalConfig


def test_a_cell_needs_several_sightings_over_time():
    ev = ObstacleEvidence(min_hits=3, min_span_s=0.4)
    ev.observe([(2.02, 1.03)], 0.0)
    ev.observe([(2.04, 1.01)], 0.2)                      # same 0.1 m cell
    assert ev.confirmed(0.2) == []                       # 2 hits, span 0.2 s
    ev.observe([(2.03, 1.02)], 0.5)
    assert ev.confirmed(0.5) == [(2.05, 1.05)]


def test_a_one_tick_ghost_and_a_smear_that_moves_are_never_confirmed():
    ev = ObstacleEvidence(min_hits=3, min_span_s=0.4)
    ev.observe([(5.0, 5.0)], 0.0)
    for i in range(1, 10):
        ev.observe([(6.0 + 0.1 * i, 1.0)], 0.2 * i)      # a cell that wanders 0.1 m per sighting: every bin seen once
    assert ev.confirmed(2.0) == []


def test_evidence_fades_after_the_memory_and_is_capped():
    ev = ObstacleEvidence(min_hits=2, min_span_s=0.2, memory_s=5.0, max_cells=50)
    ev.observe([(1.0, 1.0)], 0.0); ev.observe([(1.0, 1.0)], 0.5)
    assert ev.confirmed(1.0) and not ev.confirmed(6.0)
    ev.observe([(i * 0.1, 9.0) for i in range(200)], 10.0)
    assert len(ev.d) <= 50


def test_default_is_off():
    assert GoalConfig().evidence_min_hits == 0
