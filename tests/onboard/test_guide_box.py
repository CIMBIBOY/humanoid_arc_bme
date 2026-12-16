import numpy as np

from humanoid_arc_bme.onboard.nav.footprint_guard import without_guide

CELLS = np.array([[0.3, 0.25, 1.0],     # the guide's arm, left
                  [0.3, -0.25, 1.0],    # the same on the right
                  [0.3, 0.25, 0.3],     # something low on the guide's side
                  [0.4, 0.0, 1.0],      # straight ahead
                  [1.2, 0.25, 1.0]])    # farther ahead


def test_only_high_cells_on_the_guides_side_are_dropped():
    assert len(without_guide(CELLS, 0)) == 5
    assert without_guide(CELLS, 1).tolist() == CELLS[1:].tolist()
    assert without_guide(CELLS, -1).tolist() == CELLS[[0, 2, 3, 4]].tolist()
