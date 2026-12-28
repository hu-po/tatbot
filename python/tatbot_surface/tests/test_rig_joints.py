"""The skeleton's joints inside a body of any pose (tatbot_surface.rig.posed_joints)."""
import numpy as np
from tatbot_surface._rest_joints import REST_JOINTS_M
from tatbot_surface.rig import load_body_rig, posed_joints


def test_a_moved_bodys_joints_move_with_its_skin():
    rest = load_body_rig().rest_vertices.reshape(-1, 3)
    faces = np.arange(len(rest)).reshape(-1, 3)
    names, at = list(REST_JOINTS_M), np.array(list(REST_JOINTS_M.values()))
    still = posed_joints(rest, faces)
    assert list(still) == names and np.allclose([still[n] for n in names], at, atol=1e-6)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = posed_joints(1.1 * rest @ turn.T + [0.3, -0.2, 0.5], faces)      # turned, a tenth larger, elsewhere
    assert np.allclose([moved[n] for n in names], 1.1 * at @ turn.T + [0.3, -0.2, 0.5], atol=1e-6)
