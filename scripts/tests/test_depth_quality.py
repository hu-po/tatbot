"""Adversarial confidence cases: density, missing evidence, motion and edges."""
from pathlib import Path

import numpy as np
import pytest
from depth_quality import filter_depth


def test_one_of_eight_and_temporally_unstable_pixels_are_not_measurements():
    raw = np.full((5, 5), 1000, np.uint16)
    support = np.full_like(raw, 8)
    support[2, 2] = 1
    mad = np.zeros_like(raw, dtype=float)
    mad[1, 1] = .01
    depth, report = filter_depth(raw, .0001, support, 8, mad)
    assert depth[2, 2] == depth[1, 1] == 0
    assert report['rejected']['low_support'] == report['rejected']['unstable'] == 1
    assert raw[2, 2] == 1000


def test_support_exactly_at_the_fraction_is_kept():
    # 100 * 0.55 is 55.00000000000001 in floating point; 55 of 100 frames still meet a 0.55 fraction
    raw = np.full((3, 3), 1000, np.uint16)
    support = np.full_like(raw, 100)
    support[1, 1] = 55
    depth, report = filter_depth(raw, .0001, support, 100, np.zeros((3, 3)), options={'min_support_fraction': .55})
    assert depth[1, 1] == 1000
    assert report['rejected']['low_support'] == 0


def test_depth_discontinuity_does_not_get_smoothed_into_a_false_surface():
    raw = np.full((7, 7), 1000, np.uint16)
    raw[:, 4:] = 2000
    depth, report = filter_depth(raw, .0001)
    assert not depth[:, 3:5].any()
    assert depth[3, 1] == 1000 and depth[3, 6] == 2000
    assert report['rejected']['edge'] == 14


def test_edge_cutoff_depends_on_the_depth_step_and_not_the_starting_depth():
    raw = np.array([[500, 550], [0, 0], [1050, 1000], [0, 0], [1000, 1051]], dtype=np.uint16)
    depth, report = filter_depth(raw, .0001)
    expected = raw.copy()
    expected[-1] = 0
    np.testing.assert_array_equal(depth, expected)
    assert report['rejected']['edge'] == 2


def test_comparison_keeps_ground_truth_separate_from_stability(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1]/'vision'/'depth_compare.py'
    spec = importlib.util.spec_from_file_location('depth_compare_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = np.full((8, 5, 5), 1000, np.uint16)
    capture = tmp_path/'capture.npz'
    np.savez(capture, raw_depth_wrist_2=raw, depth_wrist_2=raw[0],
             units_m_wrist_2=.0001, valid_wrist_2=np.full((5, 5), 8, np.uint8),
             temporal_mad_m_wrist_2=np.zeros((5, 5)),
             intrinsics_wrist_2=[100., 100., 2., 2., 5., 5.])
    unknown = module.compare(capture, [{}])
    assert unknown['results'][0]['absolute_error'] is None
    measured = module.compare(capture, [{}], {'depth_m_wrist_2': np.full((5, 5), .099)})
    assert measured['results'][0]['absolute_error']['signed_bias_mm'] == pytest.approx(1.)
    with pytest.raises(ValueError, match='unknown'):
        module.compare(capture, [{'misspelled_threshold': 1}])
