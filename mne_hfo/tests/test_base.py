import numpy as np
import pytest
from numpy.testing import assert_allclose

from mne_hfo.base import Detector


def _detector():
    return Detector(
        threshold=3,
        win_size=5,
        overlap=0.5,
        scoring_func="accuracy",
        n_jobs=1,
        verbose=False,
    )


def test_find_baseline_median_mad():
    detector = _detector()
    center, scale = detector._find_baseline([1.0, 2.0, 3.0, 4.0, 100.0])
    assert_allclose(center, 3.0)
    # median(|x - 3|) = 1, rescaled by 1.4826
    assert_allclose(scale, 1.4826)


def test_find_baseline_axis_and_mean_std():
    detector = _detector()
    data = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    center, scale = detector._find_baseline(data, axis=-1)
    assert_allclose(center, [2.0, 10.0])
    assert_allclose(scale, [1.4826, 0.0])
    center, scale = detector._find_baseline(
        [1.0, 2.0, 3.0], method="mean_std"
    )
    assert_allclose(center, 2.0)
    assert_allclose(scale, np.std([1.0, 2.0, 3.0]))


def test_find_baseline_errors():
    detector = _detector()
    with pytest.raises(ValueError, match="must not be empty"):
        detector._find_baseline([])
    with pytest.raises(ValueError, match="method must be"):
        detector._find_baseline([1.0], method="bogus")
