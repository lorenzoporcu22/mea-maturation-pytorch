import numpy as np
import pytest

from mea_maturation.signals import activity_windows


def test_windows_keep_time_order_and_channels():
    counts = np.zeros((64, 1200), dtype=np.float32)
    counts[0, 0] = 3  # one electrode, start of the first window
    counts[:, 125] = 1  # all electrodes, sixth bin of the second window
    windows = activity_windows(counts)
    assert windows.shape == (10, 2, 120)
    assert windows.dtype == np.float32
    assert windows[0, 0, 0] == pytest.approx(np.log(4))
    assert windows[0, 1, 0] == pytest.approx(1 / 64)
    assert windows[1, 0, 5] == pytest.approx(np.log(65))
    assert windows[1, 1, 5] == 1
    assert np.count_nonzero(windows) == 4


def test_electrode_order_does_not_matter():
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.5, (64, 1200)).astype(np.float32)
    shuffled = counts[rng.permutation(64)]
    assert np.allclose(activity_windows(counts), activity_windows(shuffled))
