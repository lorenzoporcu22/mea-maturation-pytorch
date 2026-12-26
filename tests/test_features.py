import numpy as np
import pytest

from mea_maturation.features import FEATURES, recording_features


def test_synchronous_network():
    counts = np.zeros((64, 1000), dtype=np.float32)
    counts[:, ::10] = 1  # every electrode fires together in 10% of the bins
    features = recording_features(counts)
    assert list(features) == FEATURES
    assert features["log_rate"] == pytest.approx(0.0, abs=1e-5)  # 1 Hz
    assert features["active_fraction"] == 1
    assert features["rate_cv"] == pytest.approx(0)
    assert features["peak_share"] == pytest.approx(1)
    assert features["synchrony"] == pytest.approx(1)


def test_independent_network_is_not_synchronous():
    counts = np.random.default_rng(0).poisson(0.2, (64, 6000)).astype(np.float32)
    features = recording_features(counts)
    assert abs(features["synchrony"]) < 0.01
    assert features["peak_share"] < 0.2


def test_single_active_electrode_has_no_synchrony():
    counts = np.zeros((64, 1000), dtype=np.float32)
    counts[3, ::5] = 1
    features = recording_features(counts)
    assert features["synchrony"] == 0
    assert features["active_fraction"] == pytest.approx(1 / 64)


def test_empty_recording_is_rejected():
    with pytest.raises(ValueError, match="no spikes"):
        recording_features(np.zeros((64, 100), dtype=np.float32))
