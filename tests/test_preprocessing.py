"""Tests for src/preprocessing.py.   Run with:   python -m pytest"""

import numpy as np
import pytest

from src import preprocessing


def make_random_data(n_samples=20, offset=3.0, scale=5.0):
    rng = np.random.default_rng(1)
    return offset + scale * rng.normal(size=(n_samples, 100, 3))


def test_select_channels_keeps_3d_shape_and_order():
    X = make_random_data()
    amplitude_only = preprocessing.select_channels(X, ["amplitude"])
    assert amplitude_only.shape == (20, 100, 1)
    np.testing.assert_array_equal(amplitude_only[:, :, 0], X[:, :, 0])

    swapped = preprocessing.select_channels(X, ["energy", "amplitude"])
    np.testing.assert_array_equal(swapped[:, :, 0], X[:, :, 2])


def test_select_channels_rejects_unknown_name():
    with pytest.raises(ValueError):
        preprocessing.select_channels(make_random_data(), ["speed"])


def test_standardizer_gives_mean0_std1_on_training_data():
    X_train = make_random_data()
    X_scaled = preprocessing.ChannelStandardizer().fit_transform(X_train)
    np.testing.assert_allclose(X_scaled.mean(axis=(0, 1)), 0.0, atol=1e-10)
    np.testing.assert_allclose(X_scaled.std(axis=(0, 1)), 1.0, atol=1e-6)


def test_standardizer_uses_only_training_statistics():
    """Transforming other data must not re-compute statistics from that data."""
    X_train = make_random_data()
    X_other = X_train + 100.0                      # a very different dataset
    standardizer = preprocessing.ChannelStandardizer().fit(X_train)
    means_before = standardizer.means.copy()
    X_other_scaled = standardizer.transform(X_other)
    np.testing.assert_array_equal(standardizer.means, means_before)   # unchanged
    assert X_other_scaled.mean() > 10              # the shift is still visible


def test_standardizer_requires_fit_first():
    with pytest.raises(RuntimeError):
        preprocessing.ChannelStandardizer().transform(make_random_data())


def test_standardizer_save_and_load_roundtrip(tmp_path):
    X = make_random_data()
    original = preprocessing.ChannelStandardizer().fit(X)
    file_path = tmp_path / "standardizer.json"
    original.save(file_path)
    restored = preprocessing.ChannelStandardizer.load(file_path)
    np.testing.assert_allclose(restored.transform(X), original.transform(X))


def test_normalize_per_sample_each_signal_mean0_std1():
    X_scaled = preprocessing.normalize_per_sample(make_random_data())
    np.testing.assert_allclose(X_scaled.mean(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(X_scaled.std(axis=1), 1.0, atol=1e-6)


def test_normalize_per_sample_handles_flat_signal():
    X = np.ones((2, 100, 1))                       # std = 0 -> must not divide by zero
    X_scaled = preprocessing.normalize_per_sample(X)
    assert np.all(np.isfinite(X_scaled))
