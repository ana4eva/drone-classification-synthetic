"""
Tests for src/data_loader.py.   Run with:   python -m pytest

A test is a small function that calls our code and asserts what the result
must be. If someone later breaks the loader, these tests fail immediately.
Most tests use a tiny hand-made DataFrame so they are fast and do not depend
on the real CSV; the last test checks the real dataset file.
"""

import numpy as np
import pandas as pd
import pytest

from config import config
from src import data_loader


def make_fake_dataframe(n_samples=8):
    """Build a small DataFrame in exactly the ASTRA format (amp, gradient, |amp|)."""
    rng = np.random.default_rng(0)
    amplitude = rng.normal(size=(n_samples, config.N_TIMESTEPS))
    velocity = np.gradient(amplitude, axis=1)
    energy = np.abs(amplitude)
    # stack to (n, 100, 3) then flatten each sample to 300 values
    flat = np.stack([amplitude, velocity, energy], axis=2).reshape(n_samples, -1)
    dataframe = pd.DataFrame(flat, columns=[str(i) for i in range(flat.shape[1])])
    dataframe[config.LABEL_COLUMN] = np.arange(n_samples) % config.N_CLASSES
    return dataframe, amplitude


def test_reshape_puts_amplitude_in_channel_0():
    dataframe, amplitude = make_fake_dataframe()
    X, y = data_loader.dataframe_to_arrays(dataframe)
    assert X.shape == (8, 100, 3)
    assert y.shape == (8,)
    # the reshape must keep each value at the right time step and feature
    np.testing.assert_array_equal(data_loader.get_amplitude_signal(X), amplitude)


def test_derived_features_match_formulas():
    dataframe, _ = make_fake_dataframe()
    X, _ = data_loader.dataframe_to_arrays(dataframe)
    errors = data_loader.check_derived_features(X)
    assert errors["velocity_max_error"] < 1e-12
    assert errors["energy_max_error"] < 1e-12


def test_validation_rejects_missing_values():
    dataframe, _ = make_fake_dataframe()
    dataframe.iloc[0, 5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        data_loader.validate_dataframe(dataframe)


def test_validation_rejects_unknown_label():
    dataframe, _ = make_fake_dataframe()
    dataframe.loc[0, config.LABEL_COLUMN] = 7
    with pytest.raises(ValueError, match="Unknown label"):
        data_loader.validate_dataframe(dataframe)


def test_validation_rejects_wrong_number_of_columns():
    dataframe, _ = make_fake_dataframe()
    with pytest.raises(ValueError, match="signal columns"):
        data_loader.validate_dataframe(dataframe.drop(columns="0"))


@pytest.mark.skipif(not config.RAW_CSV_PATH.exists(), reason="real dataset not present")
def test_real_dataset_loads_and_is_balanced():
    X, y = data_loader.load_dataset()
    assert X.shape == (2800, 100, 3)
    assert set(data_loader.class_counts(y).values()) == {700}
