"""Tests for src/feature_extraction.py, using signals whose answers we know from theory."""

import numpy as np

from src import feature_extraction

N = 100
TIME = np.arange(N)


def sine(frequency, amplitude=1.0):
    return amplitude * np.sin(2 * np.pi * frequency * TIME)


def test_power_spectrum_peak_is_at_sine_frequency():
    frequencies, power = feature_extraction.power_spectrum(sine(0.2))
    assert frequencies[0] == 0.0 and frequencies[-1] == 0.5      # 0 ... Nyquist
    assert len(frequencies) == N // 2 + 1                        # rfft gives N/2 + 1 bins
    assert np.isclose(frequencies[np.argmax(power[0])], 0.2)


def test_dominant_frequency_feature():
    features = feature_extraction.extract_features(np.vstack([sine(0.05), sine(0.2), sine(0.33)]))
    np.testing.assert_allclose(features["dominant_frequency"], [0.05, 0.2, 0.33])


def test_flatness_distinguishes_tone_from_white_noise():
    noise = np.random.default_rng(0).normal(size=N)
    features = feature_extraction.extract_features(np.vstack([sine(0.2), noise]))
    tone_flatness, noise_flatness = features["spectral_flatness"]
    assert tone_flatness < 0.1
    assert noise_flatness > 0.4


def test_time_features_of_a_ramp():
    ramp = 0.01 * TIME
    features = feature_extraction.extract_features(ramp)
    assert np.isclose(features.loc[0, "trend_slope"], 0.01)
    assert features.loc[0, "lag1_autocorrelation"] > 0.9


def test_sine_kurtosis_is_minus_1_5():
    # a whole number of cycles (0.2 * 100 = 20) so the samples cover the sine evenly
    features = feature_extraction.extract_features(sine(0.2))
    assert np.isclose(features.loc[0, "kurtosis"], -1.5, atol=0.01)


def test_band_powers_sum_to_one():
    signals = np.random.default_rng(1).normal(size=(5, N))
    features = feature_extraction.extract_features(signals)
    total = features["band_power_low"] + features["band_power_mid"] + features["band_power_high"]
    np.testing.assert_allclose(total, 1.0, atol=1e-6)


def test_steady_tone_has_stable_time_frequency_features():
    noise = np.random.default_rng(2).normal(size=N)
    features = feature_extraction.extract_features(np.vstack([sine(0.2), noise]))
    assert features.loc[0, "tf_dominant_frequency_std"] < 1e-9     # tone never changes frequency
    assert features.loc[1, "tf_centroid_std"] > features.loc[0, "tf_centroid_std"]


def test_scale_invariant_features_do_not_change_with_loudness():
    signal = sine(0.13) + 0.3 * np.random.default_rng(3).normal(size=N)
    quiet = feature_extraction.extract_features(signal)
    loud = feature_extraction.extract_features(10 * signal)
    shape_features = [c for c in quiet.columns if c not in feature_extraction.SCALE_DEPENDENT_FEATURES]
    np.testing.assert_allclose(quiet[shape_features].to_numpy(), loud[shape_features].to_numpy(), rtol=1e-5, atol=1e-7)


def test_output_shape_and_no_invalid_values():
    signals = np.random.default_rng(4).normal(size=(7, N))
    features = feature_extraction.extract_features(signals)
    assert features.shape[0] == 7
    assert np.all(np.isfinite(features.to_numpy()))


def test_spectrogram_shape():
    frequencies, times, power = feature_extraction.compute_spectrogram(np.zeros((3, N)))
    assert power.shape == (3, len(frequencies), len(times))
    assert len(frequencies) == 17          # window 32 -> 32/2 + 1 frequency bins
    assert len(times) == 18                # (100 - 32) / 4 + 1 frames
