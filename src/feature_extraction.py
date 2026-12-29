"""
Describe each signal with a small set of meaningful numbers.

Classical machine-learning models (Logistic Regression, Random Forest) do not
look at the raw 100 samples well. Instead, we summarise every signal with
"features" that a signal-processing engineer would use:

    time domain            how big, how smooth, how noisy, is there a trend?
    frequency domain (FFT) which frequencies does the signal contain?
    time-frequency (STFT)  do those frequencies change over time?

Every feature is computed from one signal on its own. Nothing is learned from
other samples, so feature extraction cannot leak information between the
training and test sets, and it can be run once on the whole dataset.

All functions accept a 2-D array `signals` of shape (n_samples, n_timesteps)
(use data_loader.get_amplitude_signal(X) to get it). Frequencies are in
cycles/sample (sampling rate 1, see config.SAMPLING_RATE).
"""

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy import stats

from config import config

# Features whose value changes if the signal is simply made louder or quieter
# (multiplied by a constant). The remaining features describe shape only.
# This list is used for the "shape only" experiment.
SCALE_DEPENDENT_FEATURES = ["mean", "std", "peak_to_peak", "trend_slope", "mean_abs_change"]


# 1. Spectrum (FFT) and spectrogram (STFT)
def power_spectrum(signals):
    """One-sided power spectrum of each signal.

    Steps:
      1. remove each signal's mean, so the 0-frequency (DC) bin does not dominate
      2. multiply by a Hann window, to reduce spectral leakage (see notebook 03)
      3. real FFT -> complex amplitude for frequencies 0, 1/N, 2/N, ..., 0.5
      4. power = |amplitude|^2

    Returns
    -------
    frequencies : (n_frequencies,)               0 ... 0.5 cycles/sample
    power       : (n_samples, n_frequencies)
    """
    signals = np.atleast_2d(signals)
    n_timesteps = signals.shape[1]
    centred = signals - signals.mean(axis=1, keepdims=True)
    window = np.hanning(n_timesteps)
    spectrum = np.fft.rfft(centred * window, axis=1)        # rfft: for real-valued signals
    power = np.abs(spectrum) ** 2
    frequencies = np.fft.rfftfreq(n_timesteps, d=1.0 / config.SAMPLING_RATE)
    return frequencies, power


def compute_spectrogram(signals, window_length=None, overlap=None):
    """Short-Time Fourier Transform power (spectrogram) of each signal.

    The signal is cut into overlapping windows of `window_length` samples; each
    window is Hann-weighted, its mean removed ("detrend") and Fourier-transformed.

    Returns
    -------
    frequencies : (n_frequencies,)                       cycles/sample
    times       : (n_frames,)                            centre of each window, in samples
    power       : (n_samples, n_frequencies, n_frames)   (or 2-D for a single 1-D signal)
    """
    if window_length is None:
        window_length = config.STFT_WINDOW_LENGTH
    if overlap is None:
        overlap = config.STFT_OVERLAP
    frequencies, times, power = sps.spectrogram(
        signals, fs=config.SAMPLING_RATE, window=config.STFT_WINDOW,
        nperseg=window_length, noverlap=overlap,
        detrend="constant", scaling="spectrum", mode="psd", axis=-1)
    return frequencies, times, power


# 2. Time-domain features
def time_domain_features(signals):
    """Features computed directly from the samples x[0..N-1]."""
    signals = np.atleast_2d(signals)
    time_index = np.arange(signals.shape[1])
    centred = signals - signals.mean(axis=1, keepdims=True)

    # lag-1 autocorrelation: similarity of each value to the next one
    # (≈1 smooth, ≈0 noise-like, <0 alternating)
    lag1 = np.sum(centred[:, :-1] * centred[:, 1:], axis=1) / (np.sum(centred ** 2, axis=1) + config.EPSILON)

    # zero-crossing rate: fraction of steps where the (mean-removed) signal changes sign.
    # A fast oscillation crosses zero often; a slow one rarely.
    sign_changes = np.diff(np.sign(centred), axis=1) != 0

    return {
        "mean": signals.mean(axis=1),
        "std": signals.std(axis=1),
        "peak_to_peak": signals.max(axis=1) - signals.min(axis=1),
        "skewness": stats.skew(signals, axis=1),        # asymmetry of the value distribution
        "kurtosis": stats.kurtosis(signals, axis=1),    # "peakiness"; 0 for Gaussian noise, -1.5 for a sine
        "zero_crossing_rate": sign_changes.mean(axis=1),
        "lag1_autocorrelation": lag1,
        "trend_slope": np.polyfit(time_index, signals.T, deg=1)[0],   # slope of a fitted straight line
        "mean_abs_change": np.mean(np.abs(np.diff(signals, axis=1)), axis=1),
    }


# 3. Frequency-domain features (from the FFT power spectrum)
def frequency_domain_features(signals):
    """Features describing the shape of each signal's power spectrum."""
    frequencies, power = power_spectrum(signals)
    # Skip the 0-frequency (DC) bin: after mean removal it holds only leakage.
    frequencies = frequencies[1:]
    power = power[:, 1:] + config.EPSILON

    # Normalise each spectrum to sum to 1, so it can be read like a probability
    # distribution over frequency ("what fraction of the power is at f?").
    p = power / power.sum(axis=1, keepdims=True)

    centroid = np.sum(frequencies * p, axis=1)                                  # "centre of mass"
    bandwidth = np.sqrt(np.sum((frequencies - centroid[:, None]) ** 2 * p, axis=1))   # spread around it

    # flatness = geometric mean / arithmetic mean of the power:
    # ≈1 for white noise (flat spectrum), ≈0 for a pure tone (one sharp peak)
    flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)

    # spectral entropy (0 = all power in one bin, 1 = spread evenly over all bins)
    entropy = -np.sum(p * np.log2(p), axis=1) / np.log2(p.shape[1])

    # roll-off: lowest frequency below which SPECTRAL_ROLLOFF_FRACTION of the power lies
    cumulative = np.cumsum(p, axis=1)
    rolloff_index = np.argmax(cumulative >= config.SPECTRAL_ROLLOFF_FRACTION, axis=1)

    features = {
        "dominant_frequency": frequencies[np.argmax(p, axis=1)],
        "dominant_power_ratio": p.max(axis=1),       # how much of the power sits in the strongest bin
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_flatness": flatness,
        "spectral_entropy": entropy,
        "spectral_rolloff": frequencies[rolloff_index],
    }
    # fraction of power inside each frequency band (bands from config)
    for band_name, (low, high) in config.FREQUENCY_BANDS.items():
        in_band = (frequencies >= low) & (frequencies < high) if high < 0.5 else (frequencies >= low)
        features[f"band_power_{band_name}"] = p[:, in_band].sum(axis=1)
    return features


# 4. Time-frequency features (from the STFT spectrogram)
def time_frequency_features(signals):
    """How much does the frequency content CHANGE over time?

    For every STFT frame we find the spectral centroid and the dominant
    frequency, then measure their standard deviation across frames.
    A steady tone gives ≈0; a signal whose frequency wanders gives a large value.
    (In real micro-Doppler, a rotating blade makes the frequency swing up and
    down over time, which these features are designed to capture.)
    """
    signals = np.atleast_2d(signals)
    frequencies, _, power = compute_spectrogram(signals)          # power: (n, F, T)
    frequencies = frequencies[1:]                                 # skip DC bin
    power = power[:, 1:, :] + config.EPSILON
    frame_centroid = np.sum(frequencies[None, :, None] * power, axis=1) / power.sum(axis=1)   # (n, T)
    frame_dominant = frequencies[np.argmax(power, axis=1)]                                     # (n, T)
    return {
        "tf_centroid_std": frame_centroid.std(axis=1),
        "tf_dominant_frequency_std": frame_dominant.std(axis=1),
    }


# 5. Everything together
def extract_features(signals):
    """Compute all features for every signal.

    Parameters
    ----------
    signals : array, shape (n_samples, n_timesteps), or (n_timesteps,) for one signal

    Returns
    -------
    pandas.DataFrame, one row per signal, one column per feature.
    """
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    features = {}
    features.update(time_domain_features(signals))
    features.update(frequency_domain_features(signals))
    features.update(time_frequency_features(signals))
    return pd.DataFrame(features)


def select_feature_columns(variant_name):
    """Feature names used by a feature-model variant (config.FEATURE_INPUT_VARIANTS).

    all_features: all 21 features.
    shape_only:   the 16 features that do not change when the signal gets louder.
    """
    all_names = list(extract_features(np.zeros((1, config.N_TIMESTEPS)) + np.arange(config.N_TIMESTEPS)).columns)
    if variant_name == "all_features":
        return all_names
    if variant_name == "shape_only":
        return [name for name in all_names if name not in SCALE_DEPENDENT_FEATURES]
    raise ValueError(f"Unknown feature variant '{variant_name}'. Choose from {config.FEATURE_INPUT_VARIANTS}.")


def build_feature_table(path=None):
    """Extract features for all 2800 signals and save them as a CSV table.

    Extra columns: `label`, `class_name` and `subset` (train / validation / test),
    so the table can be filtered by subset without re-computing anything.
    """
    # imported here (not at the top) so this module does not depend on the
    # dataset files just to compute features for a single new signal
    from src import data_loader, dataset

    if path is None:
        path = config.FEATURES_PATH
    data = dataset.load_processed_dataset()
    amplitude = data_loader.get_amplitude_signal(data["X"])

    table = extract_features(amplitude)
    table["label"] = data["y"]
    table["class_name"] = [config.CLASS_NAMES[label] for label in data["y"]]
    subset = np.empty(len(data["y"]), dtype=object)
    for subset_name in ["train", "validation", "test"]:
        subset[data[f"{subset_name}_indices"]] = subset_name
    table["subset"] = subset

    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index_label="row")      # "row" = row number in the original CSV
    return table
