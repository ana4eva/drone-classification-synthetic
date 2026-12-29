"""
Preprocessing steps for this dataset.

Every step here was chosen after looking at the data (see
notebooks/02_preprocessing.ipynb for the evidence and before/after plots).

Used:
    select_channels       choose which of the 3 features the model receives
    ChannelStandardizer   rescale each channel to mean 0, std 1 using
                          statistics learned from the training set only
    normalize_per_sample  rescale each signal on its own (mean 0, std 1);
                          used for the "shape, not loudness" experiment

Not used (reasons in the notebook):
    noise filtering       the noise is part of what defines Bird and Stealth UAV
    segmentation          every sample is already a fixed 100-step window
    missing-value repair  there are no missing or corrupted values
    class rebalancing     classes are perfectly balanced (700 each)
"""

import json

import numpy as np

from config import config


# 1. Channel selection
def select_channels(X, channel_names):
    """Keep only the requested feature channels.

    Parameters
    ----------
    X : array, shape (n_samples, n_timesteps, 3)
    channel_names : list of names from config.FEATURE_NAMES,
                    e.g. ["amplitude"] or ["amplitude", "velocity", "energy"]

    Returns
    -------
    array, shape (n_samples, n_timesteps, len(channel_names))
    The last axis is kept even for a single channel, so every model always
    receives the same 3-D layout.
    """
    channel_indices = []
    for name in channel_names:
        if name not in config.FEATURE_NAMES:
            raise ValueError(f"Unknown channel '{name}'. Choose from {config.FEATURE_NAMES}.")
        channel_indices.append(config.FEATURE_NAMES.index(name))
    return X[:, :, channel_indices]


# 2. Standardisation fitted on the training set (the main preprocessing step)
class ChannelStandardizer:
    """z-score scaling per channel:   x_scaled = (x - mean) / std

    The mean and std of each channel are computed over all training samples and
    all time steps together. The same numbers are then used for validation,
    test and any future prediction.

    Why fit on training data only?
        If the test set's statistics were used, information about the test
        data would leak into preprocessing, and the test score would no longer
        be a fair estimate of performance on truly unseen data.

    Why one mean/std per CHANNEL (not per time step)?
        A signal's statistics should not depend on the position in time
        (a drone's rotor oscillation can start at any moment), and one pair
        of numbers per channel is easy to understand and to save.

    Usage
    -----
        standardizer = ChannelStandardizer()
        X_train_scaled = standardizer.fit_transform(X_train)   # learn + apply
        X_test_scaled  = standardizer.transform(X_test)       # apply only
    """

    def __init__(self):
        self.means = None   # one value per channel, set by fit()
        self.stds = None

    def fit(self, X_train):
        # axis=(0, 1) averages over samples AND time steps, leaving one value per channel
        self.means = X_train.mean(axis=(0, 1))
        self.stds = X_train.std(axis=(0, 1))
        return self

    def transform(self, X):
        if self.means is None:
            raise RuntimeError("Call fit() on the training data before transform().")
        # NumPy "broadcasting" applies each channel's mean/std to every sample and time step
        return (X - self.means) / (self.stds + config.EPSILON)

    def fit_transform(self, X_train):
        return self.fit(X_train).transform(X_train)

    # --- saving / loading, so prediction uses exactly the training statistics ---
    def to_dict(self):
        return {"means": self.means.tolist(), "stds": self.stds.tolist()}

    @classmethod
    def from_dict(cls, values):
        standardizer = cls()
        standardizer.means = np.array(values["means"], dtype=float)
        standardizer.stds = np.array(values["stds"], dtype=float)
        return standardizer

    def save(self, path):
        with open(path, "w") as file:
            json.dump(self.to_dict(), file, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as file:
            return cls.from_dict(json.load(file))


# 3. Per-sample normalisation (experiment)
def normalize_per_sample(X):
    """Rescale every signal (and every channel) independently to mean 0, std 1.

    For each sample i and channel c:
        x_scaled[i, :, c] = (x[i, :, c] - mean_over_time) / std_over_time

    Effect: every signal ends up equally "loud" and centred on zero. Overall
    amplitude and offset can no longer be used to tell classes apart; only
    the shape of the signal over time (oscillation, trend, noisiness) remains.

    This needs no fitting, because each sample only uses its own statistics,
    so it cannot leak information between train and test.
    """
    sample_means = X.mean(axis=1, keepdims=True)   # shape (n, 1, channels)
    sample_stds = X.std(axis=1, keepdims=True)
    return (X - sample_means) / (sample_stds + config.EPSILON)


# 4. Input variants (used by every pipeline)
def apply_input_variant(X, variant_name):
    """Turn the full (n, 100, 3) array into the input of one experiment variant.

    Only steps that need NO fitting happen here (channel choice, per-sample
    normalisation), so it is safe to call on training, validation, test and new
    data alike. The fitted ChannelStandardizer is applied afterwards.
    Variants are defined in config.SEQUENCE_INPUT_VARIANTS.
    """
    if variant_name not in config.SEQUENCE_INPUT_VARIANTS:
        raise ValueError(f"Unknown variant '{variant_name}'. Choose from {list(config.SEQUENCE_INPUT_VARIANTS)}.")
    settings = config.SEQUENCE_INPUT_VARIANTS[variant_name]
    X_variant = select_channels(X, settings["channels"])
    if settings["per_sample_normalize"]:
        X_variant = normalize_per_sample(X_variant)
    return X_variant
