"""
Read the ASTRA CSV and turn it into NumPy arrays.

Steps:
    1. Read the CSV file (the original file is never changed).
    2. Check that the data looks the way we expect (shape, labels, no NaNs).
    3. Reshape each flat row of 300 numbers into a (100 time steps x 3 features) array.

Everything else (preprocessing, features, models) lives in other modules and
receives the arrays produced here.
"""

import numpy as np
import pandas as pd

from config import config


def load_raw_dataframe(csv_path=None):
    """Read the dataset CSV into a pandas DataFrame.

    Parameters
    ----------
    csv_path : path-like or None
        Location of the CSV. If None, the path from config.py is used.

    Returns
    -------
    pandas.DataFrame with 301 columns: "0" ... "299" and "label".
    """
    if csv_path is None:
        csv_path = config.RAW_CSV_PATH
    return pd.read_csv(csv_path)


def validate_dataframe(dataframe):
    """Check the DataFrame for problems and raise a clear error if any is found.

    Checking early means a broken or different file fails immediately with an
    understandable message, instead of producing a confusing error (or, worse,
    silently wrong results) deep inside model training.
    """
    expected_n_values = config.N_TIMESTEPS * config.N_FEATURES_PER_STEP   # 100 * 3 = 300

    if config.LABEL_COLUMN not in dataframe.columns:
        raise ValueError(f"Column '{config.LABEL_COLUMN}' is missing from the CSV.")

    n_value_columns = dataframe.shape[1] - 1          # every column except the label
    if n_value_columns != expected_n_values:
        raise ValueError(f"Expected {expected_n_values} signal columns, found {n_value_columns}.")

    if dataframe.isna().any().any():
        n_missing = int(dataframe.isna().sum().sum())
        raise ValueError(f"The data contains {n_missing} missing values.")

    unknown_labels = set(dataframe[config.LABEL_COLUMN].unique()) - set(config.CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unknown label values found: {sorted(unknown_labels)}")


def dataframe_to_arrays(dataframe):
    """Convert the flat table into model-ready arrays.

    The CSV stores each sample as one long row:
        amp_0, vel_0, energy_0, amp_1, vel_1, energy_1, ..., amp_99, vel_99, energy_99

    reshape(n_samples, 100, 3) folds that row back into a table where
        row index    = time step (0..99)
        column index = feature (0 = amplitude, 1 = velocity, 2 = energy)
    This works because NumPy fills the new shape in the same order the values
    were written ("row-major" order).

    Returns
    -------
    X : float array, shape (n_samples, 100, 3)
    y : int array,   shape (n_samples,)
    """
    y = dataframe[config.LABEL_COLUMN].to_numpy(dtype=int)
    flat_values = dataframe.drop(columns=config.LABEL_COLUMN).to_numpy(dtype=float)

    n_samples = flat_values.shape[0]
    X = flat_values.reshape(n_samples, config.N_TIMESTEPS, config.N_FEATURES_PER_STEP)
    return X, y


def load_dataset(csv_path=None):
    """Convenience function: read + validate + reshape in one call.

    Returns X with shape (n_samples, 100, 3) and y with shape (n_samples,).
    """
    dataframe = load_raw_dataframe(csv_path)
    validate_dataframe(dataframe)
    return dataframe_to_arrays(dataframe)


def get_amplitude_signal(X):
    """Return only the amplitude channel x[n], shape (n_samples, 100).

    The other two channels are calculated from the
    amplitude (velocity = gradient, energy = absolute value), so the amplitude
    alone contains all of the information in a sample.
    """
    return X[:, :, 0]


def check_derived_features(X):
    """Measure how exactly velocity and energy match their documented formulas.

    Returns the largest absolute difference for each. Values around 1e-15 mean
    "identical up to floating-point rounding".
    """
    amplitude = X[:, :, 0]
    velocity = X[:, :, 1]
    energy = X[:, :, 2]

    # np.gradient(..., axis=1) differentiates along the time axis of every sample.
    velocity_error = np.max(np.abs(velocity - np.gradient(amplitude, axis=1)))
    energy_error = np.max(np.abs(energy - np.abs(amplitude)))
    return {"velocity_max_error": float(velocity_error),
            "energy_max_error": float(energy_error)}


def class_counts(y):
    """Return {class name: number of samples}, used to check class balance."""
    counts = {}
    for label, name in config.CLASS_NAMES.items():
        counts[name] = int(np.sum(y == label))
    return counts
