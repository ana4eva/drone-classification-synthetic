"""
Classify new signals with a trained model.

    1. Read the input        a CSV (dataset layout), a .npy file, or row numbers of
                             the original dataset (read-only).
    2. Check the input       right length, no missing values, consistent channels,
                             and whether the signal looks like the training data.
    3. Predict               evaluate.TrainedModel applies exactly the preprocessing
                             used in training (saved standardiser / feature columns).
    4. Report                predicted class, probability of every class, a figure
                             per signal and a CSV in outputs/predictions/.

What this is not: a real-time detector. It classifies stored, already-recorded
signals of the same kind as the ASTRA dataset. There is no radar, no data
acquisition and no timing guarantee in this project.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from config import config
from src import data_loader, dataset, evaluate, feature_extraction

N_VALUES = config.N_TIMESTEPS * config.N_FEATURES_PER_STEP     # 300 values per dataset row


# 1. Reading and shaping the input
def to_signal_array(values):
    """Bring any supported array shape to (n, 100, 3).

    Accepted:
        (100,)        one amplitude signal
        (300,)        one dataset row (amp, vel, energy interleaved)
        (n, 100)      n amplitude signals
        (n, 300)      n dataset rows
        (n, 100, 3)   already in model layout
    Amplitude-only input gets velocity and energy recomputed with the dataset's
    own formulas (np.gradient, abs), so it is identical to a full row.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim == 3:
        if values.shape[1:] != (config.N_TIMESTEPS, config.N_FEATURES_PER_STEP):
            raise ValueError(f"Expected shape (n, {config.N_TIMESTEPS}, {config.N_FEATURES_PER_STEP}), got {values.shape}.")
        signals = values
    elif values.ndim == 2 and values.shape[1] == config.N_TIMESTEPS:
        signals = evaluate.rebuild_channels(values)
    elif values.ndim == 2 and values.shape[1] == N_VALUES:
        signals = values.reshape(-1, config.N_TIMESTEPS, config.N_FEATURES_PER_STEP)
    else:
        raise ValueError(f"Each signal must have {config.N_TIMESTEPS} amplitude values or {N_VALUES} "
                         f"dataset values; got shape {values.shape}.")
    if not np.all(np.isfinite(signals)):
        raise ValueError("The input contains missing (NaN) or infinite values.")
    # A constant signal has no shape at all: skewness/kurtosis are undefined (NaN) and
    # any class a model outputs would be meaningless. (No training signal is constant.)
    constant = np.where(signals[:, :, 0].std(axis=1) < config.EPSILON)[0]
    if len(constant):
        raise ValueError(f"Signal(s) {constant.tolist()} are constant (no variation) and cannot be classified.")
    return signals


def load_input_file(path):
    """Read signals from a .csv or .npy file.

    Returns (signals (n, 100, 3), true labels or None, signal ids).
    A CSV may contain a 'label' column (as in the dataset); it is used only to
    show whether the prediction was right, never by the model.
    """
    path = Path(path)
    labels = None
    if path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
        if config.LABEL_COLUMN in table.columns:
            labels = table[config.LABEL_COLUMN].to_numpy(dtype=int)
            unknown = set(labels) - set(config.CLASS_NAMES)
            if unknown:
                raise ValueError(f"Unknown label values in {path.name}: {sorted(unknown)}")
            table = table.drop(columns=config.LABEL_COLUMN)
        values = table.to_numpy(dtype=float)
    else:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Use .csv or .npy.")
    signals = to_signal_array(values)
    ids = [f"{path.stem}#{i}" for i in range(len(signals))]
    return signals, labels, ids


def load_dataset_rows(rows):
    """Signals, labels and ids for row numbers of the original dataset CSV (read-only).

    The id records which subset the row belongs to: predicting a training row
    says nothing about performance on new data, because the model has seen it.
    """
    data = dataset.load_processed_dataset()
    rows = np.asarray(rows, dtype=int)
    if rows.min() < 0 or rows.max() >= len(data["y"]):
        raise ValueError(f"Row numbers must be between 0 and {len(data['y']) - 1}.")
    subset_of = {}
    for subset_name in ["train", "validation", "test"]:
        subset_of.update({int(r): subset_name for r in data[f"{subset_name}_indices"]})
    ids = [f"row {r} ({subset_of[int(r)]})" for r in rows]
    return data["X"][rows], data["y"][rows], ids


# 2. Checking the input
def channel_consistency(signals):
    """Largest difference between the given velocity/energy and their formulas.
    Large values mean the file was not produced like the dataset."""
    errors = data_loader.check_derived_features(signals)
    return max(errors.values())


_training_ranges = None


def training_feature_ranges():
    """Min and max of each of the 21 features over the training signals (all classes)."""
    global _training_ranges
    if _training_ranges is None:
        table = pd.read_csv(config.FEATURES_PATH, index_col="row")
        train = table[table["subset"] == "train"][feature_extraction.select_feature_columns("all_features")]
        _training_ranges = pd.DataFrame({"min": train.min(), "max": train.max()})
    return _training_ranges


def out_of_range_features(signals):
    """For each signal, the list of features outside the range seen in training.

    A signal with such features is unlike every training example; the model will
    still output one of the four classes, but that answer is an extrapolation.
    Note: this only catches signals that are unusual overall. A signal can be
    inside every range and still be unusual for its class (e.g. a quiet drone).
    """
    ranges = training_feature_ranges()
    features = feature_extraction.extract_features(data_loader.get_amplitude_signal(signals))[ranges.index]
    outside = (features < ranges["min"]) | (features > ranges["max"])
    return [list(features.columns[row]) for row in outside.to_numpy()]


# 3. Predicting
def predict_signals(signals, model_name=None, variant_name=None, labels=None, ids=None, models_dir=None):
    """Predict every signal with one trained model. Returns a DataFrame, one row per signal."""
    model_name = model_name or config.DEFAULT_PREDICTION_MODEL
    variant_name = variant_name or config.DEFAULT_PREDICTION_VARIANT
    signals = to_signal_array(signals)
    ids = ids if ids is not None else [f"signal {i}" for i in range(len(signals))]

    model = evaluate.TrainedModel(model_name, variant_name, models_dir)
    probabilities = model.predict_proba(signals)
    predicted = probabilities.argmax(axis=1)
    unusual = out_of_range_features(signals)

    result = pd.DataFrame({"signal": ids, "model": model.name,
                           "predicted_class": [config.CLASS_NAMES[k] for k in predicted],
                           "confidence": probabilities.max(axis=1)})
    for label, class_name in config.CLASS_NAMES.items():
        result[f"P({class_name})"] = probabilities[:, label]
    result["uncertain"] = result["confidence"] < config.LOW_CONFIDENCE_THRESHOLD
    result["features_outside_training_range"] = [", ".join(names) for names in unusual]
    if labels is not None:
        result["true_class"] = [config.CLASS_NAMES[k] for k in labels]
        result["correct"] = result["predicted_class"] == result["true_class"]
    return result


def compare_all_models(signals, ids=None, models_dir=None):
    """Predicted class (and confidence) of every one of the 13 experiments for each signal."""
    signals = to_signal_array(signals)
    ids = ids if ids is not None else [f"signal {i}" for i in range(len(signals))]
    table = pd.DataFrame({"signal": ids})
    for model_name, variant_name in evaluate.list_experiments():
        model = evaluate.TrainedModel(model_name, variant_name, models_dir)
        probabilities = model.predict_proba(signals)
        table[model.name] = [f"{config.CLASS_NAMES[k]} ({p:.2f})"
                             for k, p in zip(probabilities.argmax(axis=1), probabilities.max(axis=1))]
    return table.set_index("signal").T


# 4. Figures
def plot_prediction(signal, prediction, path=None, fig=None):
    """Three panels for one signal: waveform, spectrogram, class probabilities.

    signal: (100, 3) array. prediction: one row of predict_signals().
    """
    amplitude = signal[:, 0]
    if fig is None:
        fig = Figure(figsize=(14, 3.8))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.3, 1.1, 1]})

    axes[0].plot(amplitude, lw=1.2)
    axes[0].set_xlabel("time step (sample)")
    axes[0].set_ylabel("amplitude")
    axes[0].set_title("input signal")
    axes[0].grid(alpha=0.3)

    frequencies, times, power = feature_extraction.compute_spectrogram(amplitude)
    image = axes[1].pcolormesh(times, frequencies, 10 * np.log10(power + config.EPSILON), shading="nearest", cmap="viridis")
    fig.colorbar(image, ax=axes[1], label="power (dB)")
    axes[1].set_xlabel("time step (window centre)")
    axes[1].set_ylabel("frequency (cycles/sample)")
    axes[1].set_title("spectrogram (STFT)")

    names = list(config.CLASS_NAMES.values())
    values = [prediction[f"P({name})"] for name in names]
    colours = ["tab:orange" if name == prediction["predicted_class"] else "tab:gray" for name in names]
    bars = axes[2].barh(names, values, color=colours)
    axes[2].bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=8)
    axes[2].set_xlim(0, 1.18)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("probability")
    axes[2].set_title("class probabilities")

    title = f"{prediction['signal']}  →  {prediction['predicted_class']} ({prediction['confidence']:.1%})   [{prediction['model']}]"
    if "true_class" in prediction:
        title += f"   true: {prediction['true_class']} ({'correct' if prediction['correct'] else 'WRONG'})"
    if prediction["uncertain"]:
        title += "   UNCERTAIN"
    if prediction["features_outside_training_range"]:
        title += "\nunlike the training data: " + prediction["features_outside_training_range"]
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
    return fig


def safe_file_name(text):
    """'row 12 (test)' -> 'row_12_test' (letters, digits, '-' and '_' only)."""
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in text)
    return "_".join(part for part in cleaned.split("_") if part)


# 5. Everything for the command line
def run_prediction(input_path=None, rows=None, model_name=None, variant_name=None,
                   output_dir=None, make_plots=True, models_dir=None):
    """Read the input, predict, save a CSV (+ one figure per signal). Returns the DataFrame."""
    if (input_path is None) == (rows is None):
        raise ValueError("Give either an input file or dataset row numbers (not both).")
    output_dir = Path(output_dir or config.PREDICTIONS_DIR)
    if input_path is not None:
        signals, labels, ids = load_input_file(input_path)
        source = Path(input_path).stem
    else:
        signals, labels, ids = load_dataset_rows(rows)
        source = "dataset_rows"

    if channel_consistency(signals) > 1e-6:
        print("WARNING: velocity/energy do not match np.gradient(amplitude)/|amplitude|. The input may not "
              "be in the dataset's format; models using all_channels may give unreliable results.")

    result = predict_signals(signals, model_name, variant_name, labels, ids, models_dir)
    stem = f"{source}__{result['model'].iloc[0]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / f"predictions_{stem}.csv", index=False)
    if make_plots:
        for signal, (_, prediction) in zip(signals, result.iterrows()):
            plot_prediction(signal, prediction, output_dir / stem / f"{safe_file_name(prediction['signal'])}.png")
    return result


def export_examples(rows_per_class=2, output_dir=None):
    """Write two small example inputs, copied from test-set rows of the dataset:

        test_examples.csv          dataset layout (300 values + label), like astra_dataset.csv
        test_examples_amplitude.npy  amplitude only, shape (n, 100), no labels

    Rows are taken from the test set (fixed seed), so the models have never seen them.
    """
    output_dir = Path(output_dir or config.EXAMPLES_DIR)
    data = dataset.load_processed_dataset()
    rng = np.random.default_rng(config.RANDOM_SEED)
    test_rows = data["test_indices"]
    rows = np.sort(np.concatenate([rng.choice(test_rows[data["y"][test_rows] == k], rows_per_class, replace=False)
                                   for k in config.CLASS_NAMES]))
    X, y = data["X"][rows], data["y"][rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(X.reshape(len(rows), -1), columns=[str(i) for i in range(N_VALUES)])
    table[config.LABEL_COLUMN] = y
    table.to_csv(output_dir / "test_examples.csv", index=False)
    np.save(output_dir / "test_examples_amplitude.npy", X[:, :, 0])
    return rows
