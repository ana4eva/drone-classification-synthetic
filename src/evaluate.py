"""
Final evaluation on the held-out test set, plus robustness tests.

    1. TrainedModel        one interface for all 13 saved experiments:
                           raw signals (n, 100, 3) -> class probabilities.
                           It applies exactly the preprocessing used in training
                           (feature extraction, or variant + saved standardiser).
    2. Metrics             accuracy, precision, recall, F1, confusion matrix,
                           log loss, one-vs-rest ROC AUC, and drone-detection
                           counts (missed UAVs, false alarms).
    3. Test evaluation     every experiment on the 420 test signals, results
                           saved to outputs/metrics and outputs/figures/evaluation.
    4. Robustness tests    the same test signals with added noise or a changed
                           gain (loudness). Models are not retrained.

The test set was not used for any earlier decision (choice of features,
models, hyperparameters, epochs). Nothing in this file changes a model, so
running it again gives identical numbers.
"""

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

from config import config
from src import data_loader, dataset, feature_extraction, preprocessing, train

LABELS = list(config.CLASS_NAMES)                  # [0, 1, 2, 3]
CLASS_LABELS = list(config.CLASS_NAMES.values())   # ["Bird", "Drone", "Aircraft", "Stealth UAV"]


# 1. One interface for every trained model
def list_experiments():
    """All (model, variant) pairs that were trained, in a fixed order."""
    experiments = []
    for model_name in config.MODEL_NAMES:
        if model_name in config.FEATURE_MODELS:
            variants = config.FEATURE_INPUT_VARIANTS
        else:
            variants = list(config.SEQUENCE_INPUT_VARIANTS)
        experiments += [(model_name, variant_name) for variant_name in variants]
    return experiments


class TrainedModel:
    """A saved model plus the preprocessing it was trained with.

    Usage:
        model = TrainedModel("cnn", "shape_only")
        probabilities = model.predict_proba(X)     # X: raw signals, shape (n, 100, 3)
    """

    def __init__(self, model_name, variant_name, models_dir=None):
        self.model_name = model_name
        self.variant_name = variant_name
        self.name = train.run_name(model_name, variant_name)
        self.is_feature_model = model_name in config.FEATURE_MODELS
        if self.is_feature_model:
            bundle = train.load_feature_model(model_name, variant_name, models_dir)
            self.model = bundle["model"]
            self.feature_columns = bundle["feature_columns"]
        else:
            self.model, self.standardizer, _ = train.load_neural_network(model_name, variant_name, models_dir)

    def prepare_inputs(self, X):
        """Raw signals -> exactly the inputs this model saw during training."""
        X = np.asarray(X, dtype=float)
        if self.is_feature_model:
            # same 21 formulas as features.csv; then keep this variant's columns
            features = feature_extraction.extract_features(data_loader.get_amplitude_signal(X))
            return features[self.feature_columns]
        # channel selection (+ per-signal rescaling), then the training standardiser
        return self.standardizer.transform(preprocessing.apply_input_variant(X, self.variant_name))

    def predict_proba(self, X):
        """Probability of each class for each signal, shape (n, 4); rows sum to 1."""
        inputs = self.prepare_inputs(X)
        if self.is_feature_model:
            return self.model.predict_proba(inputs)
        with torch.no_grad():                                   # evaluation: no gradients
            logits = self.model(torch.as_tensor(inputs, dtype=torch.float32))
            return torch.softmax(logits, dim=1).numpy()         # logits -> probabilities

    def predict(self, X):
        """Predicted class label (0–3) for each signal."""
        return self.predict_proba(X).argmax(axis=1)


# 2. Metrics
def to_uav(labels):
    """Map 4-class labels to the 2-class drone-detection view: 1 = UAV, 0 = not UAV."""
    return np.isin(labels, config.UAV_CLASSES).astype(int)


def compute_metrics(y_true, probabilities):
    """All headline numbers for one experiment, as a flat dict.

    macro average = the plain mean over the 4 classes (each class counts equally).
    """
    y_true = np.asarray(y_true)
    y_pred = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    drone = LABELS.index(1)
    drone_precision, drone_recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[drone], average=None, zero_division=0)

    true_uav, predicted_uav = to_uav(y_true), to_uav(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "log_loss": log_loss(y_true, probabilities, labels=LABELS),
        # one-vs-rest ROC AUC, averaged over the 4 classes
        "roc_auc_ovr": roc_auc_score(y_true, probabilities, multi_class="ovr", labels=LABELS),
        "n_errors": int((y_true != y_pred).sum()),
        "drone_precision": drone_precision[0],
        "drone_recall": drone_recall[0],
        # drone-detection view (UAV = Drone or Stealth UAV)
        "uav_missed": int(((true_uav == 1) & (predicted_uav == 0)).sum()),         # false negatives
        "uav_false_alarms": int(((true_uav == 0) & (predicted_uav == 1)).sum()),   # false positives
        # how sure the model is: mean probability given to the class it chose
        "mean_confidence": probabilities.max(axis=1).mean(),
    }


def per_class_table(y_true, y_pred):
    """Precision, recall, F1 and support for every class, as a DataFrame."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    return pd.DataFrame({"class": CLASS_LABELS, "precision": precision, "recall": recall,
                         "f1": f1, "support": support})


# 3. Plots (matplotlib Figure API: no global settings are changed)
def plot_confusion_matrix(y_true, y_pred, title, ax):
    """Rows = true class, columns = predicted class. The diagonal holds correct predictions."""
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            value = matrix[i, j]
            ax.text(j, i, value, ha="center", va="center", fontsize=9,
                    color="white" if value > matrix.max() / 2 else ("black" if value else "lightgray"))
    ax.set_xticks(range(len(LABELS)), CLASS_LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), CLASS_LABELS, fontsize=8)
    ax.set_xlabel("predicted", fontsize=8)
    ax.set_ylabel("true", fontsize=8)
    ax.set_title(title, fontsize=9)
    return matrix


def plot_roc_curves(y_true, probabilities, title, ax):
    """One ROC curve per class (that class vs the other three)."""
    for label, class_name in config.CLASS_NAMES.items():
        is_class = (np.asarray(y_true) == label).astype(int)
        false_positive_rate, true_positive_rate, _ = roc_curve(is_class, probabilities[:, label])
        auc = roc_auc_score(is_class, probabilities[:, label])
        ax.plot(false_positive_rate, true_positive_rate, label=f"{class_name} (AUC {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    return path


def plot_all_confusion_matrices(y_true, predictions, path):
    """Grid of confusion matrices, one per experiment. predictions: {name: y_pred}."""
    names = list(predictions)
    n_columns = 5
    n_rows = int(np.ceil(len(names) / n_columns))
    fig = Figure(figsize=(3.2 * n_columns, 3.3 * n_rows))
    axes = fig.subplots(n_rows, n_columns).ravel()
    for ax, name in zip(axes, names):
        errors = int((np.asarray(y_true) != predictions[name]).sum())
        plot_confusion_matrix(y_true, predictions[name], f"{name}\n{errors} error(s)", ax)
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the TEST set (420 signals, 105 per class)")
    fig.tight_layout()
    return _save(fig, path)


# 4. Test-set evaluation
def load_test_set():
    """Raw test signals (n, 100, 3), labels and their row numbers in the original CSV."""
    data = dataset.load_processed_dataset()
    X_test, y_test = dataset.get_subset(data, "test")
    return X_test, y_test, data["test_indices"]


def evaluate_on_test(models_dir=None, metrics_dir=None, figures_dir=None, verbose=True):
    """Evaluate every experiment on the test set and save all results.

    Returns (summary DataFrame, per-class DataFrame, predictions DataFrame).
    """
    metrics_dir = metrics_dir or config.METRICS_DIR
    figures_dir = figures_dir or config.EVALUATION_FIGURES_DIR
    X_test, y_test, rows = load_test_set()

    summary, per_class, reports = [], [], []
    predictions = pd.DataFrame({"row": rows, "true_label": y_test,
                                "true_class": [config.CLASS_NAMES[k] for k in y_test]})
    predicted_labels = {}
    for model_name, variant_name in list_experiments():
        model = TrainedModel(model_name, variant_name, models_dir)
        probabilities = model.predict_proba(X_test)
        y_pred = probabilities.argmax(axis=1)
        predicted_labels[model.name] = y_pred

        metrics = compute_metrics(y_test, probabilities)
        summary.append({"model": model_name, "variant": variant_name, **metrics})
        table = per_class_table(y_test, y_pred)
        table.insert(0, "variant", variant_name)
        table.insert(0, "model", model_name)
        per_class.append(table)
        reports.append(f"=== {model.name} ===\n" + classification_report(
            y_test, y_pred, labels=LABELS, target_names=CLASS_LABELS, digits=4, zero_division=0))
        predictions[f"{model.name}__predicted"] = y_pred
        predictions[f"{model.name}__confidence"] = probabilities.max(axis=1)

        # ROC curves for every experiment
        fig = Figure(figsize=(5, 4.5))
        plot_roc_curves(y_test, probabilities, f"ROC, one class vs rest: {model.name}", fig.subplots())
        _save(fig, figures_dir / f"roc_{model.name}.png")
        if verbose:
            print(f"  {model.name:<34} accuracy {metrics['accuracy']:.4f}  macro F1 {metrics['macro_f1']:.4f}"
                  f"  errors {metrics['n_errors']}  log loss {metrics['log_loss']:.4f}")

    summary = pd.DataFrame(summary)
    per_class = pd.concat(per_class, ignore_index=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(metrics_dir / config.TEST_SUMMARY_PATH.name, index=False)
    per_class.to_csv(metrics_dir / config.TEST_PER_CLASS_PATH.name, index=False)
    predictions.to_csv(metrics_dir / config.TEST_PREDICTIONS_PATH.name, index=False)
    (metrics_dir / config.TEST_REPORTS_PATH.name).write_text("\n".join(reports), encoding="utf-8")
    plot_all_confusion_matrices(y_test, predicted_labels, figures_dir / "confusion_matrices_test.png")
    return summary, per_class, predictions


def accuracy_by_split(models_dir=None, metrics_dir=None):
    """Accuracy and error count of every final (saved) model on train, validation and test.

    Measured in evaluation mode (dropout off, weights fixed). This differs from the
    'train_accuracy' column of validation_summary.csv, which for networks is the running
    accuracy recorded during a training epoch (dropout on, weights still changing).
    Comparing train with test accuracy shows whether a model overfits.
    """
    metrics_dir = metrics_dir or config.METRICS_DIR
    data = dataset.load_processed_dataset()
    subsets = {name: dataset.get_subset(data, name) for name in ["train", "validation", "test"]}
    rows = []
    for model_name, variant_name in list_experiments():
        model = TrainedModel(model_name, variant_name, models_dir)
        row = {"model": model_name, "variant": variant_name}
        for name, (X, y) in subsets.items():
            y_pred = model.predict(X)
            row[f"{name}_accuracy"] = accuracy_score(y, y_pred)
            row[f"{name}_errors"] = int((y_pred != y).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(metrics_dir / config.ACCURACY_BY_SPLIT_PATH.name, index=False)
    return table


# 5. Robustness tests
def rebuild_channels(amplitude):
    """Amplitude (n, 100) -> (n, 100, 3) with velocity and energy recomputed exactly as
    in the dataset (velocity = np.gradient(amplitude), energy = |amplitude|)."""
    amplitude = np.asarray(amplitude, dtype=float)
    return np.stack([amplitude, np.gradient(amplitude, axis=1), np.abs(amplitude)], axis=2)


def add_noise(X, snr_db, rng):
    """Add white Gaussian noise at a given signal-to-noise ratio (in dB).

    SNR is measured against each signal's own power (its variance), so every class
    gets equally "bad" noise relative to its strength:
        noise power = signal power / 10^(SNR/10)
    """
    amplitude = data_loader.get_amplitude_signal(X)
    signal_power = amplitude.var(axis=1, keepdims=True)
    noise_std = np.sqrt(signal_power / 10 ** (snr_db / 10))
    return rebuild_channels(amplitude + rng.normal(size=amplitude.shape) * noise_std)


def change_gain(X, factor):
    """Multiply every signal by `factor` (the whole signal, including any offset)."""
    return rebuild_channels(data_loader.get_amplitude_signal(X) * factor)


def robustness_test(kind, levels=None, repeats=None, models_dir=None, metrics_dir=None, verbose=True):
    """Accuracy and macro F1 of every experiment on modified test signals.

    kind = "noise" (levels = SNR in dB) or "gain" (levels = multiplication factors).
    Every model sees exactly the same modified signals (same random noise), so the
    comparison between models is fair.
    """
    if kind not in ("noise", "gain"):
        raise ValueError("kind must be 'noise' or 'gain'")
    levels = levels or (config.NOISE_SNR_DB if kind == "noise" else config.GAIN_FACTORS)
    repeats = (repeats or config.ROBUSTNESS_REPEATS) if kind == "noise" else 1   # gain is not random
    metrics_dir = metrics_dir or config.METRICS_DIR
    X_test, y_test, _ = load_test_set()
    trained = [TrainedModel(m, v, models_dir) for m, v in list_experiments()]

    rows = []
    for level in levels:
        for repeat in range(repeats):
            if kind == "noise":
                rng = np.random.default_rng([config.RANDOM_SEED, repeat])   # same noise for every model
                X_modified = add_noise(X_test, level, rng)
            else:
                X_modified = change_gain(X_test, level)
            for model in trained:
                y_pred = model.predict(X_modified)
                rows.append({"model": model.model_name, "variant": model.variant_name, "level": level,
                             "repeat": repeat, "accuracy": accuracy_score(y_test, y_pred),
                             "macro_f1": precision_recall_fscore_support(
                                 y_test, y_pred, labels=LABELS, average="macro", zero_division=0)[2]})
        if verbose:
            print(f"  {kind} level {level}: done")

    results = pd.DataFrame(rows)
    path = config.ROBUSTNESS_NOISE_PATH if kind == "noise" else config.ROBUSTNESS_GAIN_PATH
    metrics_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(metrics_dir / path.name, index=False)
    return results


def summarise_robustness(results):
    """Mean accuracy per experiment and level: a table with one column per level."""
    table = (results.assign(experiment=results["model"] + "__" + results["variant"])
             .groupby(["experiment", "level"], sort=False)["accuracy"].mean().unstack("level"))
    return table


MODEL_COLOURS = {"logistic_regression": "tab:blue", "random_forest": "tab:green",
                 "cnn": "tab:orange", "lstm": "tab:red", "gru": "tab:purple"}
VARIANT_STYLES = {"all_features": "-", "amplitude": "-", "all_channels": "--", "shape_only": ":"}


def plot_robustness(results, kind, path=None, ax=None):
    """Accuracy against noise level (or gain), one line per experiment."""
    table = summarise_robustness(results)
    own_figure = ax is None
    if own_figure:
        fig = Figure(figsize=(9, 5.5))
        ax = fig.subplots()
    for experiment, values in table.iterrows():
        model_name, variant_name = experiment.split("__")
        ax.plot(values.index, values.values, marker="o", ms=4, color=MODEL_COLOURS[model_name],
                ls=VARIANT_STYLES[variant_name], label=experiment)
    if kind == "noise":
        ax.set_xlabel("signal-to-noise ratio (dB)   <- more noise")
        ax.invert_xaxis()
    else:
        ax.set_xlabel("gain factor (1.0 = original loudness)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(table.columns, [str(g) for g in table.columns])
    ax.axhline(0.25, color="gray", ls=":", lw=1)
    ax.text(ax.get_xlim()[1], 0.26, " chance (25 %)", color="gray", fontsize=8, ha="right")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.set_title("Robustness to added noise" if kind == "noise" else "Robustness to a change in loudness (gain)")
    if own_figure and path is not None:
        fig.tight_layout()
        _save(fig, path)
    return ax


# 6. Everything
def evaluate_all(verbose=True):
    """Test-set evaluation + both robustness tests; saves every table and figure."""
    if verbose:
        print("Test-set evaluation:")
    summary, per_class, predictions = evaluate_on_test(verbose=verbose)
    if verbose:
        print("Accuracy of the final models on train / validation / test")
    accuracy_by_split()
    if verbose:
        print("Robustness: added noise")
    noise = robustness_test("noise", verbose=verbose)
    plot_robustness(noise, "noise", config.EVALUATION_FIGURES_DIR / "robustness_noise.png")
    if verbose:
        print("Robustness: gain change")
    gain = robustness_test("gain", verbose=verbose)
    plot_robustness(gain, "gain", config.EVALUATION_FIGURES_DIR / "robustness_gain.png")
    return summary, noise, gain
