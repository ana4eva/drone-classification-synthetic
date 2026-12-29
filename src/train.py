"""
Training pipeline for all five models.

    Feature baselines (Logistic Regression, Random Forest):
        5-fold cross-validation on the training set  ->  fit on the full
        training set  ->  score on the validation set  ->  save with joblib.

    Neural networks (CNN, LSTM, GRU), one shared training loop:
        for every epoch:
            train on all training batches (forward, loss, backward, clip, step)
            evaluate on the validation set (no weight updates)
            keep a copy of the weights if the validation loss is the best so far
            stop early if it has not improved for EARLY_STOPPING_PATIENCE epochs
        ->  restore the best weights  ->  save checkpoint, history and curves.

The test set is never used here. It is reserved for the final evaluation
(evaluate.py).

Every trained model is saved together with everything prediction needs:
the input variant and, for networks, the standardiser fitted on training data.
"""

import copy
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from matplotlib.figure import Figure       # draws straight to a file; no pop-up window, no global settings changed
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import config
from src import dataset, feature_extraction, models, preprocessing


def run_name(model_name, variant_name):
    """File-name stem for one experiment, e.g. 'cnn__amplitude'."""
    return f"{model_name}__{variant_name}"


# 1. Feature baselines
def load_feature_split(variant_name):
    """Training and validation feature tables for one feature variant."""
    if not config.FEATURES_PATH.exists():
        feature_extraction.build_feature_table()
    table = pd.read_csv(config.FEATURES_PATH, index_col="row")
    columns = feature_extraction.select_feature_columns(variant_name)
    train = table[table["subset"] == "train"]
    validation = table[table["subset"] == "validation"]
    return (train[columns], train["label"].to_numpy(),
            validation[columns], validation["label"].to_numpy(), columns)


def train_feature_model(model_name, variant_name, models_dir=None):
    """Cross-validate, fit and save one feature-based model. Returns a result dict."""
    models_dir = models_dir or config.MODELS_DIR
    X_train, y_train, X_val, y_val, columns = load_feature_split(variant_name)
    start = time.time()

    # Cross-validation: split the training set into 5 parts; train on 4, score on the 5th,
    # rotate. Gives 5 accuracy estimates, and their spread shows how stable the model is.
    folds = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    cv_scores = cross_val_score(models.build_model(model_name), X_train, y_train,
                                cv=folds, scoring="accuracy")

    # Final model: fit on the whole training set, then check it on the validation set.
    model = models.build_model(model_name)
    model.fit(X_train, y_train)
    val_probabilities = model.predict_proba(X_val)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "model_name": model_name, "variant": variant_name,
                 "feature_columns": columns}, models_dir / f"{run_name(model_name, variant_name)}.joblib")

    return {
        "model": model_name, "variant": variant_name,
        "cv_accuracy_mean": cv_scores.mean(), "cv_accuracy_std": cv_scores.std(),
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "val_accuracy": accuracy_score(y_val, val_probabilities.argmax(axis=1)),
        "val_loss": log_loss(y_val, val_probabilities, labels=list(config.CLASS_NAMES)),
        "best_epoch": np.nan, "epochs_run": np.nan, "parameters": np.nan,
        "seconds": time.time() - start,
    }


def load_feature_model(model_name, variant_name, models_dir=None):
    """Load a saved feature model bundle: dict with 'model' and 'feature_columns'."""
    models_dir = models_dir or config.MODELS_DIR
    return joblib.load(models_dir / f"{run_name(model_name, variant_name)}.joblib")


# 2. Neural networks
def prepare_sequence_split(variant_name):
    """Training and validation inputs for one sequence variant, standardised.

    The standardiser is fitted on the training inputs only, then applied to both.
    """
    data = dataset.load_processed_dataset()
    X_train, y_train = dataset.get_subset(data, "train")
    X_val, y_val = dataset.get_subset(data, "validation")
    X_train = preprocessing.apply_input_variant(X_train, variant_name)
    X_val = preprocessing.apply_input_variant(X_val, variant_name)
    standardizer = preprocessing.ChannelStandardizer().fit(X_train)
    return standardizer.transform(X_train), y_train, standardizer.transform(X_val), y_val, standardizer


def run_one_epoch(model, loader, loss_function, optimizer=None):
    """One pass over a data loader. Trains if an optimizer is given, otherwise only evaluates.

    Returns (average loss, accuracy) over all samples in the loader.
    """
    training = optimizer is not None
    model.train(training)                 # train mode: dropout ON; eval mode: dropout OFF
    total_loss, total_correct, total_samples = 0.0, 0, 0

    # torch.set_grad_enabled(False) during evaluation: no gradients needed, saves time/memory
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            logits = model(inputs)                            # forward pass
            loss = loss_function(logits, labels)              # average loss of this batch
            if training:
                optimizer.zero_grad()                         # clear gradients from the last batch
                loss.backward()                               # backpropagation: compute gradients
                nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)  # cap update size
                optimizer.step()                              # update the weights
            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size
    return total_loss / total_samples, total_correct / total_samples


def plot_training_curves(history, title, path):
    """Loss and accuracy per epoch, for training and validation, with the best epoch marked."""
    history = pd.DataFrame(history)
    best_epoch = history.loc[history["val_loss"].idxmin(), "epoch"]
    fig = Figure(figsize=(12, 4))
    axes = fig.subplots(1, 2)
    for ax, metric, label in [(axes[0], "loss", "cross-entropy loss"), (axes[1], "accuracy", "accuracy")]:
        ax.plot(history["epoch"], history[f"train_{metric}"], label="training")
        ax.plot(history["epoch"], history[f"val_{metric}"], label="validation")
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
        ax.set_xlabel("epoch"); ax.set_ylabel(label); ax.grid(alpha=0.3); ax.legend()
    axes[0].set_yscale("log")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def train_neural_network(model_name, variant_name, max_epochs=None, models_dir=None,
                         metrics_dir=None, figures_dir=None, verbose=True):
    """Train one network on one input variant. Returns a result dict."""
    max_epochs = max_epochs or config.MAX_EPOCHS
    models_dir = models_dir or config.MODELS_DIR
    metrics_dir = metrics_dir or config.METRICS_DIR
    figures_dir = figures_dir or config.TRAINING_FIGURES_DIR
    name = run_name(model_name, variant_name)
    start = time.time()

    X_train, y_train, X_val, y_val, standardizer = prepare_sequence_split(variant_name)
    n_channels = X_train.shape[2]
    train_loader = dataset.make_data_loader(X_train, y_train, config.BATCH_SIZE, shuffle=True)
    val_loader = dataset.make_data_loader(X_val, y_val, config.BATCH_SIZE, shuffle=False)

    models.set_seed()                                   # identical initial weights on every run
    model = models.build_model(model_name, n_channels=n_channels)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    history = []
    best_val_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        train_loss, train_accuracy = run_one_epoch(model, train_loader, loss_function, optimizer)
        val_loss, val_accuracy = run_one_epoch(model, val_loader, loss_function)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "val_loss": val_loss, "val_accuracy": val_accuracy})

        if val_loss < best_val_loss:                     # new best -> remember these weights
            best_val_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.EARLY_STOPPING_PATIENCE:
            if verbose:
                print(f"  early stop at epoch {epoch} (no improvement since epoch {best_epoch})")
            break
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"  epoch {epoch:3d}  train loss {train_loss:.4f} acc {train_accuracy:.3f} | "
                  f"val loss {val_loss:.4f} acc {val_accuracy:.3f}")

    model.load_state_dict(best_weights)                 # keep the best epoch, not the last one

    # Save everything prediction will need.
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": model_name, "variant": variant_name, "n_channels": n_channels,
                "state_dict": best_weights, "standardizer": standardizer.to_dict(),
                "best_epoch": best_epoch}, models_dir / f"{name}.pt")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(metrics_dir / f"history_{name}.csv", index=False)
    plot_training_curves(history, f"{model_name.upper()} — input: {variant_name}",
                         figures_dir / f"curves_{name}.png")

    best = history[best_epoch - 1]
    return {
        "model": model_name, "variant": variant_name,
        "cv_accuracy_mean": np.nan, "cv_accuracy_std": np.nan,
        "train_accuracy": best["train_accuracy"], "val_accuracy": best["val_accuracy"],
        "val_loss": best["val_loss"], "best_epoch": best_epoch, "epochs_run": len(history),
        "parameters": models.count_parameters(model), "seconds": time.time() - start,
    }


def load_neural_network(model_name, variant_name, models_dir=None):
    """Load a saved network. Returns (model in eval mode, fitted standardiser, checkpoint dict)."""
    models_dir = models_dir or config.MODELS_DIR
    checkpoint = torch.load(models_dir / f"{run_name(model_name, variant_name)}.pt", weights_only=True)
    model = models.build_model(checkpoint["model_name"], n_channels=checkpoint["n_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    standardizer = preprocessing.ChannelStandardizer.from_dict(checkpoint["standardizer"])
    return model, standardizer, checkpoint


# 3. Everything
def train_all(model_names=None, variant_names=None):
    """Train every requested (model, variant) combination and save a summary table.

    model_names / variant_names default to everything in config. A variant that
    does not apply to a model type is skipped (e.g. 'amplitude' for Random Forest).
    """
    model_names = model_names or config.MODEL_NAMES
    results = []
    for model_name in model_names:
        is_feature_model = model_name in config.FEATURE_MODELS
        available = config.FEATURE_INPUT_VARIANTS if is_feature_model else list(config.SEQUENCE_INPUT_VARIANTS)
        for variant_name in (variant_names or available):
            if variant_name not in available:
                continue
            print(f"\n=== {model_name} | input: {variant_name} ===")
            if is_feature_model:
                result = train_feature_model(model_name, variant_name)
            else:
                result = train_neural_network(model_name, variant_name)
            print(f"  -> validation accuracy {result['val_accuracy']:.4f}, "
                  f"validation loss {result['val_loss']:.4f} ({result['seconds']:.0f} s)")
            results.append(result)

    summary = pd.DataFrame(results)
    if config.VALIDATION_SUMMARY_PATH.exists() and (model_names != config.MODEL_NAMES or variant_names):
        # partial run: update only the rows that were re-trained, keep the others
        previous = pd.read_csv(config.VALIDATION_SUMMARY_PATH)
        keys = set(zip(summary["model"], summary["variant"]))
        previous = previous[[(m, v) not in keys for m, v in zip(previous["model"], previous["variant"])]]
        summary = pd.concat([previous, summary], ignore_index=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.VALIDATION_SUMMARY_PATH, index=False)
    return summary
