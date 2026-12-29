"""Tests for src/evaluate.py. Models are trained into temporary folders; the saved project
models and results are not touched."""

import numpy as np
import pandas as pd
import pytest

from config import config
from src import data_loader, dataset, evaluate, train

needs_data = pytest.mark.skipif(not config.PROCESSED_DATASET_PATH.exists(), reason="processed data missing")


def test_list_experiments():
    experiments = evaluate.list_experiments()
    assert len(experiments) == 13 and len(set(experiments)) == 13


def test_compute_metrics_perfect_predictions():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    metrics = evaluate.compute_metrics(y, np.eye(4)[y] * 0.97 + 0.0075)   # rows sum to 1
    assert metrics["accuracy"] == 1 and metrics["macro_f1"] == 1 and metrics["n_errors"] == 0
    assert metrics["roc_auc_ovr"] == 1 and metrics["uav_missed"] == 0 and metrics["uav_false_alarms"] == 0


def test_compute_metrics_counts_drone_detection_errors():
    y_true = np.array([1, 3, 0, 2, 1, 0])
    y_pred = np.array([0, 1, 1, 2, 1, 0])   # Drone->Bird (missed UAV), Stealth->Drone (still a UAV), Bird->Drone (false alarm)
    metrics = evaluate.compute_metrics(y_true, np.eye(4)[y_pred] * 0.9 + 0.025)
    assert metrics["n_errors"] == 3
    assert metrics["uav_missed"] == 1
    assert metrics["uav_false_alarms"] == 1
    assert metrics["drone_recall"] == pytest.approx(1 / 2)       # 1 of 2 true drones found
    assert metrics["drone_precision"] == pytest.approx(1 / 3)    # 1 of 3 "drone" predictions correct


@needs_data
def test_rebuild_channels_reproduces_dataset():
    X, _ = dataset.get_subset(dataset.load_processed_dataset(), "test")
    np.testing.assert_allclose(evaluate.rebuild_channels(data_loader.get_amplitude_signal(X)), X, atol=1e-12)
    np.testing.assert_allclose(evaluate.change_gain(X, 1.0), X, atol=1e-12)


def test_add_noise_has_requested_snr():
    rng = np.random.default_rng(0)
    amplitude = np.sin(np.linspace(0, 40, 100))[None, :].repeat(500, axis=0)
    X = evaluate.rebuild_channels(amplitude)
    noisy = evaluate.add_noise(X, snr_db=10, rng=rng)
    noise = noisy[:, :, 0] - amplitude
    measured_snr = 10 * np.log10(amplitude.var() / noise.var())
    assert measured_snr == pytest.approx(10, abs=0.2)
    np.testing.assert_allclose(noisy[:, :, 2], np.abs(noisy[:, :, 0]))        # energy still |amplitude|


def test_robustness_rejects_unknown_kind():
    with pytest.raises(ValueError):
        evaluate.robustness_test("blur")


@needs_data
def test_trained_feature_model_matches_feature_table(tmp_path):
    """TrainedModel recomputes features from raw signals; they must give the same
    probabilities as the stored features.csv used for training."""
    train.train_feature_model("logistic_regression", "shape_only", models_dir=tmp_path)
    trained = evaluate.TrainedModel("logistic_regression", "shape_only", models_dir=tmp_path)
    data = dataset.load_processed_dataset()
    rows = data["validation_indices"][:50]
    table = pd.read_csv(config.FEATURES_PATH, index_col="row").loc[rows, trained.feature_columns]
    np.testing.assert_allclose(trained.predict_proba(data["X"][rows]),
                               trained.model.predict_proba(table), atol=1e-9)


@needs_data
def test_trained_network_probabilities(tmp_path):
    train.train_neural_network("cnn", "shape_only", max_epochs=1, models_dir=tmp_path,
                               metrics_dir=tmp_path, figures_dir=tmp_path, verbose=False)
    trained = evaluate.TrainedModel("cnn", "shape_only", models_dir=tmp_path)
    X, _ = dataset.get_subset(dataset.load_processed_dataset(), "validation")
    probabilities = trained.predict_proba(X[:20])
    assert probabilities.shape == (20, 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    # shape_only: a louder copy of the signal must get the same prediction
    np.testing.assert_allclose(trained.predict_proba(evaluate.change_gain(X[:20], 3.0)), probabilities, atol=1e-4)
