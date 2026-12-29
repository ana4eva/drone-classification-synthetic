"""Tests for src/train.py and the Phase-6 helpers. All outputs go to temporary folders."""

import numpy as np
import pytest
import torch
from torch import nn

from config import config
from src import dataset, models, preprocessing, train

needs_data = pytest.mark.skipif(not config.PROCESSED_DATASET_PATH.exists(), reason="processed data missing")


@pytest.mark.parametrize("variant, channels", [("amplitude", 1), ("all_channels", 3), ("shape_only", 1)])
def test_apply_input_variant_shapes(variant, channels):
    X = np.random.default_rng(0).normal(size=(5, 100, 3))
    assert preprocessing.apply_input_variant(X, variant).shape == (5, 100, channels)


def test_shape_only_variant_removes_loudness():
    X = np.random.default_rng(0).normal(size=(5, 100, 3))
    X_loud = X * 7.0
    np.testing.assert_allclose(preprocessing.apply_input_variant(X, "shape_only"),
                               preprocessing.apply_input_variant(X_loud, "shape_only"), atol=1e-6)


def test_run_one_epoch_evaluation_does_not_change_weights():
    models.set_seed(0)
    model = models.build_model("cnn")
    loader = dataset.make_data_loader(np.random.default_rng(0).normal(size=(20, 100, 1)),
                                      np.arange(20) % 4, batch_size=8, shuffle=False)
    before = [p.clone() for p in model.parameters()]
    loss, accuracy = train.run_one_epoch(model, loader, nn.CrossEntropyLoss())     # no optimizer
    assert loss > 0 and 0 <= accuracy <= 1
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


@needs_data
def test_train_and_reload_network(tmp_path):
    result = train.train_neural_network("cnn", "amplitude", max_epochs=2, models_dir=tmp_path,
                                        metrics_dir=tmp_path, figures_dir=tmp_path, verbose=False)
    assert result["epochs_run"] == 2 and 1 <= result["best_epoch"] <= 2
    assert (tmp_path / "cnn__amplitude.pt").exists()
    assert (tmp_path / "history_cnn__amplitude.csv").exists()
    assert (tmp_path / "curves_cnn__amplitude.png").exists()

    # The reloaded model must give exactly the predictions the saved validation loss came from.
    model, standardizer, checkpoint = train.load_neural_network("cnn", "amplitude", models_dir=tmp_path)
    _, _, X_val, y_val, _ = train.prepare_sequence_split("amplitude")
    with torch.no_grad():
        logits = model(torch.as_tensor(X_val, dtype=torch.float32))
    loss = nn.CrossEntropyLoss()(logits, torch.as_tensor(y_val)).item()
    assert abs(loss - result["val_loss"]) < 1e-4


@needs_data
def test_train_feature_model(tmp_path):
    result = train.train_feature_model("logistic_regression", "shape_only", models_dir=tmp_path)
    assert 0 <= result["cv_accuracy_mean"] <= 1
    bundle = train.load_feature_model("logistic_regression", "shape_only", models_dir=tmp_path)
    assert len(bundle["feature_columns"]) == 16
