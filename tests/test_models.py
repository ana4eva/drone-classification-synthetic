"""Tests for src/models.py and the PyTorch helpers in src/dataset.py."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from config import config
from src import dataset, models

BATCH, STEPS = 8, config.N_TIMESTEPS


@pytest.mark.parametrize("model_name", config.SEQUENCE_MODELS)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_sequence_models_output_one_logit_per_class(model_name, n_channels):
    model = models.build_model(model_name, n_channels=n_channels)
    logits = model(torch.randn(BATCH, STEPS, n_channels))
    assert logits.shape == (BATCH, config.N_CLASSES)


def test_gru_has_fewer_parameters_than_lstm():
    # LSTM has 4 weight blocks per layer (3 gates + candidate), GRU has 3 (2 gates + candidate)
    lstm = models.count_parameters(models.build_model("lstm"))
    gru = models.count_parameters(models.build_model("gru"))
    assert gru < lstm


def test_untrained_network_loss_is_close_to_ln4():
    """A fresh network has no preference between 4 classes: loss ≈ -ln(1/4) = 1.386."""
    models.set_seed(0)
    model = models.build_model("cnn").eval()
    inputs = torch.randn(256, STEPS, 1)
    labels = torch.randint(0, 4, (256,))
    loss = nn.CrossEntropyLoss()(model(inputs), labels).item()
    assert abs(loss - math.log(4)) < 0.15


@pytest.mark.parametrize("model_name", config.SEQUENCE_MODELS)
def test_networks_can_memorise_a_small_batch(model_name):
    """If a network cannot fit 16 examples, something in the model/loss/optimizer is broken.
    300 steps: the LSTM starts learning more slowly than the CNN and GRU (smaller initial
    gradients), so 150 steps was not always enough for it."""
    models.set_seed(0)
    model = models.build_model(model_name)
    inputs = torch.randn(16, STEPS, 1)
    labels = torch.arange(16) % 4
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.CrossEntropyLoss()
    for _ in range(300):
        optimizer.zero_grad()
        loss = loss_function(model(inputs), labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.3


@pytest.mark.parametrize("model_name", config.FEATURE_MODELS)
def test_feature_models_fit_and_give_probabilities(model_name):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(80, 21))
    labels = np.arange(80) % 4
    features[:, 0] += labels                   # make the task learnable
    model = models.build_model(model_name).fit(features, labels)
    probabilities = model.predict_proba(features[:5])
    assert probabilities.shape == (5, 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        models.build_model("svm")


def test_data_loader_batches_and_types():
    X = np.zeros((10, STEPS, 1))
    y = np.arange(10) % 4
    loader = dataset.make_data_loader(X, y, batch_size=4, shuffle=False)
    batches = list(loader)
    assert len(batches) == 3                                  # 4 + 4 + 2
    inputs, labels = batches[0]
    assert inputs.shape == (4, STEPS, 1)
    assert inputs.dtype == torch.float32 and labels.dtype == torch.long


def test_data_loader_shuffle_is_reproducible():
    X = np.arange(20, dtype=float).reshape(20, 1, 1)
    y = np.zeros(20, dtype=int)
    first = torch.cat([b[0].flatten() for b in dataset.make_data_loader(X, y, 5, shuffle=True)])
    second = torch.cat([b[0].flatten() for b in dataset.make_data_loader(X, y, 5, shuffle=True)])
    assert torch.equal(first, second)
    assert not torch.equal(first, torch.arange(20, dtype=torch.float32))   # it did shuffle
