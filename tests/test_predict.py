"""Tests for src/predict.py. Inputs and outputs go to temporary folders; small models
are trained into tmp_path so the saved project models are not needed or touched."""

import numpy as np
import pandas as pd
import pytest

from config import config
from src import dataset, evaluate, predict, train

needs_data = pytest.mark.skipif(not config.PROCESSED_DATASET_PATH.exists(), reason="processed data missing")


def make_amplitude(n=3, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 100))


@pytest.mark.parametrize("shape_maker", [
    lambda a: a[0],                                       # (100,)
    lambda a: a,                                          # (n, 100)
    lambda a: evaluate.rebuild_channels(a),               # (n, 100, 3)
    lambda a: evaluate.rebuild_channels(a).reshape(len(a), 300),   # (n, 300) dataset rows
])
def test_to_signal_array_accepts_all_layouts(shape_maker):
    amplitude = make_amplitude()
    signals = predict.to_signal_array(shape_maker(amplitude))
    assert signals.shape[1:] == (100, 3)
    np.testing.assert_allclose(signals[:, :, 0], amplitude[:len(signals)])
    np.testing.assert_allclose(signals, evaluate.rebuild_channels(amplitude[:len(signals)]))


@pytest.mark.parametrize("bad", [np.zeros((2, 99)), np.zeros((2, 100, 2)), np.zeros((2, 5, 5, 5))])
def test_to_signal_array_rejects_wrong_shapes(bad):
    with pytest.raises(ValueError):
        predict.to_signal_array(bad)


def test_to_signal_array_rejects_missing_values():
    amplitude = make_amplitude()
    amplitude[1, 50] = np.nan
    with pytest.raises(ValueError, match="missing"):
        predict.to_signal_array(amplitude)


def test_to_signal_array_rejects_constant_signal():
    amplitude = make_amplitude()
    amplitude[2] = 0.7                     # a flat line: skewness/kurtosis would be NaN
    with pytest.raises(ValueError, match="constant"):
        predict.to_signal_array(amplitude)


def test_channel_consistency_detects_wrong_velocity():
    signals = evaluate.rebuild_channels(make_amplitude())
    assert predict.channel_consistency(signals) < 1e-12
    signals[:, :, 1] += 0.5
    assert predict.channel_consistency(signals) > 0.1


def test_safe_file_name():
    assert predict.safe_file_name("row 12 (test)") == "row_12_test"
    assert predict.safe_file_name("file#3") == "file_3"


@needs_data
def test_load_input_file_csv_and_npy(tmp_path):
    rows = predict.export_examples(rows_per_class=1, output_dir=tmp_path)
    data = dataset.load_processed_dataset()
    assert set(rows) <= set(data["test_indices"])               # only test-set rows are exported

    signals, labels, ids = predict.load_input_file(tmp_path / "test_examples.csv")
    np.testing.assert_allclose(signals, data["X"][rows])        # CSV round trip is exact
    np.testing.assert_array_equal(labels, data["y"][rows])
    assert len(ids) == 4

    signals_npy, labels_npy, _ = predict.load_input_file(tmp_path / "test_examples_amplitude.npy")
    assert labels_npy is None
    np.testing.assert_allclose(signals_npy, data["X"][rows], atol=1e-12)   # channels rebuilt exactly


@needs_data
def test_load_dataset_rows_reports_subset():
    data = dataset.load_processed_dataset()
    train_row, test_row = data["train_indices"][0], data["test_indices"][0]
    _, labels, ids = predict.load_dataset_rows([train_row, test_row])
    assert "(train)" in ids[0] and "(test)" in ids[1]
    np.testing.assert_array_equal(labels, data["y"][[train_row, test_row]])
    with pytest.raises(ValueError):
        predict.load_dataset_rows([len(data["y"])])


@needs_data
def test_out_of_range_features():
    X, _ = dataset.get_subset(dataset.load_processed_dataset(), "train")
    assert predict.out_of_range_features(X[:5]) == [[]] * 5      # training signals are inside their own range
    huge_noise = evaluate.rebuild_channels(np.random.default_rng(0).normal(scale=50, size=(1, 100)))
    assert "std" in predict.out_of_range_features(huge_noise)[0]


@needs_data
def test_run_prediction_writes_csv_and_figures(tmp_path):
    train.train_feature_model("logistic_regression", "all_features", models_dir=tmp_path)
    data = dataset.load_processed_dataset()
    rows = data["test_indices"][:3]
    result = predict.run_prediction(rows=rows, model_name="logistic_regression", variant_name="all_features",
                                    output_dir=tmp_path / "out", models_dir=tmp_path)
    assert len(result) == 3
    probabilities = result[[f"P({name})" for name in config.CLASS_NAMES.values()]].to_numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-9)
    assert (result["confidence"] == probabilities.max(axis=1)).all()
    saved = pd.read_csv(tmp_path / "out" / "predictions_dataset_rows__logistic_regression__all_features.csv")
    assert len(saved) == 3
    assert len(list((tmp_path / "out" / "dataset_rows__logistic_regression__all_features").glob("*.png"))) == 3


def test_run_prediction_needs_exactly_one_input():
    with pytest.raises(ValueError):
        predict.run_prediction()
    with pytest.raises(ValueError):
        predict.run_prediction(input_path="a.csv", rows=[1])
