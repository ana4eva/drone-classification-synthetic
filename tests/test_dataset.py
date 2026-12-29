"""Tests for src/dataset.py.   Run with:   python -m pytest"""

import numpy as np

from src import dataset

# 2800 labels in the same 0,1,2,3,0,1,... pattern as the real data
LABELS = np.arange(2800) % 4


def test_split_sizes_are_70_15_15():
    train, validation, test = dataset.make_stratified_split(LABELS)
    assert len(train) + len(validation) + len(test) == 2800
    assert len(test) == 420
    assert len(validation) == 420
    assert len(train) == 1960


def test_split_has_no_overlap_and_uses_every_sample():
    train, validation, test = dataset.make_stratified_split(LABELS)
    assert len(set(train) & set(validation)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(validation) & set(test)) == 0
    assert set(np.concatenate([train, validation, test])) == set(range(2800))


def test_split_is_stratified():
    train, validation, test = dataset.make_stratified_split(LABELS)
    for subset in (train, validation, test):
        counts = np.bincount(LABELS[subset], minlength=4)
        assert counts.max() - counts.min() <= 1     # equal class counts (+/- 1)


def test_split_is_reproducible_with_same_seed():
    first = dataset.make_stratified_split(LABELS, seed=42)
    second = dataset.make_stratified_split(LABELS, seed=42)
    different = dataset.make_stratified_split(LABELS, seed=7)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[2], different[2])


def test_save_and_load_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(size=(2800, 100, 3))
    train, validation, test = dataset.make_stratified_split(LABELS)
    path = tmp_path / "processed.npz"
    dataset.save_processed_dataset(X, LABELS, train, validation, test, path)
    data = dataset.load_processed_dataset(path)
    X_test, y_test = dataset.get_subset(data, "test")
    np.testing.assert_array_equal(X_test, X[test])
    np.testing.assert_array_equal(y_test, LABELS[test])
