"""
Create, save and load the fixed train / validation / test split.

Why one fixed, saved split?
    We will compare five models. A comparison is only fair if every model is
    trained on exactly the same samples and tested on exactly the same unseen
    samples. So the split is made once, saved to disk, and re-used everywhere.

The three subsets:
    train      (70 %) - the model learns from these
    validation (15 %) - used during development to tune settings and to decide
                        when to stop training
    test       (15 %) - looked at only once, at the very end, to report results

The PyTorch helpers at the bottom (SignalDataset, make_data_loader) feed the
data to the neural networks in small random batches.
"""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from config import config
from src import data_loader


def make_stratified_split(y, test_fraction=None, validation_fraction=None, seed=None):
    """Split sample indices into train / validation / test, stratified by class.

    "Stratified" means every subset keeps the same class proportions as the
    full dataset (here 25 % of each class), so no subset is accidentally
    missing a class or dominated by one.

    We split the row INDICES (0..2799), not the data itself. Indices are small,
    and they let us always trace a sample back to its row in the original CSV.

    Returns
    -------
    train_indices, validation_indices, test_indices : sorted int arrays
    """
    if test_fraction is None:
        test_fraction = config.TEST_FRACTION
    if validation_fraction is None:
        validation_fraction = config.VALIDATION_FRACTION
    if seed is None:
        seed = config.RANDOM_SEED

    all_indices = np.arange(len(y))

    # Step 1: separate the test set (15 % of everything).
    remaining_indices, test_indices = train_test_split(
        all_indices, test_size=test_fraction, stratify=y, random_state=seed)

    # Step 2: split the remaining 85 % into train and validation.
    # The validation set must be 15 % of the WHOLE dataset, which is
    # 0.15 / 0.85 = 17.6 % of what is left.
    validation_share_of_remaining = validation_fraction / (1.0 - test_fraction)
    train_indices, validation_indices = train_test_split(
        remaining_indices, test_size=validation_share_of_remaining,
        stratify=y[remaining_indices], random_state=seed)

    return np.sort(train_indices), np.sort(validation_indices), np.sort(test_indices)


def save_processed_dataset(X, y, train_indices, validation_indices, test_indices, path=None):
    """Save the arrays and the split indices together in one compressed .npz file."""
    if path is None:
        path = config.PROCESSED_DATASET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y,
                        train_indices=train_indices,
                        validation_indices=validation_indices,
                        test_indices=test_indices)
    return path


def load_processed_dataset(path=None):
    """Load the saved file. Returns a plain dict of NumPy arrays.

    If the file does not exist yet, it is created from the CSV first, so
    calling code never has to worry about the order in which things are run.
    """
    if path is None:
        path = config.PROCESSED_DATASET_PATH
    if not path.exists():
        prepare_processed_dataset(path)
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def get_subset(data, subset_name):
    """Return (X, y) for "train", "validation" or "test" from a loaded dataset dict."""
    indices = data[f"{subset_name}_indices"]
    return data["X"][indices], data["y"][indices]


def prepare_processed_dataset(path=None):
    """Full Phase-3 data preparation: read the CSV, split it, save the result.

    Note that NO scaling is saved here. Scaling parameters must be learned from
    the training data of each specific model setup, so they are fitted in the
    training pipeline and saved next to each trained model.
    """
    X, y = data_loader.load_dataset()
    train_indices, validation_indices, test_indices = make_stratified_split(y)
    return save_processed_dataset(X, y, train_indices, validation_indices, test_indices, path)


# PyTorch helpers
def make_data_loader(X, y, batch_size, shuffle, seed=None):
    """Wrap NumPy arrays in a PyTorch DataLoader that yields (inputs, labels) batches.

    Why batches?  Computing the loss on all 1960 training signals at once for
    every weight update is slow; using one signal at a time is very noisy.
    Mini-batches (e.g. 32 signals) are the usual compromise.

    Why shuffle the training data?  So every epoch sees the batches in a new
    random order and the model cannot learn anything from the order itself.
    (Validation/test data is not shuffled: order does not matter there.)

    X : (n, time steps, channels) floats  -> float32 tensor (PyTorch's default precision)
    y : (n,) integer labels               -> int64 tensor (required by CrossEntropyLoss)
    """
    inputs = torch.as_tensor(X, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.long)
    generator = torch.Generator()
    generator.manual_seed(config.RANDOM_SEED if seed is None else seed)   # reproducible shuffling
    return DataLoader(TensorDataset(inputs, labels), batch_size=batch_size,
                      shuffle=shuffle, generator=generator)
