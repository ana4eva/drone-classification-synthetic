"""Whole-project checks: imports, command line, reproducibility, environment.

Everything that writes files writes to a temporary folder (tmp_path).
"""

import importlib
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import config
from src import data_loader, dataset, evaluate, train

PROJECT_ROOT = Path(__file__).resolve().parent.parent
needs_data = pytest.mark.skipif(not config.PROCESSED_DATASET_PATH.exists(), reason="processed data missing")
needs_models = pytest.mark.skipif(not (config.MODELS_DIR / "gru__shape_only.pt").exists(),
                                  reason="trained models missing")


# 1. Every module imports without errors
@pytest.mark.parametrize("module", ["config.config", "src.data_loader", "src.preprocessing", "src.dataset",
                                    "src.feature_extraction", "src.models", "src.train", "src.evaluate",
                                    "src.predict", "main"])
def test_module_imports(module):
    importlib.import_module(module)


# 2. The installed packages are the versions pinned in requirements.txt
def test_installed_versions_match_requirements():
    pins = re.findall(r"^([A-Za-z0-9_\-]+)==([^\s#]+)", (PROJECT_ROOT / "requirements.txt").read_text(),
                      flags=re.MULTILINE)
    assert len(pins) >= 9
    for package, pinned in pins:
        installed = version(package).split("+")[0]          # "2.14.1+cpu" -> "2.14.1"
        assert installed == pinned, f"{package}: installed {installed}, requirements.txt says {pinned}"


# 3. Command line: bad arguments give a clear error (exit code 2), not a crash
def run_main(*arguments):
    return subprocess.run([sys.executable, "main.py", *arguments], cwd=PROJECT_ROOT,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("arguments, message", [
    (["predict"], "exactly one of --input or --rows"),
    (["predict", "--input", "x.csv", "--rows", "5"], "exactly one of --input or --rows"),
    (["predict", "--rows", "5", "--model", "random_forest", "--variant", "amplitude"], "--variant for"),
    (["fly-the-drone"], "invalid choice"),
])
def test_command_line_rejects_bad_arguments(arguments, message):
    result = run_main(*arguments)
    assert result.returncode == 2
    assert message in result.stderr


# 4. Reproducibility
@needs_data
def test_saved_split_equals_a_fresh_split_of_the_original_csv():
    """The saved split can be recreated from the CSV and the seed alone."""
    X, y = data_loader.load_dataset()
    saved = dataset.load_processed_dataset()
    np.testing.assert_array_equal(saved["X"], X)
    np.testing.assert_array_equal(saved["y"], y)
    for name, fresh in zip(["train", "validation", "test"], dataset.make_stratified_split(y)):
        np.testing.assert_array_equal(saved[f"{name}_indices"], fresh)


@needs_data
def test_network_training_is_deterministic(tmp_path):
    """Two runs with the same seed give exactly the same training history."""
    histories = []
    for run in ["a", "b"]:
        folder = tmp_path / run
        train.train_neural_network("gru", "amplitude", max_epochs=2, models_dir=folder,
                                   metrics_dir=folder, figures_dir=folder, verbose=False)
        histories.append(pd.read_csv(folder / "history_gru__amplitude.csv"))
    pd.testing.assert_frame_equal(histories[0], histories[1], check_exact=True)


# 5. Accuracy on every subset
@needs_data
@needs_models
def test_accuracy_by_split_table(tmp_path):
    table = evaluate.accuracy_by_split(metrics_dir=tmp_path)
    assert (tmp_path / config.ACCURACY_BY_SPLIT_PATH.name).exists()
    assert len(table) == 13
    for subset, size in [("train", 1960), ("validation", 420), ("test", 420)]:
        accuracy, errors = table[f"{subset}_accuracy"], table[f"{subset}_errors"]
        assert accuracy.between(0, 1).all()
        np.testing.assert_allclose(accuracy, 1 - errors / size)
