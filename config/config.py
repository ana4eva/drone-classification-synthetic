"""
The single place for all project settings.

Why a config file?
    If a path, the random seed or a hyperparameter were typed directly inside
    several scripts, changing it would mean hunting through every file (and
    forgetting one is a classic source of bugs). Instead, every module imports
    its settings from here.
"""

from pathlib import Path

# 1. Paths

# Path(__file__) is this file: <project>/config/config.py
# .resolve().parent.parent climbs two levels up to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The original dataset (read-only).
RAW_CSV_PATH = PROJECT_ROOT / "astra_dataset.csv"

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"   # saved, reusable processed arrays
MODELS_DIR = PROJECT_ROOT / "models"          # trained model files (checkpoints)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# 2. Dataset description

# Each CSV row = 100 time steps x 3 features, flattened as
#   [amp_0, vel_0, energy_0, amp_1, vel_1, energy_1, ..., amp_99, vel_99, energy_99, label]
N_TIMESTEPS = 100
FEATURE_NAMES = ["amplitude", "velocity", "energy"]   # velocity = np.gradient(amplitude), energy = |amplitude|
N_FEATURES_PER_STEP = len(FEATURE_NAMES)              # = 3
LABEL_COLUMN = "label"

# Integer label -> human-readable class name (from the dataset documentation)
CLASS_NAMES = {
    0: "Bird",
    1: "Drone",
    2: "Aircraft",
    3: "Stealth UAV",
}
N_CLASSES = len(CLASS_NAMES)

# Frequencies in this project are in "cycles per sample" because the dataset
# does not state a sampling rate.

# 3. Reproducibility and data splitting

# A fixed random seed makes "random" operations (shuffling, splits, weight
# initialisation) repeat exactly, so results can be reproduced.
RANDOM_SEED = 42

# Fractions of the full dataset. The remaining 70 % is used for training.
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15

# 4. Processed data

# One file holding the full (n, 100, 3) array, the labels and the fixed split
# indices. Every model loads this file, so all models see identical splits.
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "astra_processed.npz"

# Small constant added to standard deviations before dividing, so a perfectly
# flat signal (std = 0) can never cause a division by zero.
EPSILON = 1e-8

# 5. Spectral analysis and feature extraction

# No sampling rate is known, so we use fs = 1. Every frequency is then in
# "cycles per sample", and the highest observable frequency (Nyquist) is 0.5.
SAMPLING_RATE = 1.0

# Short-Time Fourier Transform (STFT) settings.
#   window length 32 -> frequency resolution 1/32 ≈ 0.031 cycles/sample
#   overlap 28       -> the window moves 4 samples at a time -> 18 time frames
# (the trade-off behind this choice is shown in notebooks/03_feature_extraction.ipynb)
STFT_WINDOW = "hann"
STFT_WINDOW_LENGTH = 32
STFT_OVERLAP = 28

# Frequency bands (cycles/sample) used for band-power features. Chosen from the
# training-set spectra: Bird energy sits below 0.1, Drone tones between 0.1 and 0.3,
# and only broadband noise (Stealth UAV) reaches far above 0.3.
FREQUENCY_BANDS = {
    "low": (0.0, 0.1),
    "mid": (0.1, 0.3),
    "high": (0.3, 0.5),
}

# Spectral roll-off: the frequency below which this fraction of the power lies.
SPECTRAL_ROLLOFF_FRACTION = 0.85

# Table of extracted features (one row per sample) for inspection and the baselines.
FEATURES_PATH = PROCESSED_DATA_DIR / "features.csv"

# 6. Model settings

# The five models, in the order they are built and compared (simple -> complex).
MODEL_NAMES = ["logistic_regression", "random_forest", "cnn", "lstm", "gru"]
FEATURE_MODELS = ["logistic_regression", "random_forest"]   # use the 21 hand-made features
SEQUENCE_MODELS = ["cnn", "lstm", "gru"]                    # use the raw signal sequence

# Logistic Regression: C = 1 / (strength of regularisation). Smaller C = simpler model.
LOGISTIC_REGRESSION_C = 1.0
LOGISTIC_REGRESSION_MAX_ITERATIONS = 2000

# Random Forest: number of trees voting together.
RANDOM_FOREST_N_TREES = 300

# 1D CNN: number of filters in each of the three convolution layers, and their sizes.
CNN_FILTERS = [16, 32, 64]
CNN_KERNEL_SIZES = [7, 5, 3]
CNN_HIDDEN_UNITS = 32          # neurons in the fully connected layer before the output

# LSTM / GRU: size of the hidden state ("memory") carried from step to step.
RNN_HIDDEN_SIZE = 64
RNN_NUM_LAYERS = 1

# Dropout: fraction of neurons randomly switched off during training (reduces overfitting).
DROPOUT = 0.3

# 7. Training
BATCH_SIZE = 32                 # signals per weight update
LEARNING_RATE = 0.001           # Adam step size (0.01 made the LSTM unstable)
MAX_EPOCHS = 80                 # upper limit; early stopping usually ends training sooner
EARLY_STOPPING_PATIENCE = 15    # stop after this many epochs without a better validation loss
GRADIENT_CLIP_NORM = 1.0        # cap on the size of each update (stabilises LSTM/GRU)
CV_FOLDS = 5                    # cross-validation folds for the feature baselines

# Input variants: the same models are trained on differently prepared inputs, to
# find out which information each model relies on.
#   amplitude     the signal x[n] (1 channel), standardised with training statistics
#   all_channels  amplitude + velocity + energy (3 channels), as the dataset authors intended
#   shape_only    amplitude, but every signal rescaled on its own (no loudness/offset clue)
SEQUENCE_INPUT_VARIANTS = {
    "amplitude":    {"channels": ["amplitude"], "per_sample_normalize": False},
    "all_channels": {"channels": ["amplitude", "velocity", "energy"], "per_sample_normalize": False},
    "shape_only":   {"channels": ["amplitude"], "per_sample_normalize": True},
}
#   all_features  all 21 features
#   shape_only    the 16 features that do not change when a signal gets louder
FEATURE_INPUT_VARIANTS = ["all_features", "shape_only"]

TRAINING_FIGURES_DIR = FIGURES_DIR / "training"
VALIDATION_SUMMARY_PATH = METRICS_DIR / "validation_summary.csv"

# 8. Evaluation
EVALUATION_FIGURES_DIR = FIGURES_DIR / "evaluation"
TEST_SUMMARY_PATH = METRICS_DIR / "test_summary.csv"                # one row per experiment
TEST_PER_CLASS_PATH = METRICS_DIR / "test_per_class.csv"            # precision/recall/F1 per class
TEST_PREDICTIONS_PATH = METRICS_DIR / "test_predictions.csv"        # every test signal, every experiment
TEST_REPORTS_PATH = METRICS_DIR / "test_classification_reports.txt"
ROBUSTNESS_NOISE_PATH = METRICS_DIR / "robustness_noise.csv"
ROBUSTNESS_GAIN_PATH = METRICS_DIR / "robustness_gain.csv"
ACCURACY_BY_SPLIT_PATH = METRICS_DIR / "accuracy_by_split.csv"     # final models on train / validation / test

# Our "drone detection" framing (an interpretation, not part of the dataset):
# Drone and Stealth UAV are unmanned aircraft -> "UAV"; Bird and Aircraft -> "not UAV".
UAV_CLASSES = [1, 3]

# Robustness tests on the test signals (models are not retrained):
#   noise: white Gaussian noise added at a signal-to-noise ratio (dB) relative to each
#          signal's own power. 20 dB = noise power 1 % of the signal, 0 dB = equal power.
#   gain:  every signal multiplied by a constant, as when a target is nearer or further away.
NOISE_SNR_DB = [30, 20, 15, 10, 5, 0]
GAIN_FACTORS = [0.5, 0.75, 1.0, 1.5, 2.0]
ROBUSTNESS_REPEATS = 3          # noise is random: average over 3 different noise draws

# 9. Prediction

# Default model: CNN on the amplitude channel, the best all-round result on the test set
# (100 % clean test accuracy, 72 % at 0 dB noise, >= 99.5 % under gain changes).
DEFAULT_PREDICTION_MODEL = "cnn"
DEFAULT_PREDICTION_VARIANT = "amplitude"

# Below this probability a prediction is marked "uncertain". Our own choice, not a
# guarantee: the test set showed a model can be wrong with 99.9 % confidence.
LOW_CONFIDENCE_THRESHOLD = 0.90

# Small example input files (copies of a few test-set rows; the original CSV is untouched)
EXAMPLES_DIR = DATA_DIR / "examples"
