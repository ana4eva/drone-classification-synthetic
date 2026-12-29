"""
Definitions of the five models (no training here; see train.py).

    Feature-based baselines (scikit-learn, input = the 21 extracted features):
        1. Logistic Regression
        2. Random Forest
    Sequence models (PyTorch, input = the raw signal, shape (batch, 100, channels)):
        3. 1D CNN
        4. LSTM
        5. GRU   (LSTM and GRU share one class, RecurrentClassifier)

All PyTorch models take the same input layout (batch, time steps, channels) and
return "logits": one raw score per class. They do not apply softmax themselves,
because PyTorch's CrossEntropyLoss applies it internally (more numerically
stable). Use torch.softmax(logits, dim=1) to turn logits into probabilities.
"""

import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import config


# 1. Logistic Regression
def build_logistic_regression():
    """Multinomial logistic regression with feature standardisation.

    Model:  probabilities = softmax(W · features + b)
    One weight per (feature, class): a linear model, easy to interpret.

    The StandardScaler is placed INSIDE a Pipeline, so that
      - pipeline.fit(train) fits the scaler on training data only (no leakage), and
      - the scaler is saved together with the model and re-used for prediction.
    Scaling matters here: the features have very different ranges (e.g.
    trend_slope ≈ 0.007 vs peak_to_peak ≈ 4), and regularisation treats all
    weights equally, so unscaled features would be penalised unequally.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=config.LOGISTIC_REGRESSION_C,
                                          max_iter=config.LOGISTIC_REGRESSION_MAX_ITERATIONS,
                                          random_state=config.RANDOM_SEED)),
    ])


# 2. Random Forest
def build_random_forest():
    """An ensemble of decision trees that vote.

    Each tree is trained on a random bootstrap sample of the training rows and
    considers a random subset of features at every split. Averaging many
    different trees reduces the overfitting that a single deep tree suffers from.
    Trees compare feature values with thresholds, so feature scaling is not needed.
    """
    return RandomForestClassifier(n_estimators=config.RANDOM_FOREST_N_TREES,
                                  random_state=config.RANDOM_SEED,
                                  n_jobs=-1)          # use all CPU cores


# 3. 1D Convolutional Neural Network
class CNN1D(nn.Module):
    """1D CNN for signals of shape (batch, time steps, channels).

    Layer by layer (for 100 time steps, 1 channel):
        input                      (batch,  1, 100)
        conv k=7, 16 filters, ReLU (batch, 16, 100)   padding keeps the length
        max-pool 2                 (batch, 16,  50)
        conv k=5, 32 filters, ReLU (batch, 32,  50)
        max-pool 2                 (batch, 32,  25)
        conv k=3, 64 filters, ReLU (batch, 64,  25)
        global average pool        (batch, 64,   1)   average over time
        flatten                    (batch, 64)
        fully connected + ReLU     (batch, 32)
        dropout
        fully connected            (batch,  4)        one logit per class

    Global average pooling asks "how strongly is each pattern present
    ANYWHERE in the signal?" instead of "WHERE is it?". That suits signals
    whose identity does not depend on timing, and it keeps the model small.
    """

    def __init__(self, n_channels=1, n_classes=config.N_CLASSES):
        super().__init__()
        filters = config.CNN_FILTERS
        kernels = config.CNN_KERNEL_SIZES

        self.feature_extractor = nn.Sequential(
            # padding = kernel_size // 2 keeps the output as long as the input
            nn.Conv1d(n_channels, filters[0], kernel_size=kernels[0], padding=kernels[0] // 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(filters[0], filters[1], kernel_size=kernels[1], padding=kernels[1] // 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(filters[1], filters[2], kernel_size=kernels[2], padding=kernels[2] // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),          # global average pooling over time
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters[2], config.CNN_HIDDEN_UNITS),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.CNN_HIDDEN_UNITS, n_classes),
        )

    def forward(self, x):
        # x arrives as (batch, time, channels); Conv1d expects (batch, channels, time)
        x = x.transpose(1, 2)
        return self.classifier(self.feature_extractor(x))


# 4 + 5. LSTM and GRU
class RecurrentClassifier(nn.Module):
    """LSTM or GRU that reads the signal one time step at a time.

    At every step t the network updates its hidden state h_t from the current
    input x_t and the previous state h_{t-1}: a running "summary so far".
    After the last step (t = 99), h_99 summarises the whole signal and a
    single fully connected layer turns it into class logits.

    cell_type="lstm": Long Short-Term Memory (cell state + 3 gates)
    cell_type="gru":  Gated Recurrent Unit (2 gates, no separate cell state,
                      fewer parameters)
    """

    def __init__(self, cell_type="lstm", n_channels=1, n_classes=config.N_CLASSES):
        super().__init__()
        if cell_type == "lstm":
            recurrent_layer = nn.LSTM
        elif cell_type == "gru":
            recurrent_layer = nn.GRU
        else:
            raise ValueError("cell_type must be 'lstm' or 'gru'")
        self.cell_type = cell_type
        self.recurrent = recurrent_layer(input_size=n_channels,
                                         hidden_size=config.RNN_HIDDEN_SIZE,
                                         num_layers=config.RNN_NUM_LAYERS,
                                         batch_first=True)       # input is (batch, time, channels)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.output_layer = nn.Linear(config.RNN_HIDDEN_SIZE, n_classes)

    def forward(self, x):
        # outputs: hidden state at every step; final_state: hidden state after the last step
        outputs, final_state = self.recurrent(x)
        if self.cell_type == "lstm":
            final_hidden = final_state[0]       # LSTM returns (hidden state, cell state)
        else:
            final_hidden = final_state          # GRU returns the hidden state only
        last_layer_hidden = final_hidden[-1]    # shape (batch, hidden_size)
        return self.output_layer(self.dropout(last_layer_hidden))


# Helpers
def build_model(model_name, n_channels=1):
    """Create an untrained model by name (one of config.MODEL_NAMES)."""
    if model_name == "logistic_regression":
        return build_logistic_regression()
    if model_name == "random_forest":
        return build_random_forest()
    if model_name == "cnn":
        return CNN1D(n_channels=n_channels)
    if model_name in ("lstm", "gru"):
        return RecurrentClassifier(cell_type=model_name, n_channels=n_channels)
    raise ValueError(f"Unknown model '{model_name}'. Choose from {config.MODEL_NAMES}.")


def count_parameters(model):
    """Number of trainable weights in a PyTorch model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def set_seed(seed=None):
    """Make PyTorch's random weight initialisation and dropout reproducible."""
    if seed is None:
        seed = config.RANDOM_SEED
    torch.manual_seed(seed)
