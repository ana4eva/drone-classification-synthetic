# Drone Detection Using Micro-Doppler Signal Analysis

Classification of 100-sample micro-Doppler-style signals into four classes: Bird, Drone, Aircraft and Stealth UAV.
Five models are compared: Logistic Regression, Random Forest, 1D CNN, LSTM and GRU.

The dataset (ASTRA) is synthetic, so the results do not represent performance on real radar.

## 1. Background

Drones and birds can return radar echoes of similar strength, but their moving parts modulate the echo differently.
Rotor blades and flapping wings add a time-varying frequency shift called micro-Doppler.

- Doppler shift of a target with radial velocity $v_r$: $f_D = 2v_r/\lambda$
- Micro-Doppler shift of a blade point at radius $L$ and angular speed $\Omega$:
  $f_{mD}(t) = (2L\Omega/\lambda)\sin(\Omega t + \varphi)$

## 2. Dataset

2,800 samples, 700 per class. Each sample has 100 time steps and 3 features: amplitude, its gradient (velocity) and its
absolute value (energy). No sampling rate is given, so frequencies are in cycles per sample. More details are in
[data/README.md](data/README.md).

## 3. Method

**Preprocessing**
- Stratified 70/15/15 split: 1,960 training, 420 validation and 420 test samples
- Channels standardised using the training set mean and standard deviation
- No low-pass filter, since it removes most of the Drone signal

**Features**

21 features per signal, used by Logistic Regression and Random Forest:

| Group | Features |
|---|---|
| Time domain (9) | mean, std, peak-to-peak, skewness, kurtosis, zero-crossing rate, lag-1 autocorrelation, trend slope, mean absolute change |
| FFT (10) | dominant frequency and its power ratio, spectral centroid, bandwidth, flatness, entropy, roll-off, power in 3 bands |
| STFT (2) | variation of the spectral centroid and of the dominant frequency over time |

**Models**

| Model | Input | Architecture | Parameters |
|---|---|---|---|
| Logistic Regression | 21 features | multinomial, C = 1 | 88 |
| Random Forest | 21 features | 300 trees | |
| 1D CNN | signal | 3 conv layers (16, 32, 64 filters), global average pooling, FC 32 | 11,140 |
| LSTM | signal | hidden size 64 | 17,412 |
| GRU | signal | hidden size 64 | 13,124 |

Network parameter counts are for one input channel.

**Training**

The networks use Adam (learning rate 0.001), batch size 32, dropout 0.3, gradient clipping and early stopping, with a
maximum of 80 epochs. Each model is trained on different inputs, giving 13 experiments:

- `all_features` / `all_channels`: all 21 features, or all 3 channels
- `amplitude`: amplitude channel only (networks)
- `shape_only`: loudness information removed

## 4. Results

| Model | Input | Train | Validation | Test |
|---|---|---|---|---|
| Logistic Regression | all_features | 1.0000 | 1.0000 | 1.0000 |
| Logistic Regression | shape_only | 1.0000 | 0.9976 | 0.9976 |
| Random Forest | all_features | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | shape_only | 1.0000 | 0.9976 | 1.0000 |
| CNN | amplitude | 1.0000 | 1.0000 | 1.0000 |
| CNN | all_channels | 1.0000 | 1.0000 | 1.0000 |
| CNN | shape_only | 1.0000 | 1.0000 | 1.0000 |
| LSTM | amplitude | 1.0000 | 1.0000 | 1.0000 |
| LSTM | all_channels | 1.0000 | 1.0000 | 1.0000 |
| LSTM | shape_only | 1.0000 | 1.0000 | 1.0000 |
| GRU | amplitude | 1.0000 | 1.0000 | 0.9929 |
| GRU | all_channels | 0.9990 | 0.9976 | 0.9976 |
| GRU | shape_only | 1.0000 | 1.0000 | 0.9976 |

The classes are easy to separate, so the models were also tested on test signals with added white noise (SNR 5 and
0 dB) or changed loudness (gain 0.5 and 2):

| Model | Input | 5 dB | 0 dB | Gain 0.5 | Gain 2 |
|---|---|---|---|---|---|
| Logistic Regression | all_features | 0.921 | 0.506 | 0.921 | 0.883 |
| Logistic Regression | shape_only | 0.684 | 0.325 | 0.998 | 0.998 |
| Random Forest | all_features | 0.737 | 0.403 | 0.995 | 0.998 |
| Random Forest | shape_only | 0.481 | 0.313 | 1.000 | 1.000 |
| CNN | amplitude | 0.959 | 0.719 | 0.995 | 0.995 |
| CNN | all_channels | 0.999 | 0.827 | 0.500 | 0.671 |
| CNN | shape_only | 0.706 | 0.377 | 1.000 | 1.000 |
| LSTM | amplitude | 0.998 | 0.925 | 0.295 | 0.686 |
| LSTM | all_channels | 0.964 | 0.679 | 0.250 | 0.500 |
| LSTM | shape_only | 0.827 | 0.559 | 1.000 | 1.000 |
| GRU | amplitude | 0.868 | 0.656 | 0.250 | 0.500 |
| GRU | all_channels | 0.789 | 0.538 | 0.250 | 0.500 |
| GRU | shape_only | 0.850 | 0.451 | 0.998 | 0.998 |

- LSTM on amplitude is the most accurate under heavy noise, but fails when the loudness changes.
- The `shape_only` models handle loudness changes but are weaker under noise.
- CNN on amplitude is the best overall and is the default model for prediction.

All metrics are saved in `outputs/metrics/` and figures in `outputs/figures/`.

## 5. Installation

Requires Python 3.12 (Windows):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 6. Usage

```powershell
.venv\Scripts\activate
python main.py check-data
python main.py prepare-data
python main.py extract-features
python main.py train
python main.py evaluate
```

Prediction on new signals (`.npy` or `.csv`):

```powershell
python main.py predict --input data/examples/test_examples.csv
python main.py predict --input data/examples/test_examples.csv --model lstm --variant shape_only
python main.py predict --rows 1207 --all-models
```

Predictions are saved in `outputs/predictions/`. Run the tests with `python -m pytest`.



## 7. Project structure
```
drone classification/          <- project root (opened in VS Code)
├── astra_dataset.csv           original dataset (read-only)
├── main.py                     command-line entry point
├── requirements.txt            pinned dependencies
├── pytest.ini                  test configuration
├── .gitignore                  keeps .venv, caches and the regenerable .npz out of Git
├── config/config.py            all paths, class names, seeds and settings
├── src/
│   ├── data_loader.py          read + validate + reshape the CSV      
│   ├── preprocessing.py        signal preprocessing                    
│   ├── feature_extraction.py   FFT / STFT / statistical features       
│   ├── dataset.py              train/val/test split, PyTorch wrappers  
│   ├── models.py               LR, RF, 1D CNN, LSTM, GRU               
│   ├── train.py                training pipeline                       
│   ├── evaluate.py             test metrics, plots, robustness tests   
│   └── predict.py              prediction on new samples               
├── notebooks/                  01 exploration · 02 preprocessing · 03 features · 04 models · 05 training · 06 evaluation · 07 prediction
├── data/processed/             saved processed data
├── data/examples/              small example inputs (copies of 8 test-set rows)
├── models/                     trained model checkpoints
├── outputs/figures|metrics|predictions/
└── tests/                      94 automated tests 
```

## 8. Limitations and future work

- The data is synthetic and has no time-varying micro-Doppler.
- All Drone signals start at the same phase, which makes the task easier than it would be with real recordings.
- Loudness nearly separates the classes. In real radar it depends on distance.
- Each model was trained with one random seed (42).
- There is no "unknown" class, so unusual inputs are still given one of the four labels.
- Signals are classified offline, not in real time.

Future work: real radar data, training with noise and gain augmentation, and detection of unknown inputs.
