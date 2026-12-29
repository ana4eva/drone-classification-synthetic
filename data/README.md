# Data

## Source file
The original dataset is **`astra_dataset.csv` in the project root**. It is read-only for this project:
no script modifies, moves or renames it. `config/config.py` (`RAW_CSV_PATH`) points to it, so no
duplicate copy is kept in `data/raw/`.

## Contents
- **Synthetic** "physics-inspired" signals that imitate radar micro-Doppler behaviour.
  It contains **no real radar recordings**. Licence: CC BY 4.0.
- 2,800 samples, 4 perfectly balanced classes (700 each):

| Label | Class | How the documentation says it was generated | Measured |
|---|---|---|---|
| 0 | Bird | low-frequency sine + high noise | dominant frequency ≈ 0.04 cycles/sample, std 0.75–1.11 |
| 1 | Drone | high-frequency periodic "rotor" signal + slight interference | main sine at 0.12–0.25 cycles/sample, plus a weak phase-locked component at ≈0.0625 in every drone; std 0.69–0.75 |
| 2 | Aircraft | linear trend + minimal noise | rising slope 0 → 0.7, std 0.195–0.225 |
| 3 | Stealth UAV | low amplitude, noise dominated | close to white noise, std 0.41–0.63 |

## Layout of one CSV row
300 values + `label`. The values are 100 time steps × 3 features, flattened:

```
amp_0, vel_0, energy_0, amp_1, vel_1, energy_1, ..., amp_99, vel_99, energy_99, label
```

- `amplitude` x[n]: the signal itself
- `velocity` = `np.gradient(x)`: verified to max error 6.7e-16
- `energy` = `|x|`: verified exactly

Because velocity and energy are calculated from amplitude, **the amplitude channel holds all
the information** in a sample.

## Known limitations
- No sampling rate or radar parameters, so frequencies are in **cycles per sample**.
- No recording/session IDs, so a grouped train/test split is not possible.
- The rows are generated independently: there are no duplicate rows and no overlapping windows.

## Folders
- `raw/`: intentionally empty (see "Source file" above).
- `processed/astra_processed.npz` is created by `python main.py prepare-data`. It contains:
  - `X` (2800, 100, 3), `y` (2800,): the full data, unscaled;
  - `train_indices` (1960), `validation_indices` (420), `test_indices` (420): the fixed stratified split (seed 42).
  The indices are row numbers in the original CSV, so every sample can be traced back to its source row.
- `examples/` is created by `python main.py make-examples`: copies of 8 **test-set** rows (2 per class, rows 232,
  242, 291, 953, 1675, 1726, 1992, 2793), to try `python main.py predict`:
  - `test_examples.csv`: the dataset layout (300 values + `label`);
  - `test_examples_amplitude.npy`: amplitude only, shape (8, 100), no labels.
