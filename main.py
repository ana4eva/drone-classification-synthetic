"""
Command-line entry point for the project.

Usage (from the project folder, with .venv active):
    python main.py check-data      # load + validate the dataset, print a summary
    python main.py prepare-data    # make + save the fixed train/validation/test split
    python main.py extract-features  # compute the hand-crafted features, save to CSV
    python main.py train             # train all 5 models on all input variants (validation only)
    python main.py train --models cnn --variants amplitude    # just one experiment
    python main.py evaluate          # final test-set evaluation + robustness tests
    python main.py make-examples     # write small example input files (copies of test rows)
    python main.py predict --input data/examples/test_examples.csv
    python main.py predict --rows 1207 1411 --model lstm --variant shape_only
    python main.py predict --rows 1207 --all-models     # what does each of the 13 models say?
"""

import argparse

import pandas as pd

from config import config
from src import data_loader, dataset, evaluate, feature_extraction, predict, train


def run_check_data():
    """Load the dataset, run all validation checks and print a short summary."""
    print(f"Reading: {config.RAW_CSV_PATH}")
    X, y = data_loader.load_dataset()          # raises a clear error if something is wrong

    print(f"X shape: {X.shape}  -> (samples, time steps, features {config.FEATURE_NAMES})")
    print(f"y shape: {y.shape}")

    print("Samples per class:")
    for class_name, count in data_loader.class_counts(y).items():
        print(f"  {class_name:<12} {count}")

    errors = data_loader.check_derived_features(X)
    print("Derived-feature check (should be ~0):")
    print(f"  velocity vs np.gradient(amplitude): {errors['velocity_max_error']:.2e}")
    print(f"  energy   vs |amplitude|           : {errors['energy_max_error']:.2e}")
    print("Dataset OK.")


def run_prepare_data():
    """Create the fixed stratified train/validation/test split and save it."""
    saved_path = dataset.prepare_processed_dataset()
    data = dataset.load_processed_dataset()
    print(f"Saved: {saved_path}")
    for subset_name in ["train", "validation", "test"]:
        _, y_subset = dataset.get_subset(data, subset_name)
        counts = data_loader.class_counts(y_subset)
        print(f"  {subset_name:<10} {len(y_subset):>5} samples  {counts}")


def run_extract_features():
    """Compute the hand-crafted features for every signal and save them to CSV."""
    table = feature_extraction.build_feature_table()
    n_features = table.shape[1] - 3          # minus label, class_name, subset
    print(f"Saved {table.shape[0]} rows x {n_features} features to {config.FEATURES_PATH}")


def run_train(model_names, variant_names):
    """Train the requested models/variants (default: all) and print the validation summary."""
    summary = train.train_all(model_names, variant_names)
    columns = ["model", "variant", "cv_accuracy_mean", "train_accuracy", "val_accuracy", "val_loss",
               "best_epoch", "seconds"]
    print("\nValidation summary (saved to", config.VALIDATION_SUMMARY_PATH, "):")
    print(summary[columns].round(4).to_string(index=False))


def run_evaluate():
    """Final test-set evaluation of every trained model, plus the robustness tests."""
    summary, noise, gain = evaluate.evaluate_all()
    columns = ["model", "variant", "accuracy", "macro_f1", "n_errors", "log_loss", "roc_auc_ovr",
               "uav_missed", "uav_false_alarms"]
    print("\nTest summary (saved to", config.TEST_SUMMARY_PATH, "):")
    print(summary[columns].round(4).to_string(index=False))
    splits = pd.read_csv(config.ACCURACY_BY_SPLIT_PATH)
    print("\nAccuracy of the final models on each subset (saved to", config.ACCURACY_BY_SPLIT_PATH, "):")
    print(splits.round(4).to_string(index=False))
    print("\nMean accuracy with added noise (columns = SNR in dB):")
    print(evaluate.summarise_robustness(noise).round(3).to_string())
    print("\nAccuracy after a gain change (columns = gain factor):")
    print(evaluate.summarise_robustness(gain).round(3).to_string())
    print("\nFigures saved to", config.EVALUATION_FIGURES_DIR)


def run_make_examples():
    rows = predict.export_examples()
    print(f"Wrote example inputs to {config.EXAMPLES_DIR} (copies of test-set rows {[int(r) for r in rows]})")


def run_predict(input_path, rows, model_name, variant_name, all_models, make_plots):
    """Classify signals from a file or from dataset rows and print the result."""
    if all_models:
        if input_path:
            signals, _, ids = predict.load_input_file(input_path)
        else:
            signals, _, ids = predict.load_dataset_rows(rows)
        print(predict.compare_all_models(signals, ids).to_string())
        return
    result = predict.run_prediction(input_path, rows, model_name, variant_name, make_plots=make_plots)
    columns = ["signal", "predicted_class", "confidence"] + [c for c in result.columns if c.startswith("P(")]
    columns += [c for c in ["true_class", "correct", "uncertain"] if c in result.columns]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"Model: {result['model'].iloc[0]}")
        print(result[columns].round(4).to_string(index=False))
    unusual = result[result["features_outside_training_range"] != ""]
    for _, row in unusual.iterrows():
        print(f"NOTE {row['signal']}: unlike the training data ({row['features_outside_training_range']}); "
              f"the prediction is an extrapolation.")
    print(f"Saved results and figures to {config.PREDICTIONS_DIR}")


def main():
    # argparse turns words typed on the command line into function calls.
    # "choices" lists the commands that exist; anything else gives a helpful error.
    parser = argparse.ArgumentParser(description="Drone classification from micro-Doppler-style signals")
    parser.add_argument("command", choices=["check-data", "prepare-data", "extract-features", "train", "evaluate",
                                            "make-examples", "predict"],
                        help="what to run")
    parser.add_argument("--models", nargs="*", choices=config.MODEL_NAMES,
                        help="train: which models (default: all)")
    parser.add_argument("--variants", nargs="*",
                        choices=sorted(set(config.SEQUENCE_INPUT_VARIANTS) | set(config.FEATURE_INPUT_VARIANTS)),
                        help="train: which input variants (default: all that apply)")
    parser.add_argument("--input", help="predict: a .csv (dataset layout) or .npy file of signals")
    parser.add_argument("--rows", nargs="+", type=int, help="predict: row numbers of the original dataset")
    parser.add_argument("--model", choices=config.MODEL_NAMES, default=config.DEFAULT_PREDICTION_MODEL,
                        help=f"predict: which model (default: {config.DEFAULT_PREDICTION_MODEL})")
    parser.add_argument("--variant", default=config.DEFAULT_PREDICTION_VARIANT,
                        choices=sorted(set(config.SEQUENCE_INPUT_VARIANTS) | set(config.FEATURE_INPUT_VARIANTS)),
                        help=f"predict: which input variant (default: {config.DEFAULT_PREDICTION_VARIANT})")
    parser.add_argument("--all-models", action="store_true", help="predict: compare all 13 trained models")
    parser.add_argument("--no-plots", action="store_true", help="predict: skip the figures")
    arguments = parser.parse_args()

    if arguments.command == "predict" and (arguments.input is None) == (arguments.rows is None):
        parser.error("predict needs exactly one of --input or --rows")
    if arguments.command == "predict" and not arguments.all_models:
        available = config.FEATURE_INPUT_VARIANTS if arguments.model in config.FEATURE_MODELS \
            else list(config.SEQUENCE_INPUT_VARIANTS)
        if arguments.variant not in available:
            parser.error(f"--variant for {arguments.model} must be one of {available}")

    if arguments.command == "check-data":
        run_check_data()
    elif arguments.command == "prepare-data":
        run_prepare_data()
    elif arguments.command == "extract-features":
        run_extract_features()
    elif arguments.command == "train":
        run_train(arguments.models, arguments.variants)
    elif arguments.command == "evaluate":
        run_evaluate()
    elif arguments.command == "make-examples":
        run_make_examples()
    elif arguments.command == "predict":
        run_predict(arguments.input, arguments.rows, arguments.model, arguments.variant,
                    arguments.all_models, not arguments.no_plots)


# This block runs only when the file is executed directly (python main.py ...),
# not when another file imports it.
if __name__ == "__main__":
    main()
