# Import required libraries
import argparse
import sys
import pandas as pd

# Import data processing functions
from data_processing import (
    read_dataset,
    validate_dataset,
    clean_dataset
)

from feature_extraction import build_feature_table

# Import machine learning and evaluation functions
from model import (
    split_data,
    train_model,
    predict_classes,
    evaluate_model,
    save_predictions,
    compare_class_weights
)


def parse_arguments():
    """
    Read and validate input files and model parameters
    provided by the user.
    """

    parser = argparse.ArgumentParser(
        description="Protein function classification using Random Forest"
    )

    parser.add_argument(
        "--ec1",
        required=True,
        help="Path to the EC1 dataset"
    )

    parser.add_argument(
        "--ec2",
        required=True,
        help="Path to the EC2 dataset"
    )

    parser.add_argument(
        "--trees",
        type=int,
        default=100,
        help="Number of decision trees"
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Proportion of data used for testing"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Path to the output CSV file"
    )

    parser.add_argument(
        "--class-weight",
        choices=["none", "balanced"],
        default="none",
        help="Class weighting strategy"
    )

    parser.add_argument(
        "--compare-weights",
        action="store_true",
        help="Compare class weights using cross-validation"
    )

    args = parser.parse_args()

    # Check whether the model parameters are valid
    if args.trees <= 0:
        parser.error("Number of decision trees must be greater than zero.")

    if not 0 < args.test_size < 1:
        parser.error(
            "Testing proportion must be between 0 and 1, "
            "excluding both endpoints."
        )

    if not 0 <= args.seed <= 4294967295:
        parser.error("Random seed must be between 0 and 4294967295.")

    return args


def main():
    """
    Run the complete protein function classification workflow.
    """

    args = parse_arguments()

    # Read the two protein datasets
    ec1_data = read_dataset(args.ec1)
    ec2_data = read_dataset(args.ec2)

    print("Original datasets")
    print("EC1 proteins:", len(ec1_data))
    print("EC2 proteins:", len(ec2_data))

    # Check the input before further processing
    validate_dataset(ec1_data)
    validate_dataset(ec2_data)

    print("\nBoth datasets passed validation.")

    # Remove proteins with ambiguous EC classes and assign labels
    ec1_clean = clean_dataset(ec1_data, "1", "Oxidoreductase")
    ec2_clean = clean_dataset(ec2_data, "2", "Transferase")

    print("\nAfter cleaning")
    print("Oxidoreductases:", len(ec1_clean))
    print("Transferases:", len(ec2_clean))

    # Combine both functional classes into one dataset
    combined_data = pd.concat(
        [ec1_clean, ec2_clean],
        ignore_index=True
    )

    print("\nTotal proteins:", len(combined_data))
    print("\nClass distribution:")
    print(combined_data["Class"].value_counts())

    # Convert protein sequences into numerical features
    features = build_feature_table(combined_data)

    print("\nNumber of proteins:", features.shape[0])
    print("Number of features:", features.shape[1])
    print("\nFirst five feature rows:")
    print(features.head())

    # Separate numerical features and known functional classes
    class_labels = combined_data["Class"]

    training_features, testing_features, training_labels, testing_labels = split_data(
        features,
        class_labels,
        test_size=args.test_size,
        random_seed=args.seed
    )

    print("\nTraining proteins:", len(training_features))
    print("Testing proteins:", len(testing_features))

    print("\nTraining class distribution:")
    print(training_labels.value_counts())

    print("\nTesting class distribution:")
    print(testing_labels.value_counts())

    # Compare weighting strategies using only the training data
    # to avoid information leakage from the test set
    if args.compare_weights:

        print("\nComparing class weighting strategies...")

        cv_results = compare_class_weights(
            training_features,
            training_labels,
            n_estimators=args.trees,
            random_seed=args.seed
        )

        print("\nCross-validation results:")
        print(cv_results.to_string(index=False))

        return

    # Convert the user's weighting selection into a model parameter
    class_weight = None if args.class_weight == "none" else args.class_weight

    # Train the Random Forest classifier
    model = train_model(
        training_features,
        training_labels,
        n_estimators=args.trees,
        random_seed=args.seed,
        class_weight=class_weight
    )

    print("\nModel configuration:")
    print("Number of decision trees:", len(model.estimators_))
    print("Testing proportion:", args.test_size)
    print("Random seed:", model.random_state)
    print("Class weighting:", args.class_weight)

    # Predict the functional classes of unseen test proteins
    predicted_labels = predict_classes(model, testing_features)

    print("\nFirst 10 predicted classes:")
    print(predicted_labels[:10])

    # Compare predictions with the known functional classes
    accuracy, balanced_accuracy, matrix, report = evaluate_model(
        testing_labels,
        predicted_labels
    )

    print("\nAccuracy:", accuracy)
    print("Balanced accuracy:", balanced_accuracy)

    print("\nConfusion matrix:")
    print(matrix)

    print("\nClassification report:")
    print(report)

    # Export individual protein predictions to a CSV file
    results = save_predictions(
        combined_data,
        testing_labels,
        predicted_labels,
        args.output
    )

    print("\nPredictions saved successfully.")
    print("Output file:", args.output)
    print("Number of saved predictions:", len(results))


if __name__ == "__main__":
    try:
        main()

    except (FileNotFoundError, ValueError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        sys.exit(1)