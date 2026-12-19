import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    recall_score,
    make_scorer
)


# STEP 7: SPLIT DATA

def split_data(features, labels, test_size=0.20, random_seed=123):
    """
    Split protein data into training and testing sets
    while preserving class proportions.
    """

    return train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels
    )


# STEP 8: TRAIN THE RANDOM FOREST MODEL

def train_model(training_features, training_labels,
                n_estimators=100, random_seed=123,
                class_weight=None):
    """
    Train a Random Forest classifier using protein
    features and functional class labels.

    Optional class weighting can be used to address
    class imbalance during model training.
    """

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_seed,
        class_weight=class_weight
    )

    model.fit(training_features, training_labels)

    return model


# STEP 9: PREDICT PROTEIN CLASSES

def predict_classes(model, testing_features):
    """
    Predict functional classes for testing proteins.
    """

    predicted_labels = model.predict(testing_features)

    return predicted_labels


# STEP 10: EVALUATE THE MODEL

def evaluate_model(testing_labels, predicted_labels):
    """
    Evaluate the classification performance using
    accuracy, balanced accuracy, confusion matrix
    and classification report.
    """

    accuracy = accuracy_score(
        testing_labels,
        predicted_labels
    )

    balanced_accuracy = balanced_accuracy_score(
        testing_labels,
        predicted_labels
    )

    matrix = confusion_matrix(
        testing_labels,
        predicted_labels,
        labels=["Oxidoreductase", "Transferase"]
    )

    report = classification_report(
        testing_labels,
        predicted_labels
    )

    return accuracy, balanced_accuracy, matrix, report
def save_predictions(combined_data, testing_labels,
                     predicted_labels, output_path):
    """
    Save protein identifiers, actual classes, predicted
    classes and prediction correctness to a CSV file.
    """

    results = pd.DataFrame({
        "Entry": combined_data.loc[
            testing_labels.index, "Entry"
        ].to_numpy(),

        "Actual_Class": testing_labels.to_numpy(),

        "Predicted_Class": predicted_labels
    })

    results["Correct"] = (
        results["Actual_Class"] == results["Predicted_Class"]
    )

    try:
        results.to_csv(output_path, index=False, mode="x")

    except FileExistsError:
        raise ValueError(
            f"Output file already exists: {output_path}. "
            "Please choose a different output filename."
        ) from None

    except OSError as error:
        raise ValueError(
            f"Unable to save predictions: {error}"
        ) from None

    return results
def compare_class_weights(training_features, training_labels,
                          n_estimators=100, random_seed=123):
    """
    Compare unweighted and balanced Random Forest models
    using five-fold stratified cross-validation.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_seed
    )

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "ec1_recall": make_scorer(
            recall_score,
            pos_label="Oxidoreductase",
            average="binary",
            zero_division=0
        )
    }

    results = []

    for weight in [None, "balanced"]:

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_seed,
            class_weight=weight
        )

        scores = cross_validate(
            model,
            training_features,
            training_labels,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        results.append({
            "Class_weight": "none" if weight is None else weight,
            "Accuracy": scores["test_accuracy"].mean(),
            "Balanced_accuracy": scores["test_balanced_accuracy"].mean(),
            "Macro_F1": scores["test_macro_f1"].mean(),
            "EC1_Recall": scores["test_ec1_recall"].mean()
        })

    return pd.DataFrame(results)