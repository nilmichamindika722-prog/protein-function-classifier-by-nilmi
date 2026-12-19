import pandas as pd


# STEP 5: EXTRACT FEATURES FROM A PROTEIN SEQUENCE

def extract_features(sequence):
    """
    Calculate numerical features from a protein sequence.

    Features:
    - sequence length
    - frequency of each amino acid
    """

    sequence = str(sequence).strip().upper()

    sequence_length = len(sequence)

    if sequence_length == 0:
        raise ValueError(
            "Cannot extract features from an empty sequence."
        )

    features = {
        "sequence_length": sequence_length
    }

    amino_acids = "ACDEFGHIKLMNPQRSTVWYU"

    # Calculate amino-acid frequencies
    for amino_acid in amino_acids:

        frequency = (
            sequence.count(amino_acid)
            / sequence_length
        )

        features[
            f"{amino_acid}_frequency"
        ] = frequency

    return features


# STEP 6: BUILD FEATURE TABLE

def build_feature_table(data):
    """
    Convert all protein sequences into numerical features.
    """

    feature_rows = []

    for sequence in data["Sequence"]:

        features = extract_features(sequence)

        feature_rows.append(features)

    feature_table = pd.DataFrame(
        feature_rows,
        index=data.index
    )

    return feature_table