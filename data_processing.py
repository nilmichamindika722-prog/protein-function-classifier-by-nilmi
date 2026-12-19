import pandas as pd
from pathlib import Path


# STEP 1: READ DATA

def read_dataset(file_path):
    """
    Read a tab-separated UniProt dataset and validate
    the input file path, format and content.

    Parameters:
        file_path: Path to the input TSV file.

    Returns:
        pandas DataFrame containing protein data.
    """

    path = Path(file_path)

    # Check whether the file exists
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    # Check whether the path points to a file
    if not path.is_file():
        raise ValueError(
            f"The provided path is not a file: {file_path}"
        )

    # Check the file extension
    if path.suffix.lower() != ".tsv":
        raise ValueError(
            f"Invalid file format: {file_path}. Only TSV files are supported."
        )

    # Read the dataset
    try:
        data = pd.read_csv(path, sep="\t")

    except pd.errors.EmptyDataError:
        raise ValueError(
            f"The input file is empty: {file_path}"
        ) from None

    except pd.errors.ParserError:
        raise ValueError(
            f"Unable to parse the TSV file: {file_path}"
        ) from None

    except UnicodeDecodeError:
        raise ValueError(
            f"Unsupported file encoding: {file_path}"
        ) from None

    except OSError as error:
        raise ValueError(
            f"Unable to read the input file: {file_path}. {error}"
        ) from None

    # Check whether the dataset contains records
    if data.empty:
        raise ValueError(
            f"The dataset contains no protein records: {file_path}"
        )

    return data

# STEP 2: VALIDATE DATA

def validate_dataset(data):
    """
    Check that the dataset contains the required columns
    and valid protein sequences.
    """

    required_columns = ["Entry", "EC number", "Sequence"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError("Missing column: " + column)

    if data["Sequence"].isna().any():
        raise ValueError("Some protein sequences are missing.")

    valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWYU")

    for protein_id, sequence in zip(data["Entry"], data["Sequence"]):

        sequence = str(sequence).strip().upper()

        if not sequence:
            raise ValueError(
                "Protein " + str(protein_id) +
                " has an empty sequence."
            )

        invalid_letters = set(sequence) - valid_amino_acids

        if invalid_letters:
            raise ValueError(
                "Protein " + str(protein_id) +
                " contains invalid amino-acid symbol(s): " +
                str(sorted(invalid_letters))
            )

    return True


# STEP 3: GET TOP-LEVEL EC CLASSES

def get_ec_classes(ec_value):
    """
    Find the top-level EC class or classes of a protein.
    """

    ec_classes = set()

    if pd.isna(ec_value):
        return ec_classes

    ec_numbers = str(ec_value).split(";")

    for ec_number in ec_numbers:

        ec_number = ec_number.strip()

        top_class = ec_number.split(".")[0]

        if top_class.isdigit():
            ec_classes.add(top_class)

    return ec_classes


# STEP 4: CLEAN DATA AND ASSIGN FUNCTIONAL CLASS

def clean_dataset(data, expected_ec_class, class_name):
    """
    Keep proteins that belong only to the expected
    top-level EC class and assign a functional class label.
    """

    keep_rows = []

    for index, row in data.iterrows():

        ec_classes = get_ec_classes(row["EC number"])

        if ec_classes == {expected_ec_class}:
            keep_rows.append(index)

    cleaned_data = data.loc[keep_rows].copy()

    if cleaned_data.empty:
        raise ValueError(
            "No proteins remained for class " +
            class_name +
            " after cleaning."
        )

    cleaned_data["Class"] = class_name

    return cleaned_data