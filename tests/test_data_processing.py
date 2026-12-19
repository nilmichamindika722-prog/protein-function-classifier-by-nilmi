import unittest
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory

from data_processing import (
    read_dataset,
    validate_dataset,
    get_ec_classes,
    clean_dataset
)


class TestDataProcessing(unittest.TestCase):
    """Unit tests for protein data processing functions."""

    def setUp(self):
        """Create a small dummy dataset before each test."""

        self.data = pd.DataFrame({
            "Entry": ["P00001", "P00002", "P00003"],
            "EC number": ["1.1.1.1", "2.1.1.1", "1.1.1.1; 2.1.1.1"],
            "Sequence": ["AACD", "EFGH", "IKLM"]
        })

    def test_read_dataset(self):
        """Check whether a valid TSV file is read correctly."""

        with TemporaryDirectory() as folder:
            file_path = Path(folder) / "dummy.tsv"

            self.data.to_csv(
                file_path, sep="\t", index=False
            )

            result = read_dataset(file_path)

            pd.testing.assert_frame_equal(result, self.data)

    def test_validate_dataset(self):
        """Check whether a valid dataset passes validation."""

        self.assertTrue(validate_dataset(self.data))

    def test_missing_column(self):
        """Check whether a missing column raises an error."""

        invalid_data = self.data.drop(columns=["Sequence"])

        with self.assertRaises(ValueError):
            validate_dataset(invalid_data)

    def test_invalid_sequence(self):
        """Check whether an invalid amino acid raises an error."""

        invalid_data = self.data.copy()
        invalid_data.loc[0, "Sequence"] = "ACD@"

        with self.assertRaises(ValueError):
            validate_dataset(invalid_data)

    def test_single_ec_class(self):
        """Check extraction of a single EC class."""

        result = get_ec_classes("1.1.1.1")

        self.assertEqual(result, {"1"})

    def test_multiple_ec_classes(self):
        """Check extraction of multiple EC classes."""

        result = get_ec_classes("1.1.1.1; 2.1.1.1")

        self.assertEqual(result, {"1", "2"})

    def test_clean_dataset(self):
        """Check whether only the expected EC class is retained."""

        result = clean_dataset(
            self.data, "1", "Oxidoreductase"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Entry"], "P00001")
        self.assertEqual(
            result.iloc[0]["Class"], "Oxidoreductase"
        )


if __name__ == "__main__":
    unittest.main()