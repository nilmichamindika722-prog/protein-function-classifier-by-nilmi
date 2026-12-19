import unittest
import pandas as pd

from feature_extraction import (
    extract_features,
    build_feature_table
)


class TestFeatureExtraction(unittest.TestCase):
    """Unit tests for protein feature extraction."""

    def test_sequence_length(self):
        """Check whether sequence length is calculated correctly."""

        result = extract_features("AACD")

        self.assertEqual(result["sequence_length"], 4)

    def test_amino_acid_frequencies(self):
        """Check whether amino acid frequencies are correct."""

        result = extract_features("AACD")

        self.assertAlmostEqual(result["A_frequency"], 0.50)
        self.assertAlmostEqual(result["C_frequency"], 0.25)
        self.assertAlmostEqual(result["D_frequency"], 0.25)
        self.assertAlmostEqual(result["W_frequency"], 0.00)

    def test_frequency_sum(self):
        """Check whether all amino acid frequencies sum to one."""

        result = extract_features("AACDEFGHIK")

        total = sum(
            value for key, value in result.items()
            if key.endswith("_frequency")
        )

        self.assertAlmostEqual(total, 1.0)

    def test_empty_sequence(self):
        """Check whether an empty sequence raises an error."""

        with self.assertRaises(ValueError):
            extract_features("")

    def test_lowercase_sequence(self):
        """Check whether lowercase sequences are handled correctly."""

        result = extract_features("aacd")
        expected = extract_features("AACD")

        self.assertEqual(result, expected)

    def test_selenocysteine(self):
        """Check whether selenocysteine frequency is correct."""

        result = extract_features("AAUU")

        self.assertAlmostEqual(result["U_frequency"], 0.50)

    def test_build_feature_table(self):
        """Check the dimensions and values of the feature table."""

        data = pd.DataFrame({
            "Sequence": ["AACD", "AAAA"]
        })

        result = build_feature_table(data)

        self.assertEqual(result.shape, (2, 22))
        self.assertEqual(result.iloc[0]["sequence_length"], 4)
        self.assertAlmostEqual(result.iloc[0]["A_frequency"], 0.50)
        self.assertAlmostEqual(result.iloc[1]["A_frequency"], 1.00)


if __name__ == "__main__":
    unittest.main()