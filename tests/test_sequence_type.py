import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier

import upsML


class SequenceTypeTests(unittest.TestCase):
    def test_synonymous_ambiguous_dna_has_identical_features(self):
        expected = upsML.calculate_tetrapeptide_counts("MAEF", "protein")
        for sequence in ("ATGGCCGAATTT", "ATGGCNGAATTT", "atggcngaattt"):
            self.assertEqual(
                upsML.calculate_tetrapeptide_counts(sequence, "nucleotide"),
                expected,
            )

    def test_protein_letters_are_preserved(self):
        for sequence in ("ATGGCNGAATTT", "ACGT", "MAEF"):
            self.assertEqual(upsML.translate_sequence(sequence, "protein"), sequence)

    def test_auto_requires_type_for_overlapping_alphabets(self):
        for sequence in ("ATGGCNGAATTT", "ATGGCYGAATTT", "MARN"):
            with self.assertRaisesRegex(ValueError, "--sequence-type"):
                upsML.translate_sequence(sequence)

    def test_existing_auto_translation_and_proteins(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(upsML.translate_sequence("ATGGCCGAATTT"), "MAEF")
        self.assertEqual(upsML.translate_sequence("maef"), "MAEF")

    def test_translation_handles_rna_unknown_codons_and_stops(self):
        self.assertEqual(upsML.translate_sequence("AUGGCNGAAUUU", "nucleotide"), "MAEF")
        self.assertEqual(upsML.translate_sequence("ATGNNNGAATTT", "nucleotide"), "MXEF")
        self.assertEqual(upsML.translate_sequence("ATGTAAGAA", "nucleotide"), "M")

    def test_invalid_nucleotide_and_type_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid IUPAC"):
            upsML.translate_sequence("MAEF", "nucleotide")
        with self.assertRaisesRegex(ValueError, "Unknown sequence type"):
            upsML.translate_sequence("MAEF", "unknown")

    def test_feature_matrix_for_equivalent_sequences(self):
        observed = upsML.transform_to_features(
            ["ATGGCCGAATTT", "ATGGCNGAATTT"], "nucleotide"
        )
        np.testing.assert_array_equal(observed[0], observed[1])
        self.assertEqual(observed[0].sum(), 1)

    def test_cli_propagates_type_and_reports_ambiguity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fasta = root / "input.fasta"
            fasta.write_text(">example\nATGGCNGAATTT\n")
            model = DummyClassifier(strategy="constant", constant="B")
            model.fit(np.zeros((1, 160000)), ["B"])
            joblib.dump(model, root / "test.joblib")
            command = [
                sys.executable, str(Path(upsML.__file__).resolve()),
                "-i", str(fasta), "-m", "test", "-d", str(root),
            ]
            for sequence_type in ("auto", "nucleotide", "protein"):
                with self.subTest(sequence_type=sequence_type):
                    output = root / sequence_type
                    result = subprocess.run(
                        command + ["-o", str(output), "--sequence-type", sequence_type],
                        capture_output=True, text=True,
                    )
                    predictions = output / "input_test_predictions.txt"
                    if sequence_type == "auto":
                        self.assertEqual(result.returncode, 2)
                        self.assertIn("--sequence-type nucleotide", result.stderr)
                        self.assertFalse(predictions.exists())
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("example\tB", predictions.read_text())


if __name__ == "__main__":
    unittest.main()
