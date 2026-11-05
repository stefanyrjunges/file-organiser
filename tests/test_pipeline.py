import tempfile
import unittest
from pathlib import Path
from file_organiser.pipeline import classify_records
from file_organiser.scanner import scan_directory
from file_organiser.semantic_classifier import SemanticClassifier

class PipelineEncoder:
    def encode(self, texts, convert_to_numpy=True):
        # Return predictable vectors so the test doesn't download or run a real model
        del convert_to_numpy
        return [[1, 0] if "course" in text else [0.5, 0.5] for text in texts]

class ClassificationPipelineTests(unittest.TestCase):
    def test_classifies_metadata_and_extracted_text_together(self):
        # Use a temporary document so the test doesn't change files in the project
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "course-notes.txt"
            path.write_text("course assignment notes", encoding="utf-8")

            # Scan the file and run both classification approaches through the pipeline
            records = scan_directory(root)
            results = classify_records(records, SemanticClassifier(PipelineEncoder()))

            # Check that metadata, extraction, semantic output and serialisation agree
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].metadata_category, "Education")
            self.assertEqual(results[0].semantic.category, "Education")
            self.assertEqual(results[0].extraction.status, "ready")
            self.assertEqual(results[0].to_dict()["filename"], "course-notes.txt")
            # Both timings should be recorded without changing the predictions
            self.assertGreaterEqual(results[0].metadata_processing_seconds, 0.0)
            self.assertGreaterEqual(results[0].semantic_processing_seconds, 0.0)
            self.assertIn("processing_time", results[0].to_dict())

if __name__ == "__main__":
    unittest.main()
