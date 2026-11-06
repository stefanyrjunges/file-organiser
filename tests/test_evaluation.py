import tempfile
import unittest
from pathlib import Path
from file_organiser.evaluation import evaluate_classifications, load_labels
from file_organiser.pipeline import FileClassification
from file_organiser.models import FileRecord
from file_organiser.semantic_classifier import SemanticClassificationResult
from file_organiser.text_extractor import TextExtractionResult

def classification(
    file_id: str,
    actual: str,
    semantic: str,
    metadata_seconds: float = 0.0,
    semantic_seconds: float = 0.0,
) -> FileClassification:
    # Build small classification results without reading real documents
    record = FileRecord(file_id, file_id, file_id, ".txt", 10, None, "ready")
    # Use the same expected category for metadata and ground truth in this test helper
    return FileClassification(
        record,
        actual,
        TextExtractionResult("text", "ready"),
        SemanticClassificationResult(semantic, {}, "ready"),
        metadata_seconds,
        semantic_seconds,
    )

class EvaluationTests(unittest.TestCase):
    def test_calculates_metrics_for_both_methods(self):
        # Include one correct and one incorrect semantic prediction to check both outcomes
        results = [
            classification("education.txt", "Education", "Education", 0.1, 0.4),
            classification("work.txt", "Work", "Education", 0.2, 0.6),
        ]

        evaluation = evaluate_classifications(
            results,
            {"education.txt": "Education", "work.txt": "Work"},
        )

        # Metadata should classify both files correctly here
        self.assertEqual(evaluation["metadata"]["accuracy"], 1.0)
        # Semantic classification intentionally misclassifies the Work file
        self.assertEqual(evaluation["semantic"]["accuracy"], 0.5)
        self.assertEqual(evaluation["semantic"]["weighted_f1"], 1 / 3)
        self.assertEqual(evaluation["semantic"]["per_category"]["Work"]["recall"], 0.0)
        # The matrix uses actual categories as rows and predicted categories as columns
        self.assertEqual(
            evaluation["metadata"]["confusion_matrix"],
            {
                "Education": {"Education": 1, "Work": 0},
                "Work": {"Education": 0, "Work": 1},
            },
        )
        # A negative difference confirms semantic accuracy is below the metadata baseline
        self.assertEqual(evaluation["semantic_accuracy_difference"], -0.5)
        self.assertEqual(
            evaluation["abstentions"],
            {
                "metadata_unclassified": 0,
                "semantic_unclassified": 0,
                "semantic_uncertain": 0,
                "semantic_extraction_failures": 0,
            },
        )
        self.assertEqual(
            evaluation["incorrect_predictions"],
            {"metadata": 0, "semantic": 1},
        )
        # Error analysis identifies the file that the semantic approach classified incorrectly
        self.assertEqual(
            evaluation["error_analysis"],
            [
                {
                    "file_id": "work.txt",
                    "actual_category": "Work",
                    "metadata_category": "Work",
                    "semantic_category": "Education",
                    "metadata_correct": True,
                    "semantic_correct": False,
                    "text_extraction_status": "ready",
                }
            ],
        )
        # Timing totals and averages should cover the same labelled files as the metrics
        self.assertAlmostEqual(
            evaluation["processing_time"]["metadata_total_seconds"], 0.3
        )
        self.assertAlmostEqual(
            evaluation["processing_time"]["semantic_total_seconds"], 1.0
        )
        self.assertAlmostEqual(
            evaluation["processing_time"]["metadata_average_seconds"], 0.15
        )
        self.assertAlmostEqual(
            evaluation["processing_time"]["semantic_average_seconds"], 0.5
        )
        # Overhead shows the additional semantic cost compared with the baseline
        self.assertAlmostEqual(
            evaluation["processing_time"]["semantic_overhead_total_seconds"], 0.7
        )
        self.assertAlmostEqual(
            evaluation["processing_time"]["semantic_overhead_average_seconds"], 0.35
        )

    def test_loads_labels_from_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            # Use a temporary file so the test doesn't depend on repository data
            path = Path(temporary_directory) / "labels.csv"
            path.write_text("file_id,category\nnotes.txt,Personal\n", encoding="utf-8")

            # The loader should return a direct file id to category lookup
            self.assertEqual(load_labels(path), {"notes.txt": "Personal"})

if __name__ == "__main__":
    unittest.main()
