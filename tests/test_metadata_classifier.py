import unittest
from file_organiser.metadata_classifier import classify_metadata
from file_organiser.models import FileRecord

# Create a shared standard FileRecord for the tests
def record(filename: str, status: str = "ready") -> FileRecord:
    extension = "." + filename.rsplit(".", 1)[1].lower() if "." in filename else ""
    return FileRecord(
        file_id=filename,
        path=filename,
        filename=filename,
        extension=extension,
        size_bytes=10,
        modified_at="2026-01-01T00:00:00",
        status=status,
    )

class MetadataClassifierTests(unittest.TestCase):
    # Verifies normal keyword classification
    def test_classifies_filename_using_matching_keywords(self):
        self.assertEqual(
            classify_metadata(record("2026-course-assignment.txt")),
            "Education",
        )

    # Verifies that tie-breaking is working (in case two categories receive one point)
    def test_uses_category_order_for_ties(self):
        self.assertEqual(
            classify_metadata(record("course-work-notes.txt")),
            "Education",
        )

    # Verifies that the unclassified category works
    def test_returns_unclassified_without_a_matching_keyword(self):
        self.assertEqual(classify_metadata(record("notes.txt")), "Unclassified")

    def test_uses_meaningful_extension_metadata(self):
        self.assertEqual(classify_metadata(record("script.py")), "Technology")

    def test_does_not_assign_csv_files_to_finance_by_extension(self):
        self.assertEqual(classify_metadata(record("data.csv")), "Unclassified")

    def test_does_not_classify_empty_files(self):
        empty_record = record("course.txt")
        empty_record.size_bytes = 0
        self.assertEqual(classify_metadata(empty_record), "Unclassified")

    # If status is equal to error, this tests that the classifier returns Unclassified
    def test_does_not_classify_metadata_errors(self):
        self.assertEqual(
            classify_metadata(record("budget.txt", status="error")),
            "Unclassified",
        )

if __name__ == "__main__":
    unittest.main()
