import tempfile
import unittest
from pathlib import Path
from docx import Document
from file_organiser.text_extractor import extract_text

class TextExtractorTests(unittest.TestCase):
    # Verify that a text file produces readable content
    def test_extracts_plain_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "notes.txt"
            path.write_text("A document about a course", encoding="utf-8")

            result = extract_text(path)

            self.assertEqual(result.status, "ready")
            self.assertEqual(result.text, "A document about a course")
            self.assertIsNone(result.error)

    # Verify that tabular CSV content is available to semantic classification
    def test_extracts_csv_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "records.csv"
            path.write_text("Category,Amount\nTravel,120\n", encoding="utf-8")

            result = extract_text(path)

            self.assertEqual(result.status, "ready")
            self.assertIn("Travel 120", result.text)

    # Verify that text in Word paragraphs and tables is collected
    def test_extracts_docx_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "report.docx"
            document = Document()
            document.add_paragraph("Project report")
            document.add_table(rows=1, cols=1).cell(0, 0).text = "Milestone"
            document.save(path)

            result = extract_text(path)

            self.assertEqual(result.status, "ready")
            self.assertIn("Project report", result.text)
            self.assertIn("Milestone", result.text)

    # Verify that an empty document is recorded but separated from an extraction error
    def test_reports_empty_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "empty.txt"
            path.write_text("", encoding="utf-8")

            result = extract_text(path)

            self.assertEqual(result.status, "empty")
            self.assertEqual(result.text, "")
            self.assertIsNone(result.error)

    # Verify that unsupported files aren't opened/classified as readable
    def test_reports_unsupported_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "photo.jpg"
            path.write_bytes(b"not a document")

            result = extract_text(path)

            self.assertEqual(result.status, "unsupported")
            self.assertEqual(result.text, "")
            self.assertIn(".jpg", result.error)

    # Verify that corrupted supported files are recorded as extraction errors
    def test_reports_invalid_docx(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "broken.docx"
            path.write_bytes(b"not a Word document")

            result = extract_text(path)

            self.assertEqual(result.status, "error")
            self.assertEqual(result.text, "")
            self.assertTrue(result.error)

    # Verify that a corrupted PDF is recorded instead of stopping the scan
    def test_reports_invalid_pdf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "broken.pdf"
            path.write_bytes(b"not a PDF document")

            result = extract_text(path)

            self.assertEqual(result.status, "error")
            self.assertEqual(result.text, "")
            self.assertTrue(result.error)

if __name__ == "__main__":
    unittest.main()
