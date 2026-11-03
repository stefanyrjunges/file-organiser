import tempfile
import unittest
from pathlib import Path
from file_organiser.scanner import scan_directory

# Function that inherits from unittest.TestCase so we can have some testing tools like assertEqual, assertGreater etc
class ScanDirectoryTests(unittest.TestCase):
    # Testing if supported files are found and unsupported files are ignored
    def test_scans_supported_files_and_ignores_unsupported_files(self):
        # Temporary folder that will be cleaned after the test ends
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            # Supported text file
            (root / "notes.TXT").write_text("notes", encoding="utf-8")
            # Unsupported image file
            (root / "photo.jpg").write_bytes(b"not scanned")
            nested = root / "nested"
            nested.mkdir()
            # Supported pdf file
            (nested / "report.pdf").write_bytes(b"pdf placeholder")

            records = scan_directory(root)

            self.assertEqual(
                [record.file_id for record in records],
                ["nested/report.pdf", "notes.TXT"],
            )
            self.assertEqual(records[1].extension, ".txt")
            self.assertEqual(records[1].status, "ready")
            self.assertGreater(records[1].size_bytes, 0)

    # Test what happens when the user gives the scanner a directory that doesn't exist
    def test_missing_directory_is_reported(self):
        # Test will pass only if the scan_directory() returns a FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            scan_directory("does-not-exist")

if __name__ == "__main__":
    unittest.main()
