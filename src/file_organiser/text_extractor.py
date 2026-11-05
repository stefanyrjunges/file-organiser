from dataclasses import dataclass
import csv
from pathlib import Path
from zipfile import BadZipFile
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# These extensions match the document formats supported by the scanner
SUPPORTED_TEXT_EXTENSIONS = frozenset({".csv", ".docx", ".pdf", ".txt"})

# This class will keep the extracted text together with the result of the extraction
@dataclass
class TextExtractionResult:
    text: str
    status: str
    error: str | None = None

# Read the contents of a text file using UTF-8 format
def _extract_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def _extract_csv_text(path: Path) -> str:
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        return "\n".join(" ".join(row) for row in rows)

# Read text from each page so if a PDF is >1page, it can be used by the semantic classifier
def _extract_pdf_text(path: Path) -> str:
    # PdfReader opens the document and makes the pages available for extraction
    reader = PdfReader(str(path))
    # If the system found an encrypted PDF (needs password), don't treat it as readable text
    if reader.is_encrypted and reader.decrypt("") == 0:
        raise ValueError("PDF is encrypted and could not be opened")
    # Some pages won't contain text, so use an empty string
    return "\n".join(page.extract_text() or "" for page in reader.pages)

# Collect paragraph and table text from a Word document
def _extract_docx_text(path: Path) -> str:
    document = Document(path)
    text_parts = [paragraph.text for paragraph in document.paragraphs]
    # Tables can also contain useful document content, so we include those
    for table in document.tables:
        for row in table.rows:
            text_parts.append(" ".join(cell.text for cell in row.cells))
    # New lines keep paragraphs and table rows separate for processing later
    return "\n".join(text_parts)

# Extract readable text but don't treat an unsupported/failed file as successful
def extract_text(path: str | Path) -> TextExtractionResult:
    file_path = Path(path).expanduser()
    extension = file_path.suffix.lower()

    # Unsupported files are reported before the system makes an attempt to open them
    if extension not in SUPPORTED_TEXT_EXTENSIONS:
        return TextExtractionResult(
            text="",
            status="unsupported",
            error=f"Unsupported file extension: {extension or '[none]'}",
        )

    try:
        if extension == ".csv":
            text = _extract_csv_text(file_path)
        elif extension == ".txt":
            text = _extract_text_file(file_path)
        elif extension == ".pdf":
            text = _extract_pdf_text(file_path)
        else:
            text = _extract_docx_text(file_path)
    except (
        OSError,
        UnicodeError,
        ValueError,
        PdfReadError,
        PackageNotFoundError,
        BadZipFile,
    ) as error:
        # Returning the error lets the rest of the scan continue
        return TextExtractionResult(text="", status="error", error=str(error))

    # A successful read without any content is treated differently from a file that couldn't be opened
    if not text.strip():
        return TextExtractionResult(text="", status="empty")
    # The extracted content is ready for the semantic classification stage
    return TextExtractionResult(text=text, status="ready")
