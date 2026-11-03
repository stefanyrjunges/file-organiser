from pathlib import Path
from typing import Iterator
from .models import FileRecord, metadata_for

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt"})

# Function to search through selected folder, subfolders and subfolders inside subfolders. We find regular files and ignore the symbolic links
def _iter_files(root: Path) -> Iterator[Path]:
    try:
        # Searching recursively keeps the scan useful when the selected directory has subfolders
        for path in root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                yield path
    except OSError:
        return

# This function will scan the directory selected and return records for supported files. The directory is validated before the scan happens, if the file can't be inspected, then we'll have an error record instead of stopping the scan
def scan_directory(directory: str | Path) -> list[FileRecord]:
    """Scan a selected directory and return records for supported files.

    The directory itself is validated before scanning. Files that cannot be
    inspected are retained as error records so one failure does not stop the
    scan.
    """
    root = Path(directory).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    # Keeping only supported documents makes sure a later extraction handles known formats
    records = []
    for path in _iter_files(root):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            records.append(metadata_for(path, root))
    return sorted(records, key=lambda record: record.file_id.lower())
