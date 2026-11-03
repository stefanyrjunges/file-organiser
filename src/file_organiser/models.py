from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

# Using a python decorator so we can create this common class functionality
@dataclass
class FileRecord:
    file_id: str
    path: str
    filename: str
    extension: str
    size_bytes: Optional[int]
    modified_at: Optional[str]
    status: str
    error: Optional[str] = None

    # Method that will convert the record into a dictionary. This way we can write to JSON
    def to_dict(self) -> dict:
        return asdict(self)

# With this method we can read metadata from a file and create a FileRecord
def metadata_for(path: Path, root: Path) -> FileRecord:
    # Creating an identifier from the file's location inside the scanned directory
    relative_path = path.relative_to(root)
    try:
        # Reading metadata will let the classifiers use file details without opening document contents
        file_stat = path.stat()
        return FileRecord(
            file_id=relative_path.as_posix(),
            path=str(path),
            filename=path.name,
            extension=path.suffix.lower(),
            size_bytes=file_stat.st_size,
            modified_at=datetime.fromtimestamp(
                file_stat.st_mtime
            ).isoformat(timespec="seconds"),
            status="ready",
        )
    # Recording the error instead of stopping the entire scan when the metadata can't be read
    except (OSError, ValueError) as error:
        return FileRecord(
            file_id=relative_path.as_posix(),
            path=str(path),
            filename=path.name,
            extension=path.suffix.lower(),
            size_bytes=None,
            modified_at=None,
            status="error",
            error=str(error),
        )
