import argparse
import json
from pathlib import Path
from .scanner import scan_directory

# This function will parse the CLI argument
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan supported documents and collect file metadata"
    )
    # User needs to provide a directory
    parser.add_argument("directory", type=Path, help="Directory to scan")
    # User can also provide an output filename, but that's optional
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write scan results to this JSON file instead of stdout",
    )
    return parser

# Main function that controls the app and returns an int status code
def main() -> int:
    # Read the arguments containing the values entered by the user
    args = build_parser().parse_args()
    try:
        # Scanning only the directory selected by the user keeps the app local+controlled
        records = scan_directory(args.directory)
    # Handling invalid directories
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"Error: {error}")
        return 2

    # Resut dictionary. This has the complete scan result
    result = {
        # Converting the path into absolute path and Path object into text. Also if the user uses "~" we can expand it
        "directory": str(args.directory.expanduser().resolve()),
        "supported_extensions": [".docx", ".pdf", ".txt"],
        "files": [record.to_dict() for record in records],
    }
    # Converting result to JSON. This will make the scan reproducible and easy to inspect later. Also using indent so the output is easier to read, otherwise it'd be just a long line
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0

if __name__ == "__main__":
    # Pass the return value back to OS
    raise SystemExit(main())
