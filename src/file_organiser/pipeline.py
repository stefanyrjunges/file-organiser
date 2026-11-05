from dataclasses import asdict, dataclass
from time import perf_counter
from .metadata_classifier import classify_metadata
from .models import FileRecord
from .semantic_classifier import SemanticClassificationResult, SemanticClassifier
from .text_extractor import TextExtractionResult, extract_text

@dataclass
class FileClassification:
    # Here we can keep predictions and the extraction result together for comparison
    record: FileRecord
    metadata_category: str
    extraction: TextExtractionResult
    semantic: SemanticClassificationResult
    metadata_processing_seconds: float = 0.0
    semantic_processing_seconds: float = 0.0

    # Turn the classification results into dictionary
    def to_dict(self) -> dict:
        # First convert file records to a dictionary
        result = asdict(self.record)
        # Then add the metadata classifiction, extract results and semantic classification
        result.update(
            {
                "metadata_category": self.metadata_category,
                "text_extraction": asdict(self.extraction),
                "semantic": asdict(self.semantic),
                "processing_time": {
                    "metadata_seconds": self.metadata_processing_seconds,
                    "semantic_seconds": self.semantic_processing_seconds,
                },
            }
        )
        return result

def classify_records(
    records: list[FileRecord], semantic_classifier: SemanticClassifier
) -> list[FileClassification]:
    # Run both approaches on the same files so their results can be evaluated in a fair way
    classifications = []
    for record in records:
        # Run metadata classification. The metadata baseline won't use document contents
        metadata_started = perf_counter()
        metadata_category = classify_metadata(record)
        metadata_processing_seconds = perf_counter() - metadata_started
        # Extract text from document and run semantic classification with it
        semantic_started = perf_counter()
        extraction = extract_text(record.path)
        semantic = semantic_classifier.classify_extraction(extraction)
        semantic_processing_seconds = perf_counter() - semantic_started
        classifications.append(
            FileClassification(
                record=record,
                metadata_category=metadata_category,
                extraction=extraction,
                semantic=semantic,
                metadata_processing_seconds=metadata_processing_seconds,
                semantic_processing_seconds=semantic_processing_seconds,
            )
        )
    return classifications
