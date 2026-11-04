from dataclasses import asdict, dataclass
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
        metadata_category = classify_metadata(record)
        # Extract text from document and run semantic classification with it
        extraction = extract_text(record.path)
        semantic = semantic_classifier.classify_extraction(extraction)
        classifications.append(
            FileClassification(
                record=record,
                metadata_category=metadata_category,
                extraction=extraction,
                semantic=semantic,
            )
        )
    return classifications
