import csv
from pathlib import Path
from typing import Iterable
from .pipeline import FileClassification

def load_labels(path: str | Path) -> dict[str, str]:
    # Read the independent ground truth labels that will be used to judge predictions
    with Path(path).expanduser().open(newline="", encoding="utf-8") as file:
        # DictReader lets the file identify labels by column name instead of row position
        rows = csv.DictReader(file)
        # These columns are needed so each label can be matched to a scanned file
        if rows.fieldnames is None or {"file_id", "category"} - set(rows.fieldnames):
            raise ValueError("Labels CSV must contain file_id and category columns")
        labels = {}
        for row in rows:
            # Remove accidental whitespace so a valid file ID isn't missed during matching
            file_id = (row.get("file_id") or "").strip()
            category = (row.get("category") or "").strip()
            # Reject incomplete labels because they would make the evaluation unreliable
            if not file_id or not category:
                raise ValueError("Labels CSV contains an empty file_id or category")
            # A dictionary makes label lookup consistent and avoids comparing row positions
            labels[file_id] = category
    return labels

def _scores(
    actual: list[str], predicted: list[str], categories: Iterable[str]
) -> dict[str, object]:
    # Keep the category values available for metric and matrix calculations
    categories = list(categories)
    # Measure one classifier at a time against the same ground truth values
    # One-vs-rest counting shows how well the classifier is handling each category
    per_category = {}
    for category in categories:
        # A true positive is a file assigned correctly to this category
        true_positive = sum(
            actual_value == category and predicted_value == category
            for actual_value, predicted_value in zip(actual, predicted)
        )
        # A false positive is another category incorrectly assigned to this category
        false_positive = sum(
            actual_value != category and predicted_value == category
            for actual_value, predicted_value in zip(actual, predicted)
        )
        # A false negative is a file from this category assigned somewhere else
        false_negative = sum(
            actual_value == category and predicted_value != category
            for actual_value, predicted_value in zip(actual, predicted)
        )
        # Precision answers how trustworthy predictions of this category are
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        # Recall answers how many files belonging to this category were found
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        # F1 combines precision and recall into one category score
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_category[category] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            # Count actual labels and not predictions, so support is the number of files this category contributes to the evaluation
            "support": sum(actual_value == category for actual_value in actual),
        }

    count = len(per_category)
    # Every file contributes to one category, making this the denominator for the weighted F1 calculation below
    evaluated_files = len(actual)
    # Count category against predicted category for error analysis
    confusion_matrix = {
        actual_category: {
            predicted_category: sum(
                actual_value == actual_category
                and predicted_value == predicted_category
                for actual_value, predicted_value in zip(actual, predicted)
            )
            for predicted_category in categories
        }
        for actual_category in categories
    }
    # Macro averages give every category equal influence even when file counts differ
    return {
        # Accuracy measures the overall proportion of exact correct predictions
        "accuracy": (
            sum(actual_value == predicted_value for actual_value, predicted_value in zip(actual, predicted))
            / len(actual)
            if actual
            else 0.0
        ),
        # Macro averages give each category the same influence in the comparison
        "precision": sum(item["precision"] for item in per_category.values()) / count,
        "recall": sum(item["recall"] for item in per_category.values()) / count,
        "f1": sum(item["f1"] for item in per_category.values()) / count,
        # Weight each category F1 by actual file count, then divide by all files so frequent categories have proportional influence
        "weighted_f1": (
            sum(
                item["f1"] * item["support"]
                for item in per_category.values()
            )
            / evaluated_files
            if evaluated_files
            else 0.0
        ),
        "per_category": per_category,
        "confusion_matrix": confusion_matrix,
        "evaluated_files": evaluated_files,
    }

def evaluate_classifications(
    classifications: list[FileClassification], labels: dict[str, str]
) -> dict[str, object]:
    # Restrict the comparison to labelled files so missing ground truth isn't treated as failure
    labelled = [
        classification
        for classification in classifications
        if classification.record.file_id in labels
    ]
    if not labelled:
        raise ValueError("No scanned files have matching labels")

    # Build matching actual/predicted lists while preserving file's identity
    actual = [labels[item.record.file_id] for item in labelled]
    # Keep the predictions separate so both methods use the same labelled files
    metadata = [item.metadata_category for item in labelled]
    semantic = [item.semantic.category for item in labelled]
    # Include predictions as well as labels so uncertain/unexpected categories are visible
    categories = sorted(set(actual + metadata + semantic))
    # Run the same metric calculation for both approaches to create a fair comparison
    metadata_scores = _scores(actual, metadata, categories)
    semantic_scores = _scores(actual, semantic, categories)
    # This difference shows if semantic analysis improved exact classification
    accuracy_difference = semantic_scores["accuracy"] - metadata_scores["accuracy"]
    # Summarise the measured cost only for files included in the comparison
    metadata_total_seconds = sum(
        item.metadata_processing_seconds for item in labelled
    )
    semantic_total_seconds = sum(
        item.semantic_processing_seconds for item in labelled
    )
    processing_time = {
        "metadata_total_seconds": metadata_total_seconds,
        "semantic_total_seconds": semantic_total_seconds,
        "metadata_average_seconds": metadata_total_seconds / len(labelled),
        "semantic_average_seconds": semantic_total_seconds / len(labelled),
        # Calculating the extra processing cost (overhead) of semantic classification when compared to metadata classification
        "semantic_overhead_total_seconds": (
            semantic_total_seconds - metadata_total_seconds
        ),
        "semantic_overhead_average_seconds": (
            semantic_total_seconds - metadata_total_seconds
        )
        / len(labelled),
    }
    # This is for explaining which files were classified incorrectly. It helps explaining why the accuracy score changed
    error_analysis = [
        {
            "file_id": item.record.file_id,
            "actual_category": labels[item.record.file_id],
            "metadata_category": item.metadata_category,
            "semantic_category": item.semantic.category,
            "metadata_correct": item.metadata_category == labels[item.record.file_id],
            "semantic_correct": item.semantic.category == labels[item.record.file_id],
            "text_extraction_status": item.extraction.status,
        }
        for item in labelled
        if (
            item.metadata_category != labels[item.record.file_id]
            or item.semantic.category != labels[item.record.file_id]
        )
    ]
    # Count every semantic result that returns the fallback category. This will include uncertainty and failures that were converted to Unclassified
    semantic_abstentions = sum(
        item.semantic.category == "Unclassified" for item in labelled
    )
    # The status identifies the low confidence branch. The category count above also includes other routes to Unclassified
    semantic_uncertain = sum(
        item.semantic.status == "uncertain" for item in labelled
    )
    # Count files that had no usable content before semantic classification. Keeps extraction problems separate from ranking mistakes
    semantic_extraction_failures = sum(
        item.extraction.status in {"error", "empty", "unsupported"}
        for item in labelled
    )
    # Metadata uses Unclassified when the filename and extension scores are zero, so count that fallback over the same labelled files
    metadata_unclassified = sum(
        item.metadata_category == "Unclassified" for item in labelled
    )
    # Return detailed results and the direct comparison (used in the research question)
    return {
        "metadata": metadata_scores,
        "semantic": semantic_scores,
        "semantic_accuracy_difference": accuracy_difference,
        "abstentions": {
            # Keep fallback counts separate because the two methods reach Unclassified through different processing paths
            "metadata_unclassified": metadata_unclassified,
            "semantic_unclassified": semantic_abstentions,
            "semantic_uncertain": semantic_uncertain,
            "semantic_extraction_failures": semantic_extraction_failures,
        },
        "incorrect_predictions": {
            # Compare each stored prediction with the label for the same file. This treats Unclassified as wrong for a named ground truth class
            "metadata": sum(
                item.metadata_category != labels[item.record.file_id]
                for item in labelled
            ),
            "semantic": sum(
                item.semantic.category != labels[item.record.file_id]
                for item in labelled
            ),
        },
        "processing_time": processing_time,
        "error_analysis": error_analysis,
    }
