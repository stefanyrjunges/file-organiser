import math
from dataclasses import dataclass
from typing import Sequence
from .text_extractor import TextExtractionResult

# These descriptions give the embedding model a more consistent meaning for the categories. The model will turn every description into an embedding (list of numbers representing its meaning). Document text is converted the same way for comparison
CATEGORY_DESCRIPTIONS = {
    "Education": "University and school learning, classes, lectures, courses, attendance, assignments, research, students, modules, marks and study results",
    "Work": "Employment, job applications, candidates, screening, colleagues, clients, meetings, offices, professional tasks and business work",
    "Finance": "Money, bank transactions, card payments, budgets, expenses, electricity bills, invoices, receipts, salaries, taxes and financial statements",
    "Personal": "Private life, family, hobbies, recipes, diaries, letters, reminders, daily routines and everyday personal records",
    "Legal": "Law, contracts, rental leases, agreements, obligations, courts, lawyers, policies and legal information",
    "Project": "Project planning, proposals, releases, milestones, deliverables, development tasks, roadmaps, sprints and project work",
    "Health": "Medical care, doctors, clinics, fitness, wellness, health appointments, medical reports, health records and prescriptions",
    "Travel": "Flights, flight confirmations, hotels, holidays, bookings, journeys, itineraries, schedules, passports and travel plans",
    "Technology": "Computers, programming, Python, APIs, devices, software, version records, hardware, code, documentation and technology",
}

# Split long documents into 120 word chunks. This is because all-MiniLM-L6-v2 has a max sequence length of 256 tokens so we need to prevent the app from crashing with long documents
MAX_CHUNK_WORDS = 120
# Research showed that the result would be less convincing without a similarity threshold/minimum difference between the highest scores in the case of uncertain classification. Added a threshold+minimum margin
SIMILARITY_THRESHOLD = 0.20
MINIMUM_MARGIN = 0.03

@dataclass
class SemanticClassificationResult:
    category: str
    scores: dict[str, float]
    status: str
    error: str | None = None
    confidence: float | None = None
    margin: float | None = None

# Convert model output into normal Python vectors so the classifier can use the same format if the model returns a list or a NumPy array
def _as_vectors(embeddings: object) -> list[list[float]]:
    # Some models wil return NumPy arrays, so convert them into normal Python lists
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    # The classifier expects one vector for each piece of input text
    if not isinstance(embeddings, (list, tuple)):
        raise ValueError("Embedding model returned an invalid result")
    vectors = []
    for vector in embeddings:
        # Each item needs to be one vector containing the numerical text representation
        if not isinstance(vector, (list, tuple)):
            raise ValueError("Embedding model returned an invalid vector")
        vectors.append([float(value) for value in vector])
    # Empty vectors can't represent text or be compared with another embedding
    if not vectors or any(not vector for vector in vectors):
        raise ValueError("Embedding model returned an empty vector")
    return vectors

# Calculate cosine similarity using Python's math module. This compares the direction of two embedding vectors and tells us how similar their text meanings are. The math module is enough for this calculation, so another numerical dependency isn't needed just to compare document and category embeddings
def _cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    # Vectors need to describe the same embedding space before they can be compared
    if len(first) != len(second):
        raise ValueError("Embedding vectors have different dimensions")
    # The vector lengths make the comparison about direction instead of total size
    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))
    # A zero vector doesn't have a direction, so cosine similarity can't be calculated for it
    if not first_length or not second_length:
        raise ValueError("Cannot compare a zero-length embedding vector")
    # The dot product shows how close the two embedding directions match
    return sum(a * b for a, b in zip(first, second)) / (
        first_length * second_length
    )

# This function takes text and splits it into chunks. Each chunk has a maximum number of words (defined in the variable)
def _text_chunks(text: str, max_words: int = MAX_CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [
        " ".join(words[start : start + max_words])
        for start in range(0, len(words), max_words)
    ]

# Load the pretrained model only when a real semantic classification run needs it. The pretrained model converts text into embeddings without us training a model ourselves. Loading it only when they're needed keeps imports/unit tests lightweight
def create_sentence_transformer(model_name: str = "all-MiniLM-L6-v2") -> object:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "sentence-transformers is required for semantic classification"
        ) from error
    return SentenceTransformer(model_name)

class SemanticClassifier:
    # Store the encoder and encode category descriptions once. The encoder converts each description into an embedding and then we reuse those vectors for every document to avoid repeating the same model work
    def __init__(
        self,
        encoder: object,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        minimum_margin: float = MINIMUM_MARGIN,
    ) -> None:
        self.encoder = encoder
        self.similarity_threshold = similarity_threshold
        self.minimum_margin = minimum_margin
        descriptions = list(CATEGORY_DESCRIPTIONS.values())
        self.category_vectors = _as_vectors(
            encoder.encode(descriptions, convert_to_numpy=True)
        )

    # Convert the document text into an embedding and compare it with every category embedding. The category with the highest similarity is treated as the closest meaning match
    def classify(self, text: str) -> SemanticClassificationResult:
        if not text.strip():
            return SemanticClassificationResult(
                category="Unclassified",
                scores={},
                status="empty",
            )

        try:
            chunks = _text_chunks(text)
            # Convert chunks to embedding
            chunk_vectors = _as_vectors(
                self.encoder.encode(chunks, convert_to_numpy=True)
            )
            # Calculate average chunk embedding
            document_vector = [
                sum(vector[index] for vector in chunk_vectors) / len(chunk_vectors)
                for index in range(len(chunk_vectors[0]))
            ]
            scores = {
                category: _cosine_similarity(document_vector, category_vector)
                for category, category_vector in zip(
                    CATEGORY_DESCRIPTIONS, self.category_vectors
                )
            }
        except (AttributeError, TypeError, ValueError) as error:
            return SemanticClassificationResult(
                category="Unclassified",
                scores={},
                status="error",
                error=str(error),
            )

        ranked_categories = sorted(
            scores, key=lambda category: scores[category], reverse=True
        )
        best_category = ranked_categories[0]
        confidence = scores[best_category]
        margin = confidence - scores[ranked_categories[1]]
        if (
            confidence < self.similarity_threshold
            or margin < self.minimum_margin
        ):
            # Weak/ambiguous matches will receive the status=uncertain
            return SemanticClassificationResult(
                category="Unclassified",
                scores=scores,
                status="uncertain",
                confidence=confidence,
                margin=margin,
            )
        return SemanticClassificationResult(
            category=best_category,
            scores=scores,
            status="ready",
            confidence=confidence,
            margin=margin,
        )

    # Only classify extracted text when extraction was successful. Passing failures keeps extraction problems separate from semantic results
    def classify_extraction(
        self, extraction: TextExtractionResult
    ) -> SemanticClassificationResult:
        if extraction.status != "ready":
            return SemanticClassificationResult(
                category="Unclassified",
                scores={},
                status=extraction.status,
                error=extraction.error,
            )
        return self.classify(extraction.text)
