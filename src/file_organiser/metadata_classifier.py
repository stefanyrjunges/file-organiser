import re
from .models import FileRecord

# Starting point of allowed classification categories
CATEGORIES = (
    "Education",
    "Work",
    "Finance",
    "Personal",
    "Legal",
    "Projects",
    "Health",
    "Travel",
    "Technology",
    "Unclassified",
)

# Each category also has keywords associated
_CATEGORY_KEYWORDS = {
    "Education": frozenset(
        {
            "assignment",
            "course",
            "education",
            "lecture",
            "module",
            "school",
            "thesis",
            "university",
        }
    ),
    "Work": frozenset(
        {
            "client",
            "colleague",
            "meeting",
            "office",
            "resume",
            "work",
        }
    ),
    "Finance": frozenset(
        {
            "budget",
            "expense",
            "finance",
            "financial",
            "invoice",
            "receipt",
            "salary",
            "statement",
            "tax",
        }
    ),
    "Personal": frozenset(
        {
            "diary",
            "family",
            "hobby",
            "letter",
            "personal",
            "recipe",
        }
    ),
    "Legal": frozenset(
        {
            "agreement",
            "court",
            "contract",
            "law",
            "lawyer",
            "legal",
            "policy",
        }
    ),
    "Projects": frozenset(
        {
            "deliverable",
            "milestone",
            "project",
            "roadmap",
            "sprint",
            "task",
        }
    ),
    "Health": frozenset(
        {
            "appointment",
            "doctor",
            "fitness",
            "health",
            "medical",
            "prescription",
        }
    ),
    "Travel": frozenset(
        {
            "booking",
            "flight",
            "holiday",
            "hotel",
            "itinerary",
            "passport",
            "travel",
        }
    ),
    "Technology": frozenset(
        {
            "code",
            "computer",
            "github",
            "hardware",
            "programming",
            "software",
            "technology",
        }
    ),
    "Unclassified": frozenset(
        {
        }
    ),
}

# Use extension too if the format is meaningful for the classification
_EXTENSION_CATEGORIES = {
    ".csv": "Finance",
    ".ipynb": "Technology",
    ".js": "Technology",
    ".json": "Technology",
    ".py": "Technology",
    ".tex": "Education",
}

# Extract filename words without the extension. Each word in the filename will become searchable
def _filename_tokens(record: FileRecord) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", record.filename.lower().rsplit(".", 1)[0]))

# Main function to classify a file using metadata only
def classify_metadata(record: FileRecord) -> str:
    if record.status != "ready":
        return "Unclassified"

    # Convert filename words into a set so they can be compared with category keywords
    tokens = _filename_tokens(record)
    extension_category = _EXTENSION_CATEGORIES.get(record.extension.lower())
    scores = {
        category: len(tokens & _CATEGORY_KEYWORDS[category])
        for category in CATEGORIES
    }
    # Add the extension to the score as well if it's relevant
    if extension_category:
        scores[extension_category] += 1
    # Empty files don't provide enough evidence to match a category
    if record.size_bytes == 0:
        return "Unclassified"
    best_category = max(CATEGORIES, key=lambda category: scores[category])
    return best_category if scores[best_category] else "Unclassified"
