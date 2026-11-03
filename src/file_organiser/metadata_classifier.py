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

# Extract filename words without the extension. Each word in the filename will become searchable
def _filename_tokens(record: FileRecord) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", record.filename.lower().rsplit(".", 1)[0]))

# Main function to classifiy a file using metadata only (from the filename) 
def classify_metadata(record: FileRecord) -> str:
    if record.status != "ready":
        return "Unclassified"

    # Convert a filename into a set of lowercase words so it can be compared with the category keywords
    tokens = _filename_tokens(record)
    # Calculate how many keywords match each category
    scores = {
        category: len(tokens & _CATEGORY_KEYWORDS[category])
        for category in CATEGORIES
    }
    # Find the category with the highest score
    best_category = max(CATEGORIES, key=lambda category: scores[category])
    return best_category if scores[best_category] else "Unclassified"
