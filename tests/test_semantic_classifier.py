import unittest
from file_organiser.semantic_classifier import SemanticClassifier
from file_organiser.text_extractor import TextExtractionResult

class FakeEncoder:
    # Use small handwritten vectors so the tests don't download a model
    def encode(self, texts, convert_to_numpy=True):
        del convert_to_numpy
        vectors = {
            "University and school learning, classes, lectures, courses, attendance, assignments, research, students, modules, marks and study results": [
                1,
                0,
            ],
            "Employment, job applications, candidates, screening, colleagues, clients, meetings, offices, professional tasks and business work": [
                0,
                1,
            ],
            "course assignment notes": [1, 0],
            "work meeting notes": [0, 1],
        }
        return [
            [1, 0] if text.startswith("course ") else vectors.get(text, [0.5, 0.5])
            for text in texts
        ]


class SemanticClassifierTests(unittest.TestCase):
    # Create the classifier one time with a predictable and fake encoder
    def setUp(self):
        self.classifier = SemanticClassifier(FakeEncoder())

    # Verify that the closest category is selected using cosine similarity
    def test_selects_category_with_highest_similarity(self):
        result = self.classifier.classify("course assignment notes")

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.category, "Education")
        self.assertGreater(result.scores["Education"], result.scores["Work"])

    # Verify that every category score is retained for evaluation later
    def test_returns_scores_for_each_category(self):
        result = self.classifier.classify("work meeting notes")

        self.assertEqual(set(result.scores), {
            "Education",
            "Work",
            "Finance",
            "Personal",
            "Legal",
            "Project",
            "Health",
            "Travel",
            "Technology",
        })

    def test_marks_close_scores_as_uncertain(self):
        result = self.classifier.classify("unrelated text")

        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.category, "Unclassified")
        self.assertEqual(result.margin, 0)

    def test_splits_long_text_before_encoding(self):
        text = "course " * 121

        result = self.classifier.classify(text)

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.category, "Education")

    # Verify that empty extracted text isn't being sent to the embedding model
    def test_reports_empty_text(self):
        result = self.classifier.classify("")

        self.assertEqual(result.category, "Unclassified")
        self.assertEqual(result.status, "empty")
        self.assertEqual(result.scores, {})

    # Verify that failed extraction isn't being treated as semantic success
    def test_does_not_classify_extraction_errors(self):
        extraction = TextExtractionResult(
            text="",
            status="error",
            error="Couldn't read the document",
        )

        result = self.classifier.classify_extraction(extraction)

        self.assertEqual(result.category, "Unclassified")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Couldn't read the document")

if __name__ == "__main__":
    unittest.main()
