import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from documents import DOCUMENTS  # noqa: E402
from rag import RagPipeline, chunk_document, tokenize  # noqa: E402


class TestRag(unittest.TestCase):
    def setUp(self):
        self.pipeline = RagPipeline(DOCUMENTS)

    def test_tokenize_removes_stopwords(self):
        self.assertNotIn("the", tokenize("The model and the data"))

    def test_chunking_overlaps(self):
        chunks = chunk_document("d", " ".join(["word"] * 100),
                                max_words=60, overlap=10)
        self.assertGreater(len(chunks), 1)

    def test_retrieves_relevant_document(self):
        result = self.pipeline.ask("How does RAG use retrieved chunks?")
        self.assertTrue(result["sources"])
        self.assertEqual(result["sources"][0]["doc"], "rag-explained")

    def test_answer_has_citation(self):
        result = self.pipeline.ask("What is a convention de stage?")
        self.assertIn("[internship-guide#", result["answer"])

    def test_irrelevant_question_returns_no_sources(self):
        result = self.pipeline.ask("quantum chromodynamics lattice gauge")
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
