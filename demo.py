"""Demo: ask questions over the sample documents, see answers + sources."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "data"))
from documents import DOCUMENTS  # noqa: E402
from rag import RagPipeline  # noqa: E402

pipeline = RagPipeline(DOCUMENTS)
questions = [
    "What is a convention de stage for an internship in France?",
    "How does retrieval augmented generation reduce hallucination?",
    "What is the difference between regression and classification?",
    "Who won the football match yesterday?",
]
for question in questions:
    result = pipeline.ask(question)
    print(f"Q: {question}")
    print(f"A: {result['answer']}")
    print(f"Sources: {result['sources']}\n")
