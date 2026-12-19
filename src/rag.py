"""Retrieval-Augmented Generation (RAG) pipeline, standard library only.

Steps: chunk documents -> TF-IDF index -> retrieve top chunks for a
question -> build a grounded prompt / extractive answer with citations.

The default answerer is extractive (quotes the best sentences), so the
project runs with no API key. `build_prompt` shows exactly what would be
sent to an LLM, and `answer_with_llm` accepts any callable LLM client.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or",
             "what", "how", "why", "when", "where", "which", "does", "do"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 2]


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


def chunk_document(doc_id: str, text: str, max_words: int = 60,
                   overlap: int = 10) -> list[Chunk]:
    words = text.split()
    chunks, start, index = [], 0, 0
    while start < len(words):
        piece = " ".join(words[start:start + max_words])
        chunks.append(Chunk(doc_id, index, piece))
        index += 1
        start += max_words - overlap
    return chunks


class TfidfIndex:
    """TF-IDF vectors + cosine similarity, implemented from scratch."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        n = len(chunks)
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.idf = {term: math.log((n + 1) / (count + 1)) + 1
                    for term, count in df.items()}
        self.vectors = [self._vectorize(tokens) for tokens in self.doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
                  for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {t: v / norm for t, v in vector.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        query_vector = self._vectorize(tokenize(query))
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(v * vector.get(t, 0.0) for t, v in query_vector.items())
            scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda pair: -pair[1])
        return [(c, s) for c, s in scored[:k] if s > 0]


def build_prompt(question: str, retrieved: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(f"[{c.doc_id}#{c.chunk_id}] {c.text}"
                          for c, _ in retrieved)
    return ("Answer the question using only the context below. "
            "Cite sources like [doc#chunk]. If the context does not "
            "contain the answer, say so.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")


def extractive_answer(question: str,
                      retrieved: list[tuple[Chunk, float]]) -> str:
    """No-LLM fallback: return the most relevant sentences with citations."""
    if not retrieved:
        return "I could not find anything relevant in the documents."
    query_terms = set(tokenize(question))
    sentences = []
    for chunk, _score in retrieved:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap:
                sentences.append((overlap, sentence.strip(),
                                  f"[{chunk.doc_id}#{chunk.chunk_id}]"))
    sentences.sort(key=lambda row: -row[0])
    chosen = sentences[:3]
    if not chosen:
        chunk = retrieved[0][0]
        return f"{chunk.text} [{chunk.doc_id}#{chunk.chunk_id}]"
    return " ".join(f"{text} {cite}" for _o, text, cite in chosen)


class RagPipeline:
    def __init__(self, documents: dict[str, str]):
        chunks: list[Chunk] = []
        for doc_id, text in documents.items():
            chunks.extend(chunk_document(doc_id, text))
        self.index = TfidfIndex(chunks)

    def ask(self, question: str, k: int = 3) -> dict:
        retrieved = self.index.search(question, k=k)
        return {
            "question": question,
            "answer": extractive_answer(question, retrieved),
            "sources": [{"doc": c.doc_id, "chunk": c.chunk_id, "score": s}
                        for c, s in retrieved],
            "llm_prompt": build_prompt(question, retrieved),
        }

    def answer_with_llm(self, question: str, llm_callable, k: int = 3) -> str:
        """Plug in any LLM: llm_callable(prompt: str) -> str."""
        retrieved = self.index.search(question, k=k)
        return llm_callable(build_prompt(question, retrieved))
