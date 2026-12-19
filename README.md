# LLM RAG Document Q&A

A complete **Retrieval-Augmented Generation** pipeline built from scratch
with the Python standard library: document chunking, a TF-IDF index,
cosine-similarity retrieval, grounded prompt construction, and answers
with citations. It runs with **no API key** thanks to an extractive
answering fallback, and can plug into any LLM through one callable.

> Learning project over a small sample knowledge base in `data/documents.py`.
> Replace those documents with your own text to ask questions about them.

## Run it

```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```

Requires Python 3.10+. No dependencies.

## Structure

```
data/documents.py   sample knowledge base (3 documents)
src/rag.py          chunking, TfidfIndex, build_prompt, RagPipeline
demo.py             asks 4 questions (incl. one the docs cannot answer)
tests/              unit tests (tokenising, chunking, retrieval, citations)
```

## How it works

1. **Chunk** each document into overlapping word windows.
2. **Index** chunks as TF-IDF vectors.
3. **Retrieve** the top-k chunks most similar to the question.
4. **Answer** extractively with `[doc#chunk]` citations — or pass the
   grounded prompt from `build_prompt()` to an LLM:

```python
pipeline = RagPipeline(DOCUMENTS)
answer = pipeline.answer_with_llm(question, llm_callable=lambda prompt: my_llm(prompt))
```

## Learning notes

- **Grounding**: the prompt instructs the model to answer only from the
  retrieved context and to say so when the answer is absent — the demo's
  last question shows the no-evidence behaviour.
- **TF-IDF vs. embeddings**: TF-IDF matches exact words; embedding models
  also match meaning ("car" ≈ "automobile"). The pipeline shape is identical.
- **Chunk size trade-off**: small chunks retrieve precisely but lose
  context; overlap keeps sentences from being cut in half.
- Natural next steps: sentence-transformer embeddings, a vector store
  (FAISS/Chroma), reranking, and evaluation with question/answer pairs.
