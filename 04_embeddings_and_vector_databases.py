"""
Module 04: Text Embeddings & Vector Databases
===============================================

Now uses your OpenRouter API key for real embeddings.

What is an Embedding?
---------------------
An embedding is a dense vector that represents the semantic meaning of text.
Similar texts have vectors that are close together in vector space.

Key properties:
- Fixed dimensionality (usually 768, 1024, or 1536)
- Dense (all values are non-zero floats)
- Semantic: "dog" and "puppy" are closer than "dog" and "table"
- Direction matters: vector arithmetic works (king - man + woman ≈ queen)

Similarity Metrics
------------------
- **Cosine Similarity**: dot(a, b) / (|a| * |b|). Range [-1, 1]. Most common.
- **Euclidean Distance**: |a - b|. Converts via 1 / (1 + distance).
- **Dot Product**: a · b. Sensitive to vector magnitude.

Vector Databases
----------------
Popular options: Chroma, Pinecone, Weaviate, Qdrant, Milvus, pgvector.

"""

import math
import random
from typing import Any

from shared import embed, requires_api


# ---------------------------------------------------------------------------
# Similarity functions
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def euclidean_similarity(a: list[float], b: list[float]) -> float:
    dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return 1.0 / (1.0 + dist)


# ---------------------------------------------------------------------------
# Simple in-memory vector database
# ---------------------------------------------------------------------------

class VectorDB:
    """A minimal in-memory vector database using real embeddings."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.model_name = model_name
        self.documents: list[dict[str, Any]] = []

    def add(self, text: str, metadata: dict | None = None) -> str:
        """Add a document to the vector store using a real embedding."""
        doc_id = f"doc_{len(self.documents)}"
        vectors = embed([text], model=self.model_name)
        self.documents.append({
            "id": doc_id, "text": text,
            "metadata": metadata or {}, "vector": vectors[0],
        })
        return doc_id

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search for the top_k most similar documents."""
        query_vec = embed([query], model=self.model_name)[0]
        scored = []
        for doc in self.documents:
            score = cosine_similarity(query_vec, doc["vector"])
            scored.append({"id": doc["id"], "text": doc["text"], "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def delete(self, doc_id: str) -> bool:
        for i, doc in enumerate(self.documents):
            if doc["id"] == doc_id:
                self.documents.pop(i)
                return True
        return False

    def count(self) -> int:
        return len(self.documents)


# ---------------------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------------------

def chunk_by_tokens(text: str, chunk_size: int = 200, overlap: int = 20) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def chunk_by_sentences(text: str, max_sentences: int = 5, overlap: int = 1) -> list[str]:
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    for i in range(0, len(sentences), max_sentences - overlap):
        chunk = " ".join(sentences[i : i + max_sentences])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Example: Real embedding pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 04: Text Embeddings & Vector Databases")
    print("=" * 60)

    # 1. Real embeddings
    print("\n--- 1. Real Embeddings (via OpenRouter) ---")
    texts = [
        "I love machine learning and AI.",
        "Deep learning is a fascinating field.",
        "I enjoy cooking Italian food.",
    ]
    try:
        vectors = embed(texts)
        dim = len(vectors[0])
        print(f"Embedding dimension: {dim}")
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                sim = cosine_similarity(vectors[i], vectors[j])
                print(f"  sim('{texts[i][:25]}', '{texts[j][:25]}') = {sim:.4f}")
    except Exception as e:
        print(f"Embedding API failed: {e}")

    # 2. Vector database with real embeddings
    print("\n--- 2. Vector DB with Real Embeddings ---")
    db = VectorDB()
    documents = [
        "Generative AI models can create new content including text, images, and music.",
        "Prompt engineering is the practice of designing inputs for LLMs.",
        "Vector databases store embeddings for fast semantic search.",
        "RAG combines retrieval with generation for accurate answers.",
        "Fine-tuning adapts a pre-trained model to a specific task.",
        "Transformers use self-attention to process sequential data.",
    ]
    try:
        for doc in documents:
            db.add(doc)

        print(f"Indexed {db.count()} documents using real embeddings.")

        query = "How do I find similar documents semantically?"
        results = db.search(query, top_k=3)
        print(f"\nQuery: '{query}'")
        for r in results:
            print(f"  [{r['score']:.4f}] {r['text']}")
    except Exception as e:
        print(f"Vector DB API failed: {e}")

    # 3. Chunking (no API needed)
    print("\n--- 3. Chunking ---")
    long_text = (
        "This is the first sentence about AI. "
        "Here is a second sentence about machine learning. "
        "A third sentence discusses deep learning. "
        "The fourth sentence mentions neural networks. "
        "And the fifth is about transformers. "
        "Finally, sentence six covers attention mechanisms."
    )
    chunks = chunk_by_sentences(long_text, max_sentences=2, overlap=1)
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i}: {chunk}")

    # 4. Chunked search with real embeddings
    print("\n--- 4. Chunked Search with Real Embeddings ---")
    try:
        db2 = VectorDB()
        for chunk in chunks:
            db2.add(chunk)
        results = db2.search("deep learning", top_k=2)
        for r in results:
            print(f"  [{r['score']:.4f}] {r['text']}")
    except Exception as e:
        print(f"Chunked search failed: {e}")