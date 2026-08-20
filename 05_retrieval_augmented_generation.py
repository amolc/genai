"""
Module 05: Retrieval-Augmented Generation (RAG)
================================================

Now uses your OpenRouter API key for real embeddings AND real LLM generation.

What is RAG?
------------
RAG = Retrieval + Augmented Generation. Instead of asking an LLM to answer
from its parametric memory alone, we first retrieve relevant documents from a
knowledge base, stuff them into the prompt, and then generate the answer.

Why RAG?
--------
1. **Factual Accuracy**: Reduces hallucinations by grounding answers in docs.
2. **Up-to-date Knowledge**: Update the knowledge base without retraining.
3. **Source Attribution**: Cite which documents the answer came from.
4. **Domain-specific Knowledge**: Inject proprietary/private data.

RAG Pipeline
------------
1. **Ingestion** (offline): Load → Chunk → Embed → Store in vector DB
2. **Retrieval** (at query time): Embed query → Search vector DB → Re-rank
3. **Generation** (at query time): Build prompt with context → Call LLM

Advanced RAG Techniques
-----------------------
- **Hybrid Search**: Vector + keyword (BM25) search
- **Re-ranking**: Cross-encoder for better relevance scoring
- **Query Rewriting**: Improve retrieval by rewriting the query
- **Self-RAG**: Model decides when to retrieve vs. generate from memory
- **Agentic RAG**: Agent plans retrieval steps (Module 11)

"""

import json
import math
from typing import Any

from shared import chat, embed


# ---------------------------------------------------------------------------
# Vector DB (reusing real embeddings)
# ---------------------------------------------------------------------------

class VectorDB:
    def __init__(self):
        self.documents: list[dict[str, Any]] = []

    def add(self, text: str, metadata: dict | None = None) -> str:
        doc_id = f"doc_{len(self.documents)}"
        vectors = embed([text])
        self.documents.append({
            "id": doc_id, "text": text,
            "metadata": metadata or {}, "vector": vectors[0],
        })
        return doc_id

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query_vec = embed([query])[0]
        scored = []
        for doc in self.documents:
            sim = sum(a * b for a, b in zip(query_vec, doc["vector"]))
            scored.append({"id": doc["id"], "text": doc["text"], "score": sim})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# RAG Pipeline with real LLM generation
# ---------------------------------------------------------------------------

class RAGPipeline:
    """Complete RAG pipeline: index → retrieve → generate (all real API calls)."""

    def __init__(self, llm_model: str = "openai/gpt-4o-mini"):
        self.llm_model = llm_model
        self.vector_db = VectorDB()

    def index_documents(self, documents: list[dict[str, str]]) -> None:
        for doc in documents:
            self.vector_db.add(doc["text"], doc.get("metadata"))

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self.vector_db.search(query, top_k=top_k)

    def build_prompt(self, query: str, retrieved_chunks: list[dict[str, Any]]) -> str:
        context = "\n\n".join(
            f"[Source: {r['id']}] {r['text']}" for r in retrieved_chunks
        )
        prompt = (
            "You are a helpful assistant that answers questions based on the "
            "provided context. If the context does not contain the answer, say "
            "you don't know. Cite your sources.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return prompt

    def query(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """End-to-end RAG: retrieve → generate (both real API calls)."""
        retrieved = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, retrieved)
        answer = chat(
            [{"role": "user", "content": prompt}],
            model=self.llm_model,
        )
        return {
            "query": query,
            "answer": answer,
            "sources": [r["id"] for r in retrieved],
            "retrieved_chunks": retrieved,
        }


# ---------------------------------------------------------------------------
# Query rewriting
# ---------------------------------------------------------------------------

class QueryRewriter:
    """Rewrite user queries to improve retrieval quality."""

    def rewrite(self, query: str) -> str:
        """Rewrite using a real LLM call."""
        prompt = (
            "Rewrite the following user query to be more specific and effective "
            "for semantic search. Return ONLY the rewritten query.\n\n"
            f"Original query: {query}\n"
            "Rewritten query:"
        )
        try:
            return chat([{"role": "user", "content": prompt}], model="openai/gpt-4o-mini").strip()
        except Exception:
            return query


# ---------------------------------------------------------------------------
# Re-ranking with LLM (simulated cross-encoder)
# ---------------------------------------------------------------------------

class CrossEncoder:
    """Use an LLM to re-rank retrieved documents by relevance."""

    def rank(self, query: str, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ask the LLM to score each document's relevance."""
        for doc in documents:
            prompt = (
                f"On a scale of 0 to 10, how relevant is this document to the "
                f"query? Return only a number.\n\n"
                f"Query: {query}\n"
                f"Document: {doc['text']}\n"
                f"Relevance score:"
            )
            try:
                score_text = chat([{"role": "user", "content": prompt}]).strip()
                doc["relevance_score"] = float(score_text) / 10.0
            except (ValueError, Exception):
                doc["relevance_score"] = doc.get("score", 0)

        documents.sort(key=lambda x: x["relevance_score"], reverse=True)
        return documents


# ---------------------------------------------------------------------------
# Example: Full RAG workflow with real API calls
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 05: Retrieval-Augmented Generation (RAG)")
    print("=" * 60)

    # 1. Create RAG pipeline
    rag = RAGPipeline()

    # 2. Index some documents (real embeddings)
    print("\n--- 1. Indexing Documents (real embeddings) ---")
    docs = [
        {"text": "RAG combines retrieval from a knowledge base with LLM generation."},
        {"text": "Vector databases enable fast similarity search for RAG systems."},
        {"text": "Chunking splits documents into manageable pieces for retrieval."},
        {"text": "Embeddings represent text as dense vectors for semantic search."},
        {"text": "Prompt engineering designs inputs to get desired LLM outputs."},
        {"text": "Fine-tuning adapts pre-trained models to specific domains or tasks."},
    ]
    try:
        rag.index_documents(docs)
        print(f"Indexed {len(docs)} documents.")
    except Exception as e:
        print(f"Indexing failed: {e}")

    # 3. Query (real retrieve + real generate)
    print("\n--- 2. RAG Query (real retrieval + LLM) ---")
    try:
        result = rag.query("What is RAG and how does it work?")
        print(f"Query: {result['query']}")
        print(f"Answer: {result['answer']}")
        print(f"Sources: {result['sources']}")
    except Exception as e:
        print(f"RAG query failed: {e}")

    # 4. Show retrieved chunks
    if "result" in dir() and "retrieved_chunks" in result:
        print("\nRetrieved chunks:")
        for chunk in result["retrieved_chunks"]:
            print(f"  [{chunk['score']:.4f}] {chunk['text']}")

    # 5. Query rewriting (real LLM)
    print("\n--- 3. Query Rewriting (real LLM) ---")
    rewriter = QueryRewriter()
    original = "tell me about rag"
    try:
        rewritten = rewriter.rewrite(original)
        print(f"Original:  '{original}'")
        print(f"Rewritten: '{rewritten}'")
    except Exception as e:
        print(f"Query rewriting failed: {e}")

    # 6. Re-ranking (real LLM)
    print("\n--- 4. Re-ranking (real LLM) ---")
    try:
        retrieved = rag.retrieve("vector search", top_k=5)
        print("Before re-ranking:")
        for r in retrieved:
            print(f"  [{r['score']:.4f}] {r['text'][:50]}")

        reranker = CrossEncoder()
        reranked = reranker.rank("vector search", retrieved)
        print("After re-ranking:")
        for r in reranked:
            print(f"  [{r['relevance_score']:.4f}] {r['text'][:50]}")
    except Exception as e:
        print(f"Re-ranking failed: {e}")