"""
Module 06: Graph RAG & Knowledge Graphs
========================================

What is a Knowledge Graph?
--------------------------
A knowledge graph (KG) represents entities (nodes) and their relationships
(edges). For example: (Paris) --[capital_of]--> (France). KGs capture
structured, relational knowledge that is hard to represent in flat text.

Why Use Graphs for RAG?
-----------------------
Standard RAG (Module 05) retrieves chunks based on semantic similarity, but:
1. It misses relational connections (e.g., "Who is the CEO of the company that
   acquired OpenAI?")
2. It struggles with multi-hop reasoning
3. It doesn't leverage structured relationships

Graph RAG addresses these by combining vector search on text chunks with
graph traversal on structured knowledge.

Graph RAG Pipeline
-------------------
1. **Entity Extraction**: Use an LLM to extract entities and relations from
   documents.
2. **Graph Construction**: Build a knowledge graph (nodes = entities, edges =
   relationships).
3. **Hybrid Retrieval**: 
   a. Vector search finds relevant chunks (like standard RAG)
   b. Graph traversal finds connected entities (multi-hop reasoning)
   c. Combine results
4. **Generation**: LLM generates answer from both vector + graph context.

Key Concepts
------------
- **Node**: An entity (person, place, organization, concept)
- **Edge**: A relationship between two entities
- **Triple**: (subject, predicate, object) — the fundamental unit of a KG
- **Embedding on Graph**: Some approaches embed nodes as vectors for graph
  similarity search
- **Graph Traversal Algorithms**: BFS, DFS, shortest path, PageRank

Popular Graph Databases
-----------------------
- **Neo4j**: Most popular graph DB, uses Cypher query language
- **ArangoDB**: Multi-model (document + graph)
- **Amazon Neptune**: Managed graph DB
- **NetworkX**: Python library for in-memory graphs (learning/research)

"""

from __future__ import annotations
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Knowledge graph data structures
# ---------------------------------------------------------------------------

@dataclass
class Triple:
    subject: str
    predicate: str
    object: str
    metadata: dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    """Simple in-memory knowledge graph for learning.

    In production, use Neo4j, NetworkX, or RDFlib.
    """

    def __init__(self):
        self.triples: list[Triple] = []
        self.nodes: set[str] = set()
        # Adjacency lists for fast traversal
        self._outgoing: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self._incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def add_triple(
        self, subject: str, predicate: str, object: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a triple (subject, predicate, object) to the graph."""
        triple = Triple(subject, predicate, object, metadata or {})
        self.triples.append(triple)
        self.nodes.add(subject)
        self.nodes.add(object)
        self._outgoing[subject].append((predicate, object, subject))
        self._incoming[object].append((predicate, subject, object))

    def query(
        self, subject: str | None = None, predicate: str | None = None,
        object: str | None = None,
    ) -> list[Triple]:
        """Query triples by subject, predicate, or object (None = wildcard)."""
        results = []
        for t in self.triples:
            if subject is not None and t.subject != subject:
                continue
            if predicate is not None and t.predicate != predicate:
                continue
            if object is not None and t.object != object:
                continue
            results.append(t)
        return results

    def get_neighbors(self, node: str) -> dict[str, list[str]]:
        """Get all neighbors of a node, grouped by relationship."""
        neighbors: dict[str, list[str]] = defaultdict(list)
        for pred, obj, _ in self._outgoing[node]:
            neighbors[pred].append(obj)
        for pred, subj, _ in self._incoming[node]:
            neighbors[f"<--{pred}--"].append(subj)
        return dict(neighbors)

    def traverse_bfs(self, start: str, max_depth: int = 2) -> list[list[str]]:
        """BFS traversal from a start node, returning paths."""
        paths: list[list[str]] = []
        queue: list[tuple[str, list[str], int]] = [(start, [start], 0)]
        visited = set()

        while queue:
            node, path, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for pred, obj, _ in self._outgoing[node]:
                if obj not in visited:
                    new_path = path + [f"--{pred}-->", obj]
                    paths.append(new_path)
                    queue.append((obj, new_path, depth + 1))
                    visited.add(obj)

        return paths

    def to_dict(self) -> dict:
        return {
            "nodes": list(self.nodes),
            "triples": [
                {"subject": t.subject, "predicate": t.predicate, "object": t.object}
                for t in self.triples
            ],
        }


# ---------------------------------------------------------------------------
# Entity extraction (simulated LLM)
# ---------------------------------------------------------------------------

class EntityExtractor:
    """Extract entities and relations from text using an LLM.

    In production, this would call an LLM with a structured extraction prompt.
    """

    def extract_triples(self, text: str) -> list[dict[str, str]]:
        """Simulate extracting (subject, predicate, object) triples from text."""
        # Simple pattern-based extraction for demonstration
        import re

        triples = []
        patterns = [
            (r"(\w+) is a (\w+)", "is_a"),
            (r"(\w+) is located in (\w+)", "located_in"),
            (r"(\w+) works for (\w+)", "works_for"),
            (r"(\w+) founded (\w+)", "founded"),
            (r"(\w+) acquired (\w+)", "acquired"),
            (r"(\w+) is the (?:CEO|CTO|CFO) of (\w+)", "is_ceo_of"),
        ]

        for pattern, pred in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                triples.append({"subject": m[0], "predicate": pred, "object": m[1]})

        return triples


# ---------------------------------------------------------------------------
# Graph RAG Pipeline
# ---------------------------------------------------------------------------

class GraphRAG:
    """Combines vector search (standard RAG) with knowledge graph traversal."""

    def __init__(self):
        self.graph = KnowledgeGraph()
        self.extractor = EntityExtractor()
        # Store text chunks for vector search
        self.chunks: list[str] = []

    def index_document(self, text: str) -> None:
        """Index a document: extract entities and add to graph, store chunk."""
        triples = self.extractor.extract_triples(text)
        for t in triples:
            self.graph.add_triple(t["subject"], t["predicate"], t["object"])
        self.chunks.append(text)

    def retrieve(
        self, query: str, top_k: int = 3, max_depth: int = 2
    ) -> dict[str, Any]:
        """Hybrid retrieval: graph traversal + keyword matching.

        Returns:
        - graph_context: triples found via graph traversal
        - text_context: relevant text chunks
        """
        # 1. Extract entities from query
        query_triples = self.extractor.extract_triples(query)
        entities_in_query = set()
        for t in query_triples:
            entities_in_query.add(t["subject"])
            entities_in_query.add(t["object"])

        # 2. Graph traversal from matched entities
        graph_context = []
        for entity in entities_in_query:
            if entity in self.graph.nodes:
                # Get direct neighbors
                neighbors = self.graph.get_neighbors(entity)
                for pred, objs in neighbors.items():
                    for obj in objs:
                        graph_context.append({
                            "subject": entity, "predicate": pred, "object": obj
                        })
                # BFS traversal
                paths = self.graph.traverse_bfs(entity, max_depth=max_depth)
                for path in paths:
                    graph_context.append({"path": " → ".join(path)})

        # 3. Keyword match on text chunks
        query_words = set(query.lower().split())
        scored_chunks = []
        for i, chunk in enumerate(self.chunks):
            chunk_words = set(chunk.lower().split())
            overlap = len(query_words & chunk_words)
            scored_chunks.append({"text": chunk, "score": overlap, "index": i})
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)

        return {
            "graph_context": graph_context[:top_k],
            "text_context": scored_chunks[:top_k],
        }

    def query(self, query: str) -> str:
        """End-to-end Graph RAG query."""
        retrieval = self.retrieve(query)
        graph_str = json.dumps(retrieval["graph_context"], indent=2)
        text_str = "\n".join(c["text"] for c in retrieval["text_context"])

        prompt = (
            "Answer the question using the provided graph and text context.\n\n"
            f"Graph context:\n{graph_str}\n\n"
            f"Text context:\n{text_str}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        # Simulated response
        return (
            f"Based on the knowledge graph and text context, I found that "
            f"the entities in your query have the following relationships: "
            f"{retrieval['graph_context']}. "
            f"The relevant text mentions: {text_str[:100]}..."
        )


# ---------------------------------------------------------------------------
# Example: Knowledge graph construction + Graph RAG
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 06: Graph RAG & Knowledge Graphs")
    print("=" * 60)

    # 1. Build a knowledge graph
    print("\n--- Building Knowledge Graph ---")
    kg = KnowledgeGraph()
    kg.add_triple("Paris", "is_capital_of", "France")
    kg.add_triple("France", "located_in", "Europe")
    kg.add_triple("Louvre", "located_in", "Paris")
    kg.add_triple("Mona Lisa", "located_in", "Louvre")
    kg.add_triple("Leonardo da Vinci", "painted", "Mona Lisa")
    kg.add_triple("Leonardo da Vinci", "born_in", "Vinci")
    kg.add_triple("Vinci", "located_in", "Italy")

    print(f"Nodes: {len(kg.nodes)}, Triples: {len(kg.triples)}")

    # 2. Query the graph
    print("\n--- Graph Query ---")
    capital_of = kg.query(predicate="is_capital_of")
    print(f"Capitals: {[(t.subject, t.object) for t in capital_of]}")

    # 3. BFS traversal
    print("\n--- BFS Traversal from 'Paris' ---")
    paths = kg.traverse_bfs("Paris", max_depth=2)
    for p in paths:
        print(f"  Path: {' '.join(p)}")

    # 4. Entity extraction
    print("\n--- Entity Extraction ---")
    extractor = EntityExtractor()
    text = "Alice works for Acme Corp. Acme Corp is located in New York. Bob is the CEO of Acme Corp."
    triples = extractor.extract_triples(text)
    for t in triples:
        print(f"  ({t['subject']}) --[{t['predicate']}]--> ({t['object']})")

    # 5. Graph RAG end-to-end
    print("\n--- Graph RAG Pipeline ---")
    graph_rag = GraphRAG()
    graph_rag.index_document(
        "Apple is a technology company. Tim Cook is the CEO of Apple. "
        "Apple is located in Cupertino. Steve Jobs founded Apple."
    )
    graph_rag.index_document(
        "Microsoft is a technology company. Satya Nadella is the CEO of Microsoft. "
        "Microsoft is located in Redmond. Bill Gates founded Microsoft."
    )

    result = graph_rag.query("Who is the CEO of Apple?")
    print(f"Query: Who is the CEO of Apple?")
    print(f"Answer: {result}")

    # 6. Graph visualization output
    print("\n--- Graph Summary ---")
    print(json.dumps(kg.to_dict(), indent=2))