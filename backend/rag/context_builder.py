"""
FINVERSE AI – Context Builder
Combines Vector Search, BM25 Keyword Search, Reranker, and Knowledge Graph.
"""
from typing import List, Dict, Any, Optional
from rag.vector_store import get_vector_store
from rag.bm25_retriever import get_bm25_retriever
from rag.reranker import get_reranker
from rag.knowledge_graph import get_knowledge_graph


class ContextBuilder:
    """Builds unified RAG + Knowledge Graph context for specialized agents."""

    def add_documents(self, docs: List[Dict[str, Any]]):
        """Ingest document chunks into both Vector Store and BM25 index."""
        if not docs:
            return
        get_vector_store().add_documents(docs)
        get_bm25_retriever().add_documents(docs)

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        """Ingest a single text block into both stores."""
        self.add_documents([{"content": text, "metadata": metadata or {}}])

    def build_context(
        self,
        query: str,
        entities: Optional[List[str]] = None,
        top_k: int = 5,
        max_chars: int = 4000,
    ) -> Dict[str, Any]:
        """Run hybrid retrieval (Vector + BM25 + Rerank) and KG lookup."""
        vs = get_vector_store()
        bm25 = get_bm25_retriever()
        reranker = get_reranker()
        kg = get_knowledge_graph()

        vec_docs = vs.search(query, n_results=top_k * 2) if vs.count() > 0 else []
        bm25_docs = bm25.search(query, n_results=top_k * 2) if bm25.count() > 0 else []

        # Deduplicate
        seen = set()
        merged = []
        for doc in vec_docs + bm25_docs:
            key = doc.get("content", "")[:120]
            if key and key not in seen:
                seen.add(key)
                merged.append(doc)

        reranked = reranker.rerank(query, merged, top_k=top_k)
        kg_text = kg.get_context_for_entities(entities or [])
        kg_subgraph = kg.get_subgraph(entities or [])

        parts = []
        if kg_text:
            parts.append(f"### Knowledge Graph Relationships\n{kg_text}")
        if reranked:
            doc_lines = []
            for idx, d in enumerate(reranked, 1):
                src = d.get("metadata", {}).get("source", "Document")
                doc_lines.append(f"[{idx}] ({src}) {d['content'][:600]}")
            parts.append("### Retrieved Evidence\n" + "\n\n".join(doc_lines))

        return {
            "context": "\n\n".join(parts)[:max_chars],
            "documents": reranked,
            "kg_text": kg_text,
            "kg_subgraph": kg_subgraph,
            "stats": {
                "vector_hits": len(vec_docs),
                "bm25_hits": len(bm25_docs),
                "reranked_count": len(reranked),
                "kg_nodes": len(kg_subgraph.get("nodes", [])),
            },
        }


_context_builder: Optional[ContextBuilder] = None


def get_context_builder() -> ContextBuilder:
    global _context_builder
    if _context_builder is None:
        _context_builder = ContextBuilder()
    return _context_builder
