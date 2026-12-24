"""
FINVERSE AI – Vector Store Module
ChromaDB vector store with lazy-loaded embeddings and safe TF-IDF fallback.
"""
from typing import List, Dict, Any, Optional
import uuid
import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import settings


class VectorStore:
    """Semantic vector store backed by ChromaDB + SentenceTransformer (with TF-IDF fallback)."""

    def __init__(self, collection_name: str = "finverse_docs"):
        self.collection_name = collection_name
        self._encoder = None
        self._client = None
        self._collection = None
        self._use_fallback = False
        self._fallback_docs: List[Dict[str, Any]] = []
        self._init_backend()

    def _init_backend(self):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=settings.chroma_db_path,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            logger.warning(f"ChromaDB unavailable ({e}); using in-memory TF-IDF fallback.")
            self._use_fallback = True

    def _get_encoder(self):
        if self._encoder is None and not self._use_fallback:
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(settings.embedding_model)
            except Exception as e:
                logger.warning(f"SentenceTransformer load failed ({e}); switching to TF-IDF fallback.")
                self._use_fallback = True
        return self._encoder

    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add document chunks to the vector store."""
        if not documents:
            return []

        ids = [doc.get("id", str(uuid.uuid4())) for doc in documents]
        if self._use_fallback:
            for doc, doc_id in zip(documents, ids):
                self._fallback_docs.append({
                    "id": doc_id,
                    "content": doc["content"],
                    "metadata": doc.get("metadata", {}),
                })
            return ids

        encoder = self._get_encoder()
        if encoder is None:
            return self.add_documents(documents)  # re-runs with _use_fallback=True

        texts = [doc["content"] for doc in documents]
        metadatas = [
            {k: str(v) for k, v in doc.get("metadata", {}).items()}
            for doc in documents
        ]
        embeddings = encoder.encode(texts, show_progress_bar=False).tolist()
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return ids

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Add a single text snippet."""
        ids = self.add_documents([{"content": text, "metadata": metadata or {}}])
        return ids[0] if ids else ""

    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Semantic search returning scored chunks."""
        if self._use_fallback:
            return self._fallback_search(query, n_results)

        total = self._collection.count()
        if total == 0:
            return []

        encoder = self._get_encoder()
        if encoder is None:
            return self._fallback_search(query, n_results)

        try:
            q_emb = encoder.encode([query], show_progress_bar=False).tolist()
            results = self._collection.query(
                query_embeddings=q_emb,
                n_results=min(n_results, total),
                include=["documents", "metadatas", "distances"],
            )
            docs = []
            for i in range(len(results["documents"][0])):
                docs.append({
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": round(float(1.0 - results["distances"][0][i]), 4),
                    "retriever": "vector_search",
                })
            return docs
        except Exception as e:
            logger.warning(f"Vector query failed ({e}); using fallback.")
            return self._fallback_search(query, n_results)

    def _fallback_search(self, query: str, n_results: int) -> List[Dict[str, Any]]:
        if not self._fallback_docs:
            return []
        corpus = [d["content"] for d in self._fallback_docs]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus + [query])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        top_idx = np.argsort(sims)[::-1][:n_results]
        results = []
        for idx in top_idx:
            if sims[idx] > 0:
                doc = dict(self._fallback_docs[idx])
                doc["score"] = round(float(sims[idx]), 4)
                doc["retriever"] = "tfidf_vector_fallback"
                results.append(doc)
        return results

    def count(self) -> int:
        if self._use_fallback:
            return len(self._fallback_docs)
        return self._collection.count()


_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
