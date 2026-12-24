"""
FINVERSE AI – Cross-Encoder Reranker
Reranks candidate documents with CrossEncoder (lazy-loaded) and lexical fallback.
"""
import re
from typing import List, Dict, Any, Optional
from loguru import logger


class CrossEncoderReranker:
    """Reranks merged vector + BM25 results."""

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, lazy: bool = True):
        self.model = None
        self._failed = False
        if not lazy:
            self._load_model()

    def _load_model(self):
        if self.model is not None or self._failed:
            return
        try:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.MODEL_NAME)
            logger.info(f"Loaded CrossEncoder reranker: {self.MODEL_NAME}")
        except Exception as e:
            logger.warning(f"CrossEncoder unavailable ({e}); using lexical overlap scoring.")
            self._failed = True

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        use_cross_encoder: bool = False,
    ) -> List[Dict[str, Any]]:
        """Rerank documents by relevance to query."""
        if not documents:
            return []

        if use_cross_encoder:
            self._load_model()

        if self.model is not None:
            try:
                pairs = [(query, doc["content"][:512]) for doc in documents]
                scores = self.model.predict(pairs)
                ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
                return [
                    {**doc, "rerank_score": round(float(score), 4)}
                    for doc, score in ranked[:top_k]
                ]
            except Exception as e:
                logger.warning(f"CrossEncoder predict failed: {e}")

        # Fast lexical + retrieval-score fallback
        q_tokens = set(re.findall(r"\w+", query.lower()))
        scored = []
        for doc in documents:
            d_tokens = set(re.findall(r"\w+", doc.get("content", "").lower()))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            base = float(doc.get("score", doc.get("bm25_score", 0.0)))
            combined = round(0.6 * overlap + 0.4 * min(1.0, base), 4)
            scored.append({**doc, "rerank_score": combined})
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]


_reranker: Optional[CrossEncoderReranker] = None


def get_reranker() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker(lazy=True)
    return _reranker
