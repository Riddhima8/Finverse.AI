"""
FINVERSE AI – BM25 Keyword Retriever
Keyword-based search using rank_bm25 for hybrid retrieval.
"""
import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from loguru import logger


class BM25Retriever:
    """BM25 keyword search over ingested documents."""

    def __init__(self):
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r"[^\w\s]", " ", text.lower())
        return [t for t in text.split() if len(t) > 1]

    def add_documents(self, documents: List[Dict[str, Any]]):
        """Index new documents in BM25."""
        for doc in documents:
            content = doc.get("content", "")
            if not content:
                continue
            self.documents.append(doc)
            self.tokenized_corpus.append(self._tokenize(content))
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        """Add a single text snippet."""
        self.add_documents([{"content": text, "metadata": metadata or {}}])

    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search documents using BM25 (with overlap fallback for small corpora)."""
        if not self.bm25 or not self.documents:
            return []
        try:
            tokens = self._tokenize(query)
            if not tokens:
                return []
            q_set = set(tokens)
            scores = self.bm25.get_scores(tokens)

            # Combine BM25 score with token-overlap tiebreaker (handles 1-2 doc IDF=0 edge case)
            combined = []
            for idx in range(len(self.documents)):
                overlap = len(q_set & set(self.tokenized_corpus[idx]))
                if scores[idx] > 0 or overlap > 0:
                    eff_score = float(scores[idx]) if scores[idx] > 0 else round(overlap / len(q_set), 4)
                    combined.append((idx, eff_score))

            combined.sort(key=lambda x: x[1], reverse=True)
            results = []
            for idx, eff_score in combined[:n_results]:
                item = dict(self.documents[idx])
                item["bm25_score"] = round(eff_score, 4)
                item["retriever"] = "bm25_search"
                results.append(item)
            return results
        except Exception as e:
            logger.error(f"BM25 search error: {e}")
            return []

    def count(self) -> int:
        return len(self.documents)


_bm25_retriever: Optional[BM25Retriever] = None


def get_bm25_retriever() -> BM25Retriever:
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever()
    return _bm25_retriever
