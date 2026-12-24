"""
FINVERSE AI – Document Loader Module
Loads and chunks user-uploaded documents (PDF, TXT, MD, CSV, DOCX).
"""
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger


class DocumentLoaderService:
    """Extracts text and chunks uploaded documents for RAG ingestion."""

    CHUNK_WORDS = 250
    CHUNK_OVERLAP = 40

    def load_document(self, file_path: str) -> Dict[str, Any]:
        """Load a document and return extracted text + metadata."""
        path = Path(file_path)
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                return self._load_pdf(path)
            if ext in {".txt", ".md"}:
                return self._load_text(path)
            if ext == ".csv":
                return self._load_csv(path)
            if ext in {".docx", ".doc"}:
                return self._load_docx(path)
            return {"error": f"Unsupported file type: {ext}", "content": ""}
        except Exception as e:
            logger.error(f"Document loading failed for {file_path}: {e}")
            return {"error": str(e), "content": ""}

    def _load_pdf(self, path: Path) -> Dict[str, Any]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {idx + 1}] {text}")
        return {
            "file_name": path.name,
            "file_type": "pdf",
            "num_pages": len(reader.pages),
            "content": "\n\n".join(pages),
            "metadata": {"source": f"Upload: {path.name}", "file_type": "pdf"},
        }

    def _load_text(self, path: Path) -> Dict[str, Any]:
        content = path.read_text(encoding="utf-8", errors="ignore")
        return {
            "file_name": path.name,
            "file_type": "text",
            "content": content,
            "metadata": {"source": f"Upload: {path.name}", "file_type": "text"},
        }

    def _load_csv(self, path: Path) -> Dict[str, Any]:
        import pandas as pd

        df = pd.read_csv(path)
        summary = (
            f"CSV File: {path.name} ({len(df)} rows, {len(df.columns)} columns)\n"
            f"Columns: {', '.join(df.columns.astype(str))}\n\n"
            f"Numeric Summary:\n{df.describe(include='all').iloc[:6].to_string()}\n\n"
            f"Sample Rows:\n{df.head(10).to_string()}"
        )
        return {
            "file_name": path.name,
            "file_type": "csv",
            "rows": len(df),
            "columns": df.columns.astype(str).tolist(),
            "content": summary,
            "metadata": {"source": f"Upload: {path.name}", "file_type": "csv"},
        }

    def _load_docx(self, path: Path) -> Dict[str, Any]:
        from docx import Document

        doc = Document(str(path))
        content = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        return {
            "file_name": path.name,
            "file_type": "docx",
            "content": content,
            "metadata": {"source": f"Upload: {path.name}", "file_type": "docx"},
        }

    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Split text into overlapping word chunks."""
        words = text.split()
        if not words:
            return []
        step = max(1, self.CHUNK_WORDS - self.CHUNK_OVERLAP)
        chunks = []
        for i in range(0, len(words), step):
            chunk_str = " ".join(words[i : i + self.CHUNK_WORDS])
            meta = dict(metadata or {})
            meta["chunk_index"] = len(chunks)
            chunks.append({"content": chunk_str, "metadata": meta})
        return chunks


document_loader = DocumentLoaderService()
