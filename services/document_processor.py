"""Document ingestion, validation, extraction, chunking, and vector indexing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb

from config.settings import AppConfig
from database.db import DatabaseManager
from services.embedding_service import EmbeddingService


@dataclass
class ExtractedPage:
    """Represents cleaned text extracted from a single document page or section."""

    page_number: int
    text: str


@dataclass
class DocumentChunk:
    """Represents a chunk ready for embedding and vector indexing."""

    chunk_id: str
    document_id: int
    filename: str
    file_hash: str
    page_number: int
    chunk_index: int
    text: str
    token_estimate: int


@dataclass
class IngestionResult:
    """Outcome of a document ingestion or reprocessing attempt."""

    success: bool
    message: str
    document_id: Optional[int] = None
    filename: str = ""
    page_count: int = 0
    chunk_count: int = 0
    is_duplicate: bool = False


class PublicDemoPermissionError(PermissionError):
    """Raised when a mutating document operation is blocked in Public Demo Mode."""


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters from an uploaded filename."""
    base = Path(filename or "document.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_document.txt"


def compute_sha256(data: bytes) -> str:
    """Return hexadecimal SHA-256 hash of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def clean_text(raw_text: str) -> str:
    """Normalise whitespace and strip control characters while preserving paragraphs."""
    if not raw_text:
        return ""
    # Remove null bytes and non-printable control chars except newline & tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw_text)
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces/tabs within lines
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def estimate_tokens(text: str) -> int:
    """Estimate token count for chunking (~1.33 tokens per whitespace-delimited word)."""
    words = len(text.split())
    return max(1, int(round(words * 1.33))) if words else 0


class DocumentProcessor:
    """Handles validation, extraction, chunking, ChromaDB storage, and deletion."""

    def __init__(
        self,
        config: AppConfig,
        db: DatabaseManager,
        embedding_service: EmbeddingService,
        chroma_client: Optional[object] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.embedding_service = embedding_service
        self._chroma_client = (
            chroma_client
            if chroma_client is not None
            else chromadb.PersistentClient(path=str(self.config.chroma_dir))
        )

    def get_collection(self):
        """Return or create the ChromaDB collection configured with cosine distance."""
        return self._chroma_client.get_or_create_collection(
            name=self.config.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def validate_upload(self, filename: str, raw_bytes: bytes) -> Tuple[bool, str, str]:
        """Validate filename extension, emptiness, and file size."""
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower().lstrip(".")
        if ext not in self.config.supported_file_types:
            allowed = ", ".join(f".{t}" for t in self.config.supported_file_types)
            return False, f"Unsupported file type '.{ext}'. Allowed formats: {allowed}.", ext

        if not raw_bytes or len(raw_bytes) == 0:
            return False, "Uploaded file is empty.", ext

        if len(raw_bytes) > self.config.max_file_size_bytes:
            return (
                False,
                f"File exceeds maximum allowed size of {self.config.max_file_size_mb} MB.",
                ext,
            )

        return True, "Valid", ext

    def extract_pages(self, file_path: Path, file_type: str) -> List[ExtractedPage]:
        """Extract cleaned text per page from PDF, DOCX, TXT, or MD files."""
        ext = file_type.lower().lstrip(".")
        if ext == "pdf":
            return self._extract_pdf(file_path)
        if ext == "docx":
            return self._extract_docx(file_path)
        if ext in ("txt", "md"):
            return self._extract_text_file(file_path)
        raise ValueError(f"Unsupported file type: {file_type}")

    @staticmethod
    def _extract_pdf(file_path: Path) -> List[ExtractedPage]:
        import pymupdf

        pages: List[ExtractedPage] = []
        with pymupdf.open(str(file_path)) as doc:
            for idx, page in enumerate(doc, start=1):
                cleaned = clean_text(page.get_text("text"))
                if cleaned:
                    pages.append(ExtractedPage(page_number=idx, text=cleaned))
        return pages

    @staticmethod
    def _extract_docx(file_path: Path) -> List[ExtractedPage]:
        from docx import Document as DocxDocument

        doc = DocxDocument(str(file_path))
        blocks: List[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if txt:
                blocks.append(txt)
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))

        combined = clean_text("\n\n".join(blocks))
        if not combined:
            return []

        # Group into ~650-word logical pages so DOCX citations stay meaningful
        words = combined.split()
        page_word_limit = 650
        pages: List[ExtractedPage] = []
        for i in range(0, len(words), page_word_limit):
            segment = " ".join(words[i : i + page_word_limit]).strip()
            if segment:
                pages.append(ExtractedPage(page_number=(i // page_word_limit) + 1, text=segment))
        return pages

    @staticmethod
    def _extract_text_file(file_path: Path) -> List[ExtractedPage]:
        raw_bytes = file_path.read_bytes()
        text = ""
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        cleaned = clean_text(text)
        if not cleaned:
            return []
        words = cleaned.split()
        page_word_limit = 650
        pages: List[ExtractedPage] = []
        for i in range(0, len(words), page_word_limit):
            segment = " ".join(words[i : i + page_word_limit]).strip()
            if segment:
                pages.append(ExtractedPage(page_number=(i // page_word_limit) + 1, text=segment))
        return pages

    def chunk_pages(
        self,
        pages: List[ExtractedPage],
        document_id: int,
        filename: str,
        file_hash: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[DocumentChunk]:
        """Split extracted pages into overlapping token-bounded chunks preserving page metadata."""
        target_tokens = max(100, int(chunk_size or self.config.chunk_size))
        overlap_tokens = max(0, min(int(chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap), target_tokens // 2))

        # Convert approximate token targets to word targets (1 word ≈ 1.33 tokens)
        max_words = max(50, int(target_tokens / 1.33))
        overlap_words = max(0, int(overlap_tokens / 1.33))

        chunks: List[DocumentChunk] = []
        global_chunk_idx = 0

        for page in pages:
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
            # Flatten into word-preserving blocks, splitting oversized paragraphs safely
            units: List[str] = []
            for para in paragraphs:
                p_words = para.split()
                if len(p_words) <= max_words:
                    units.append(para)
                else:
                    step = max(1, max_words - overlap_words)
                    for start in range(0, len(p_words), step):
                        units.append(" ".join(p_words[start : start + max_words]))

            current_words: List[str] = []
            for unit in units:
                unit_words = unit.split()
                if current_words and len(current_words) + len(unit_words) > max_words:
                    chunk_text = " ".join(current_words).strip()
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"doc_{document_id}_p{page.page_number}_c{global_chunk_idx}",
                            document_id=document_id,
                            filename=filename,
                            file_hash=file_hash,
                            page_number=page.page_number,
                            chunk_index=global_chunk_idx,
                            text=chunk_text,
                            token_estimate=estimate_tokens(chunk_text),
                        )
                    )
                    global_chunk_idx += 1
                    overlap_slice = current_words[-overlap_words:] if overlap_words > 0 else []
                    current_words = list(overlap_slice) + unit_words
                else:
                    current_words.extend(unit_words)

            if current_words:
                chunk_text = " ".join(current_words).strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"doc_{document_id}_p{page.page_number}_c{global_chunk_idx}",
                        document_id=document_id,
                        filename=filename,
                        file_hash=file_hash,
                        page_number=page.page_number,
                        chunk_index=global_chunk_idx,
                        text=chunk_text,
                        token_estimate=estimate_tokens(chunk_text),
                    )
                )
                global_chunk_idx += 1

        return chunks

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        is_sample: bool = False,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        _allow_sample_bootstrap: bool = False,
    ) -> IngestionResult:
        """Validate, deduplicate, save, extract, chunk, embed, and index a document."""
        if not self.config.can_upload_documents() and not (is_sample and _allow_sample_bootstrap):
            raise PublicDemoPermissionError(
                "Document uploads are disabled in Public Demo Mode."
            )
        safe_name = sanitize_filename(filename)
        is_valid, validation_msg, ext = self.validate_upload(safe_name, raw_bytes)
        if not is_valid:
            return IngestionResult(success=False, message=validation_msg, filename=safe_name)

        file_hash = compute_sha256(raw_bytes)
        existing = self.db.get_document_by_hash(file_hash)
        if existing:
            return IngestionResult(
                success=False,
                message=(
                    f"Duplicate file detected: '{safe_name}' matches already ingested "
                    f"document '{existing['filename']}' (ID {existing['id']})."
                ),
                document_id=int(existing["id"]),
                filename=safe_name,
                page_count=int(existing["page_count"]),
                chunk_count=int(existing["chunk_count"]),
                is_duplicate=True,
            )

        storage_filename = f"{file_hash[:12]}_{safe_name}"
        storage_path = self.config.uploads_dir / storage_filename
        storage_path.write_bytes(raw_bytes)

        doc_id = self.db.insert_document(
            filename=safe_name,
            file_hash=file_hash,
            file_type=ext,
            file_size_bytes=len(raw_bytes),
            page_count=0,
            chunk_count=0,
            status="processing",
            is_sample=is_sample,
            storage_path=str(storage_path),
        )

        try:
            pages = self.extract_pages(storage_path, ext)
            if not pages:
                raise ValueError("No readable text could be extracted from the document.")

            chunks = self.chunk_pages(
                pages=pages,
                document_id=doc_id,
                filename=safe_name,
                file_hash=file_hash,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not chunks:
                raise ValueError("Document produced zero indexable text chunks.")

            self._index_chunks(chunks, is_sample=is_sample)
            page_count = max(p.page_number for p in pages)
            self.db.update_document_status(
                doc_id=doc_id,
                page_count=page_count,
                chunk_count=len(chunks),
                status="processed",
                error_message=None,
            )
            return IngestionResult(
                success=True,
                message=f"Ingested '{safe_name}' ({page_count} pages, {len(chunks)} chunks).",
                document_id=doc_id,
                filename=safe_name,
                page_count=page_count,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            err_msg = str(exc)[:400]
            self.db.update_document_status(
                doc_id=doc_id,
                page_count=0,
                chunk_count=0,
                status="error",
                error_message=err_msg,
            )
            return IngestionResult(
                success=False,
                message=f"Processing failed for '{safe_name}': {err_msg}",
                document_id=doc_id,
                filename=safe_name,
            )

    def _index_chunks(self, chunks: List[DocumentChunk], is_sample: bool = False) -> None:
        collection = self.get_collection()
        texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(texts)

        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "filename": c.filename,
                "file_hash": c.file_hash,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "token_estimate": c.token_estimate,
                "is_sample": bool(is_sample),
            }
            for c in chunks
        ]
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def delete_document(self, doc_id: int) -> Tuple[bool, str]:
        """Remove document vectors from ChromaDB, local file, and SQLite metadata."""
        if not self.config.can_delete_documents():
            raise PublicDemoPermissionError(
                "Document deletion is disabled in Public Demo Mode."
            )
        doc = self.db.get_document_by_id(doc_id)
        if not doc:
            return False, f"Document ID {doc_id} not found."

        try:
            collection = self.get_collection()
            collection.delete(where={"document_id": int(doc_id)})
        except Exception as exc:
            return False, f"Failed to delete vector embeddings: {exc}"

        storage_path_str = doc.get("storage_path")
        if storage_path_str:
            p = Path(storage_path_str).resolve()
            uploads_root = self.config.uploads_dir.resolve()
            # Ensure path stays inside uploads_dir before unlinking
            if uploads_root in p.parents and p.exists():
                p.unlink(missing_ok=True)

        self.db.delete_document(doc_id)
        return True, f"Deleted '{doc['filename']}' and its associated vector embeddings."

    def reprocess_document(
        self,
        doc_id: int,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> IngestionResult:
        """Re-extract, re-chunk, and re-index an existing document."""
        if not self.config.can_upload_documents():
            raise PublicDemoPermissionError(
                "Document reprocessing is disabled in Public Demo Mode."
            )
        doc = self.db.get_document_by_id(doc_id)
        if not doc:
            return IngestionResult(success=False, message=f"Document ID {doc_id} not found.")

        storage_path_str = doc.get("storage_path")
        if not storage_path_str or not Path(storage_path_str).exists():
            return IngestionResult(
                success=False,
                message=f"Source file for '{doc['filename']}' is missing on disk.",
                document_id=doc_id,
                filename=doc["filename"],
            )

        try:
            collection = self.get_collection()
            collection.delete(where={"document_id": int(doc_id)})
        except Exception:
            pass

        try:
            pages = self.extract_pages(Path(storage_path_str), doc["file_type"])
            if not pages:
                raise ValueError("No readable text extracted during reprocessing.")
            chunks = self.chunk_pages(
                pages=pages,
                document_id=doc_id,
                filename=doc["filename"],
                file_hash=doc["file_hash"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            self._index_chunks(chunks, is_sample=bool(doc.get("is_sample")))
            page_count = max(p.page_number for p in pages)
            self.db.update_document_status(
                doc_id=doc_id,
                page_count=page_count,
                chunk_count=len(chunks),
                status="processed",
                error_message=None,
            )
            return IngestionResult(
                success=True,
                message=f"Reprocessed '{doc['filename']}' ({page_count} pages, {len(chunks)} chunks).",
                document_id=doc_id,
                filename=doc["filename"],
                page_count=page_count,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            err_msg = str(exc)[:400]
            self.db.update_document_status(
                doc_id=doc_id,
                page_count=0,
                chunk_count=0,
                status="error",
                error_message=err_msg,
            )
            return IngestionResult(
                success=False,
                message=f"Reprocessing failed for '{doc['filename']}': {err_msg}",
                document_id=doc_id,
                filename=doc["filename"],
            )

    def ensure_sample_knowledge_base(self) -> List[IngestionResult]:
        """Idempotently load the three synthetic sample PDFs without duplicating records/vectors."""
        from scripts.generate_sample_pdfs import generate_all_sample_pdfs

        expected_names = (
            "sample_academic_policy.pdf",
            "sample_assessment_guidelines.pdf",
            "sample_student_support_faq.pdf",
        )
        # Skip disk reads & SHA-256 hashing when all sample documents are already indexed
        existing_samples = {
            d["filename"]: d
            for d in self.db.list_documents()
            if d.get("is_sample") and d.get("status") == "processed"
        }
        if (
            all(name in existing_samples for name in expected_names)
            and self.get_collection().count() > 0
        ):
            return [
                IngestionResult(
                    success=False,
                    message=f"Sample document '{name}' is already indexed (ID {existing_samples[name]['id']}).",
                    document_id=int(existing_samples[name]["id"]),
                    filename=name,
                    page_count=int(existing_samples[name]["page_count"]),
                    chunk_count=int(existing_samples[name]["chunk_count"]),
                    is_duplicate=True,
                )
                for name in expected_names
            ]

        sample_dir = self.config.sample_data_dir
        sample_paths = [sample_dir / name for name in expected_names]
        if not all(p.exists() for p in sample_paths):
            sample_paths = generate_all_sample_pdfs(sample_dir)

        results: List[IngestionResult] = []
        for path in sample_paths:
            raw = path.read_bytes()
            res = self.ingest_bytes(
                filename=path.name,
                raw_bytes=raw,
                is_sample=True,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                _allow_sample_bootstrap=True,
            )
            results.append(res)
        return results
