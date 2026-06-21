"""
vector_store.py — FAISS-backed vector store manager.

Handles:
  - Creating a FAISS index from chunked documents
  - Persisting / loading indexes to disk
  - Similarity search for retrieval-augmented generation
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, RETRIEVER_K, VECTOR_DB_DIR
from embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages FAISS vector stores for resume and JD content.

    Usage:
        manager = VectorStoreManager(embedding_service)
        manager.create_store(text, metadata={"source": "resume"})
        results = manager.similarity_search("Python developer experience")
    """

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self._embeddings = embedding_service.langchain_embeddings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._store: Optional[Any] = None
        logger.info(
            "VectorStoreManager ready (chunk_size=%d, overlap=%d)",
            CHUNK_SIZE,
            CHUNK_OVERLAP,
        )

    # ------------------------------------------------------------------
    # Store Creation
    # ------------------------------------------------------------------

    def create_store(
        self,
        text: str,
        metadata: Optional[dict] = None,
        store_name: str = "session",
    ) -> None:
        """
        Create a FAISS index from raw text.

        Args:
            text:       Full text to index (resume + JD combined, or individual).
            metadata:   Optional metadata dict applied to all chunks.
            store_name: Logical name for persistence (used in filename).
        """
        from langchain_community.vectorstores import FAISS  # noqa: PLC0415

        docs = self._text_to_documents(text, metadata or {})
        if not docs:
            raise ValueError("No documents to index. Check if text is non-empty.")

        logger.info("Creating FAISS index from %d chunks…", len(docs))
        self._store = FAISS.from_documents(docs, self._embeddings)
        logger.info("FAISS index created. Total vectors: %d", self._store.index.ntotal)

    def create_store_from_documents(self, documents: list[Document]) -> None:
        """Create a FAISS index from pre-built LangChain Document objects."""
        from langchain_community.vectorstores import FAISS  # noqa: PLC0415

        if not documents:
            raise ValueError("Document list is empty.")

        self._store = FAISS.from_documents(documents, self._embeddings)
        logger.info("FAISS index created from %d documents.", len(documents))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, name: str = "session") -> Path:
        """
        Save the FAISS index to disk.

        Returns:
            Path to the saved index directory.
        """
        if self._store is None:
            raise RuntimeError("No vector store to save. Call create_store() first.")

        save_path = VECTOR_DB_DIR / name
        save_path.mkdir(parents=True, exist_ok=True)
        self._store.save_local(str(save_path))
        logger.info("FAISS index saved to %s", save_path)
        return save_path

    def load(self, name: str = "session") -> bool:
        """
        Load a persisted FAISS index from disk.

        Returns:
            True if loaded successfully, False if not found.
        """
        from langchain_community.vectorstores import FAISS  # noqa: PLC0415

        load_path = VECTOR_DB_DIR / name
        if not load_path.exists():
            logger.warning("No saved index found at %s", load_path)
            return False

        self._store = FAISS.load_local(
            str(load_path),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded from %s (%d vectors)", load_path, self._store.index.ntotal)
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def similarity_search(self, query: str, k: int = RETRIEVER_K) -> list[Document]:
        """
        Retrieve the most relevant document chunks for a query.

        Args:
            query: Search query string.
            k:     Number of chunks to return.

        Returns:
            List of LangChain Document objects.
        """
        if self._store is None:
            raise RuntimeError("Vector store not initialized. Call create_store() first.")

        logger.debug("Similarity search: '%s…' (k=%d)", query[:50], k)
        results = self._store.similarity_search(query, k=k)
        logger.debug("Retrieved %d chunks", len(results))
        return results

    def as_retriever(self, k: int = RETRIEVER_K) -> Any:
        """Return a LangChain retriever interface for use in chains."""
        if self._store is None:
            raise RuntimeError("Vector store not initialized.")
        return self._store.as_retriever(search_kwargs={"k": k})

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _text_to_documents(
        self, text: str, metadata: dict
    ) -> list[Document]:
        """Split text into chunks and wrap in LangChain Documents."""
        chunks = self._splitter.split_text(text)
        docs = [
            Document(page_content=chunk, metadata={"chunk": i, **metadata})
            for i, chunk in enumerate(chunks)
        ]
        logger.debug("Split text into %d chunks", len(docs))
        return docs

    def add_texts(self, texts: list[str], metadata: Optional[dict] = None) -> None:
        """Merge additional texts into the existing store."""
        from langchain_community.vectorstores import FAISS  # noqa: PLC0415

        docs = []
        for text in texts:
            docs.extend(self._text_to_documents(text, metadata or {}))

        if self._store is None:
            self._store = FAISS.from_documents(docs, self._embeddings)
        else:
            self._store.add_documents(docs)
        logger.info("Added %d new chunks to existing store.", len(docs))

    @property
    def is_ready(self) -> bool:
        """True if a vector store has been created or loaded."""
        return self._store is not None

    @property
    def vector_count(self) -> int:
        """Number of vectors in the current store."""
        if self._store is None:
            return 0
        return self._store.index.ntotal
