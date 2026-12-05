"""
embedding_service.py — Gemini embedding service with caching and retry logic.

Wraps langchain_google_genai.GoogleGenerativeAIEmbeddings to provide:
  - Consistent interface for embed_documents / embed_query
  - Automatic retry on transient API errors
  - Simple in-memory LRU cache for query embeddings
"""
from __future__ import annotations

import functools
import logging
from typing import Any

from config import EMBEDDING_MODEL, GOOGLE_API_KEY
from utils import with_retry

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Thin wrapper around GoogleGenerativeAIEmbeddings with retry and caching.

    Usage:
        svc = EmbeddingService()
        vectors = svc.embed_documents(["text chunk 1", "text chunk 2"])
        query_vec = svc.embed_query("find me something about Python")
    """

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        api_key: str = GOOGLE_API_KEY,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. "
                "Add it to .env (local) or .streamlit/secrets.toml (cloud)."
            )

        from langchain_google_genai import GoogleGenerativeAIEmbeddings  # noqa: PLC0415

        self._model = model
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
        )
        logger.info("EmbeddingService initialized with model: %s", model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @with_retry(max_attempts=3, delay=2.0)
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of text documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        if not texts:
            return []
        logger.debug("Embedding %d document chunks…", len(texts))
        vectors = self._embeddings.embed_documents(texts)
        logger.debug("Embedding complete. Vector dim: %d", len(vectors[0]) if vectors else 0)
        return vectors

    @with_retry(max_attempts=3, delay=2.0)
    def _embed_query_uncached(self, text: str) -> list[float]:
        """Call underlying embed_query with retry on transient errors."""
        return self._embeddings.embed_query(text)

    @functools.lru_cache(maxsize=256)
    def embed_query(self, text: str) -> list[float]:
        """
        Generate embedding for a single query string.
        Results are cached in memory for the session lifetime.

        Args:
            text: Query string.

        Returns:
            Embedding vector.
        """
        if not text or not text.strip():
            raise ValueError("Query text for embedding cannot be empty.")
        logger.debug("Embedding query: %s…", text[:60])
        return self._embed_query_uncached(text)

    @property
    def langchain_embeddings(self) -> Any:
        """
        Return the underlying LangChain embeddings object.
        Required by FAISS and other LangChain vector stores.
        """
        return self._embeddings

    @property
    def model_name(self) -> str:
        return self._model
