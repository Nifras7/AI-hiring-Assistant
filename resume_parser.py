"""
resume_parser.py — Resume document parsing for PDF and DOCX files.

Hierarchy:
  PDF  → pdfplumber (primary, handles complex layouts)
       → PyPDF2 (fallback)
  DOCX → python-docx

Returns raw extracted text which is then passed to the LLM extraction chain.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)


class ResumeParser:
    """
    Parses resume files (PDF / DOCX) and returns the full extracted text.

    Usage:
        parser = ResumeParser()
        text = parser.extract_text(file_bytes, filename="resume.pdf")
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_text(self, file_bytes: bytes, filename: str) -> str:
        """
        Dispatch to the appropriate parser based on file extension.

        Args:
            file_bytes: Raw bytes of the uploaded file.
            filename:   Original filename (used to detect extension).

        Returns:
            Extracted text string (cleaned).

        Raises:
            ValueError: If the file type is not supported.
            RuntimeError: If parsing fails completely.
        """
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")

        ext = Path(filename).suffix.lstrip(".").lower()
        logger.info("Parsing resume: %s (type=%s, size=%d bytes)", filename, ext, len(file_bytes))

        if ext == "pdf":
            return self._parse_pdf(file_bytes)
        elif ext == "docx":
            return self._parse_docx(file_bytes)
        elif ext == "txt":
            return self._parse_txt(file_bytes)
        else:
            raise ValueError(f"Unsupported file type: '.{ext}'. Supported: pdf, docx, txt")

    # ------------------------------------------------------------------
    # PDF Parsing
    # ------------------------------------------------------------------

    def _parse_pdf(self, file_bytes: bytes) -> str:
        """Try pdfplumber first; fall back to PyPDF2."""
        text = self._parse_pdf_pdfplumber(file_bytes)
        if text and len(text.strip()) > 50:
            logger.debug("pdfplumber succeeded (%d chars)", len(text))
            return text

        logger.warning("pdfplumber returned minimal text, trying PyPDF2 fallback…")
        text = self._parse_pdf_pypdf2(file_bytes)
        if text and len(text.strip()) > 50:
            logger.debug("PyPDF2 succeeded (%d chars)", len(text))
            return text

        raise RuntimeError(
            "Could not extract meaningful text from PDF. "
            "The PDF may be image-based or encrypted."
        )

    def _parse_pdf_pdfplumber(self, file_bytes: bytes) -> str:
        """Parse PDF using pdfplumber (handles tables and complex layouts)."""
        try:
            import pdfplumber  # noqa: PLC0415

            pages: list[str] = []
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text(x_tolerance=3, y_tolerance=3)
                    if page_text:
                        pages.append(page_text)
                    else:
                        logger.debug("pdfplumber: page %d had no text", i + 1)

            return "\n\n".join(pages)
        except Exception as exc:
            logger.warning("pdfplumber failed: %s", exc)
            return ""

    def _parse_pdf_pypdf2(self, file_bytes: bytes) -> str:
        """Parse PDF using PyPDF2 as fallback."""
        try:
            import PyPDF2  # noqa: PLC0415

            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            if getattr(reader, "is_encrypted", False):
                logger.warning("PyPDF2: PDF is encrypted and cannot be read without a password.")
                return ""
            pages: list[str] = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except Exception as exc:
            logger.warning("PyPDF2 failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # DOCX Parsing
    # ------------------------------------------------------------------

    def _parse_docx(self, file_bytes: bytes) -> str:
        """Parse DOCX using python-docx."""
        try:
            from docx import Document  # noqa: PLC0415

            doc = Document(io.BytesIO(file_bytes))
            sections: list[str] = []

            # Paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    sections.append(para.text)

            # Tables (extract cell text row by row)
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    )
                    if row_text:
                        sections.append(row_text)

            text = "\n".join(sections)
            logger.debug("python-docx extracted %d chars", len(text))

            if not text.strip():
                raise RuntimeError("DOCX file appears to be empty or unreadable.")

            return text
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to parse DOCX file: {exc}") from exc

    # ------------------------------------------------------------------
    # TXT Parsing
    # ------------------------------------------------------------------

    def _parse_txt(self, file_bytes: bytes) -> str:
        """Parse plain text resume files."""
        text = file_bytes.decode("utf-8", errors="replace")
        if not text.strip():
            raise RuntimeError("TXT file appears to be empty.")
        return text

    # ------------------------------------------------------------------
    # Preview helper
    # ------------------------------------------------------------------

    @staticmethod
    def get_preview(text: str, max_chars: int = 500) -> str:
        """Return a short preview of extracted text for the UI."""
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rsplit("\n", 1)[0] + "\n…"
