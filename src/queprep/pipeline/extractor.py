import logging
from pathlib import Path
from typing import List

import fitz  # pymupdf

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    text = "\n".join(pages)
    logger.info("Extracted %d chars from %d pages in %s", len(text), len(pages), pdf_path.name)
    return text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, overlap)
    return chunks
