import logging
from pathlib import Path
from typing import List

import fitz  # pymupdf
from ..utils.token_tracker import estimate_tokens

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
        chunk_text = " ".join(words[start:end])
        chunks.append(chunk_text)
        if end == len(words):
            break
        start += step

    # Log detailed chunk statistics
    logger.info("Created %d chunks (size=%d words, overlap=%d words)", len(chunks), chunk_size, overlap)

    # Calculate and log token estimates for each chunk
    for idx, chunk in enumerate(chunks):
        chunk_words = len(chunk.split())
        chunk_tokens = estimate_tokens(chunk)
        logger.info(f"  Chunk {idx + 1}/{len(chunks)}: {chunk_words} words, ~{chunk_tokens} tokens")

    total_tokens = sum(estimate_tokens(chunk) for chunk in chunks)
    avg_tokens = total_tokens / len(chunks) if chunks else 0
    logger.info(f"Total estimated tokens across all chunks: {total_tokens:,} (avg: {avg_tokens:.0f} per chunk)")

    return chunks
