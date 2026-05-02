import logging
from typing import Callable, List, Optional

from tqdm import tqdm

from ..llm.client import OllamaClient
from ..llm.prompts import CONCEPT_EXTRACTION_PROMPT
from ..config import Settings

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


def extract_concepts_from_chunks(
    chunks: List[str],
    llm_client: OllamaClient,
    settings: Settings,
    cancel_check: Optional[Callable] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[dict]:
    all_concepts: List[dict] = []

    for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Extracting concepts")):
        if cancel_check:
            cancel_check()

        prompt = CONCEPT_EXTRACTION_PROMPT.format(chunk=chunk)
        parsed = None

        for attempt in range(MAX_RETRIES):
            try:
                raw = llm_client.generate(prompt)
                parsed = llm_client.parse_json_response(raw)
                if parsed and isinstance(parsed, dict) and "concepts" in parsed:
                    break
                logger.warning("Chunk %d attempt %d: unexpected structure", chunk_idx, attempt + 1)
                parsed = None
            except Exception as e:
                logger.warning("Chunk %d attempt %d failed: %s", chunk_idx, attempt + 1, e)
                parsed = None

        if parsed is None:
            logger.error("Skipping chunk %d after %d failed attempts", chunk_idx, MAX_RETRIES)
        else:
            concepts = parsed.get("concepts", [])
            for c in concepts:
                if not isinstance(c, dict):
                    continue
                c["source_chunk_index"] = chunk_idx
                all_concepts.append(c)

        if progress_callback:
            progress_callback(chunk_idx + 1, len(chunks))

    logger.info("Extracted %d raw concepts from %d chunks", len(all_concepts), len(chunks))
    return all_concepts
