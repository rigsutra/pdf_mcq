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
    progress_callback: Optional[Callable] = None,
) -> List[dict]:
    all_concepts: List[dict] = []

    def notify(done: int, total: int, detail: str) -> None:
        if progress_callback:
            progress_callback(done, total, detail)

    for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Extracting concepts")):
        if cancel_check:
            cancel_check()

        prompt = CONCEPT_EXTRACTION_PROMPT.format(chunk=chunk)
        parsed = None
        current = chunk_idx + 1

        for attempt in range(MAX_RETRIES):
            try:
                detail = (
                    f"Extracting concepts: chunk {current}/{len(chunks)}, "
                    f"attempt {attempt + 1}/{MAX_RETRIES} - waiting for Ollama"
                )
                logger.info(detail)
                notify(chunk_idx, len(chunks), detail)
                raw = llm_client.generate(prompt)
                notify(
                    chunk_idx,
                    len(chunks),
                    f"Parsing concepts from chunk {current}/{len(chunks)}",
                )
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

        notify(
            chunk_idx + 1,
            len(chunks),
            f"Finished chunk {current}/{len(chunks)}; found {len(all_concepts)} raw concepts",
        )

    logger.info("Extracted %d raw concepts from %d chunks", len(all_concepts), len(chunks))
    return all_concepts
