import logging
from typing import Callable, List, Optional

from tqdm import tqdm

from ..llm.client import LLMClient
from ..llm.prompts import CONCEPT_EXTRACTION_PROMPT
from ..config import Settings
from ..utils.token_tracker import TokenTracker, estimate_tokens

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


def extract_concepts_from_chunks(
    chunks: List[str],
    llm_client: LLMClient,
    settings: Settings,
    cancel_check: Optional[Callable] = None,
    progress_callback: Optional[Callable] = None,
    token_tracker: Optional[TokenTracker] = None,
) -> List[dict]:
    all_concepts: List[dict] = []

    if token_tracker:
        token_tracker.init_stage("concept_extraction")
        logger.info(f"Starting concept extraction for {len(chunks)} chunks")

    def notify(done: int, total: int, detail: str) -> None:
        if progress_callback:
            progress_callback(done, total, detail)

    for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Extracting concepts")):
        if cancel_check:
            cancel_check()

        # Record chunk token count
        chunk_tokens = estimate_tokens(chunk)
        if token_tracker:
            token_tracker.record_chunk_tokens(chunk_idx, chunk_tokens)

        prompt = CONCEPT_EXTRACTION_PROMPT.format(chunk=chunk)
        prompt_tokens = estimate_tokens(prompt)
        parsed = None
        current = chunk_idx + 1

        logger.info(
            f"Processing chunk {current}/{len(chunks)}: "
            f"{chunk_tokens} tokens in chunk, "
            f"{prompt_tokens} tokens in full prompt"
        )

        for attempt in range(MAX_RETRIES):
            try:
                detail = (
                    f"Extracting concepts: chunk {current}/{len(chunks)}, "
                    f"attempt {attempt + 1}/{MAX_RETRIES} - waiting for Ollama"
                )
                logger.info(detail)
                notify(chunk_idx, len(chunks), detail)
                raw = llm_client.generate(prompt)

                # Track token usage
                output_tokens = estimate_tokens(raw)
                logger.info(f"Chunk {current} response: {output_tokens} output tokens")
                if token_tracker:
                    token_tracker.record_operation(
                        stage="concept_extraction",
                        input_tokens=prompt_tokens,
                        output_tokens=output_tokens,
                        success=True,
                        metadata={"chunk_idx": chunk_idx, "attempt": attempt + 1}
                    )

                notify(
                    chunk_idx,
                    len(chunks),
                    f"Parsing concepts from chunk {current}/{len(chunks)}",
                )
                parsed = llm_client.parse_json_response(raw)
                if parsed and isinstance(parsed, dict) and "concepts" in parsed:
                    logger.info(f"Chunk {current}: Extracted {len(parsed.get('concepts', []))} concepts")
                    break
                logger.warning("Chunk %d attempt %d: unexpected structure", chunk_idx, attempt + 1)
                parsed = None
            except Exception as e:
                logger.warning("Chunk %d attempt %d failed: %s", chunk_idx, attempt + 1, e)
                if token_tracker:
                    token_tracker.record_operation(
                        stage="concept_extraction",
                        input_tokens=prompt_tokens,
                        output_tokens=0,
                        success=False,
                        metadata={"chunk_idx": chunk_idx, "attempt": attempt + 1, "error": str(e)}
                    )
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

    if token_tracker:
        token_tracker.finish_stage("concept_extraction")
        logger.info("Concept extraction stage complete - check token stats for details")

    return all_concepts
