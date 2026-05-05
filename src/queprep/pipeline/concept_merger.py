import json
import logging
import uuid
from typing import Callable, List, Optional

from ..llm.client import LLMClient
from ..llm.prompts import CONCEPT_MERGE_PROMPT
from ..config import Settings
from ..models.domain import Concept
from ..utils.token_tracker import TokenTracker, estimate_tokens

logger = logging.getLogger(__name__)


def _merge_batch(
    concepts: List[dict],
    llm_client: LLMClient,
    timeout: Optional[int],
    token_tracker: Optional[TokenTracker] = None,
    batch_num=0,
) -> List[dict]:
    prompt = CONCEPT_MERGE_PROMPT.format(concept_list=json.dumps(concepts, indent=2))
    input_tokens = estimate_tokens(prompt)
    logger.info("Merge batch %s: %d concepts, %d input tokens", batch_num, len(concepts), input_tokens)

    raw = llm_client.generate(prompt)
    output_tokens = estimate_tokens(raw)
    logger.info("Merge batch %s: %d output tokens", batch_num, output_tokens)

    if token_tracker:
        token_tracker.record_operation(
            stage="concept_merging",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            success=True,
            metadata={"batch_num": batch_num, "concepts_count": len(concepts)},
        )

    parsed = llm_client.parse_json_response(raw)
    if isinstance(parsed, list):
        logger.info("Merge batch %s: %d → %d concepts", batch_num, len(concepts), len(parsed))
        return parsed
    if isinstance(parsed, dict) and "concepts" in parsed:
        result = parsed["concepts"]
        logger.info("Merge batch %s: %d → %d concepts", batch_num, len(concepts), len(result))
        return result
    logger.warning("Merge batch %s returned unexpected structure; keeping originals", batch_num)
    return concepts


def merge_concepts(
    raw_concepts: List[dict],
    llm_client: LLMClient,
    settings: Settings,
    job_id: str,
    progress_callback: Optional[Callable] = None,
    token_tracker: Optional[TokenTracker] = None,
) -> List[Concept]:
    if not raw_concepts:
        return []

    if token_tracker:
        token_tracker.init_stage("concept_merging")

    batch_size = settings.concept_batch_size

    def notify(done: int, total: int, detail: str) -> None:
        if progress_callback:
            progress_callback(done, total, detail)

    # Pass 1: merge each batch
    batches = [raw_concepts[i:i + batch_size] for i in range(0, len(raw_concepts), batch_size)]
    logger.info("Merging %d concepts in %d batches (batch_size=%d)", len(raw_concepts), len(batches), batch_size)

    merged_batches: List[dict] = []
    for idx, batch in enumerate(batches):
        detail = f"Merging concepts: batch {idx + 1}/{len(batches)} ({len(batch)} items)"
        logger.info(detail)
        notify(idx, max(len(batches), 1), detail)
        try:
            result = _merge_batch(batch, llm_client, settings.ollama_timeout_seconds, token_tracker, batch_num=idx + 1)
            merged_batches.extend(result)
        except Exception as e:
            logger.error("Batch %d merge failed: %s; keeping originals", idx + 1, e)
            if token_tracker:
                token_tracker.record_operation(
                    stage="concept_merging",
                    input_tokens=0,
                    output_tokens=0,
                    success=False,
                    metadata={"batch_num": idx + 1, "error": str(e)},
                )
            merged_batches.extend(batch)

    # Pass 2: if multiple batches, merge their results
    if len(batches) > 1 and merged_batches:
        logger.info("Running second-pass merge over %d concepts", len(merged_batches))
        final_batches = [merged_batches[i:i + batch_size] for i in range(0, len(merged_batches), batch_size)]
        final_concepts: List[dict] = []
        for idx, batch in enumerate(final_batches):
            detail = f"Final merge pass: batch {idx + 1}/{len(final_batches)} ({len(batch)} items)"
            logger.info(detail)
            notify(idx, max(len(final_batches), 1), detail)
            try:
                result = _merge_batch(
                    batch, llm_client, settings.ollama_timeout_seconds,
                    token_tracker, batch_num=f"2nd-pass-{idx + 1}",
                )
                final_concepts.extend(result)
            except Exception as e:
                logger.error("Second-pass batch %d failed: %s", idx + 1, e)
                if token_tracker:
                    token_tracker.record_operation(
                        stage="concept_merging",
                        input_tokens=0,
                        output_tokens=0,
                        success=False,
                        metadata={"batch_num": f"2nd-pass-{idx + 1}", "error": str(e)},
                    )
                final_concepts.extend(batch)
    else:
        final_concepts = merged_batches

    # Normalize to Concept objects
    concepts: List[Concept] = []
    for c in final_concepts:
        if not isinstance(c, dict) or not c.get("name"):
            continue
        concepts.append(Concept(
            concept_id=str(uuid.uuid4()),
            job_id=job_id,
            name=c.get("name", ""),
            definition=c.get("definition", ""),
            importance=c.get("importance", "medium"),
            source_chunks=c.get("source_chunks", []),
        ))

    logger.info("Final merged concept count: %d (reduced from %d raw concepts)", len(concepts), len(raw_concepts))
    notify(1, 1, f"Merged down to {len(concepts)} concepts")

    if token_tracker:
        token_tracker.finish_stage("concept_merging")

    return concepts
