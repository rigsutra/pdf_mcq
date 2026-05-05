import json
import logging
import uuid
from typing import List, Optional

from tqdm import tqdm

from ..llm.client import LLMClient
from ..llm.prompts import (
    DEEP_NOTES_PROMPT,
    FAST_MCQ_GENERATION_PROMPT,
    MCQ_GENERATION_PROMPT,
    MCQ_HARDENING_PROMPT,
    MCQ_VALIDATION_PROMPT,
)
from ..config import Settings
from ..models.domain import Concept, MCQ, MCQOption
from .embedder import EmbedderStore
from ..utils.token_tracker import TokenTracker, estimate_tokens

logger = logging.getLogger(__name__)


def _retrieve_context(
    concept: Concept,
    embedder: EmbedderStore,
    chunks: List[str],
    llm_client: LLMClient,
    k: int = 1,
) -> str:
    query = f"{concept.name} {concept.definition}"
    indices = embedder.search(query, k=k)
    retrieved = [chunks[i] for i in indices if i < len(chunks)]
    if not retrieved:
        return concept.definition
    return retrieved[0] if len(retrieved) == 1 else "\n\n---\n\n".join(retrieved)


def _build_mcq(job_id: str, concept: Concept, data: dict) -> MCQ:
    options = []
    for opt in data.get("options", []):
        if isinstance(opt, dict):
            options.append(MCQOption(
                label=opt.get("label", "?"),
                text=opt.get("text", ""),
                is_correct=bool(opt.get("is_correct", False)),
            ))
    return MCQ(
        mcq_id=str(uuid.uuid4()),
        job_id=job_id,
        concept_id=concept.concept_id,
        question=data.get("question", ""),
        options=options,
        explanation=data.get("explanation", ""),
        difficulty=data.get("difficulty", "medium"),
    )


def _generate_fast_mcq(
    job_id: str,
    concept: Concept,
    context: str,
    llm_client: LLMClient,
    token_tracker: Optional[TokenTracker] = None,
) -> Optional[MCQ]:
    prompt = FAST_MCQ_GENERATION_PROMPT.format(
        concept_name=concept.name,
        concept_definition=concept.definition,
        retrieved_context=context,
    )
    input_tokens = estimate_tokens(prompt)
    raw = llm_client.generate(prompt)
    output_tokens = estimate_tokens(raw)

    logger.info("MCQ fast generation for '%s': %d in, %d out", concept.name, input_tokens, output_tokens)
    if token_tracker:
        token_tracker.record_operation(
            stage="mcq_generation",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            success=True,
            metadata={"concept": concept.name, "mode": "fast"},
        )

    mcq_data = llm_client.parse_json_response(raw)
    if not mcq_data or not isinstance(mcq_data, dict):
        logger.warning("Concept '%s': fast MCQ generation returned invalid JSON", concept.name)
        return None

    mcq = _build_mcq(job_id, concept, mcq_data)
    mcq.validated = bool(mcq_data.get("validated", True))
    mcq.validation_notes = mcq_data.get("validation_notes") or None
    return mcq


def generate_mcqs_for_concepts(
    concepts: List[Concept],
    embedder: EmbedderStore,
    chunks: List[str],
    llm_client: LLMClient,
    settings: Settings,
    progress_callback=None,
    cancel_check=None,
    token_tracker: Optional[TokenTracker] = None,
    retrieval_k: int = 1,
) -> List[MCQ]:
    mcqs: List[MCQ] = []
    failed_count = 0
    fast_mode = settings.mcq_generation_mode == "fast"

    if token_tracker:
        token_tracker.init_stage("mcq_generation")
        logger.info("Starting MCQ generation for %d concepts (mode=%s)", len(concepts), settings.mcq_generation_mode)

    def notify(idx: int, concept: Concept, detail: str, substep: int, substeps: int = 5) -> None:
        if progress_callback:
            progress_callback(idx, len(concepts), concept.name, detail, substep, substeps)

    for idx, concept in enumerate(tqdm(concepts, desc="Generating MCQs")):
        if cancel_check:
            cancel_check()
        try:
            # Step 1: retrieve context
            notify(idx, concept, "retrieving context", 0)
            context = _retrieve_context(concept, embedder, chunks, llm_client, k=retrieval_k)

            if fast_mode:
                notify(idx, concept, "generating and validating question", 1, substeps=2)
                mcq = _generate_fast_mcq(concept.job_id, concept, context, llm_client, token_tracker)
                if mcq is None:
                    failed_count += 1
                    if token_tracker:
                        token_tracker.record_operation(
                            stage="mcq_generation",
                            input_tokens=0,
                            output_tokens=0,
                            success=False,
                            metadata={"concept": concept.name, "mode": "fast", "reason": "invalid_json"},
                        )
                    continue
                mcqs.append(mcq)
                notify(idx, concept, "completed", 2, substeps=2)
                continue

            # Step 2: deep notes
            notify(idx, concept, "writing deep notes", 1)
            notes_prompt = DEEP_NOTES_PROMPT.format(
                concept_name=concept.name,
                concept_definition=concept.definition,
                retrieved_context=context,
            )
            notes_input_tokens = estimate_tokens(notes_prompt)
            deep_notes = llm_client.generate(notes_prompt)
            notes_output_tokens = estimate_tokens(deep_notes)
            concept.deep_notes = deep_notes

            logger.info("Deep notes for '%s': %d in, %d out", concept.name, notes_input_tokens, notes_output_tokens)
            if token_tracker:
                token_tracker.record_operation(
                    stage="mcq_generation",
                    input_tokens=notes_input_tokens,
                    output_tokens=notes_output_tokens,
                    success=True,
                    metadata={"concept": concept.name, "substep": "deep_notes"},
                )

            # Step 3: generate MCQ
            notify(idx, concept, "generating question", 2)
            gen_prompt = MCQ_GENERATION_PROMPT.format(
                concept_name=concept.name,
                concept_definition=concept.definition,
                deep_notes=deep_notes,
            )
            gen_input_tokens = estimate_tokens(gen_prompt)
            raw_gen = llm_client.generate(gen_prompt)
            gen_output_tokens = estimate_tokens(raw_gen)

            logger.info("MCQ generation for '%s': %d in, %d out", concept.name, gen_input_tokens, gen_output_tokens)
            if token_tracker:
                token_tracker.record_operation(
                    stage="mcq_generation",
                    input_tokens=gen_input_tokens,
                    output_tokens=gen_output_tokens,
                    success=True,
                    metadata={"concept": concept.name, "substep": "generation"},
                )

            mcq_data = llm_client.parse_json_response(raw_gen)
            if not mcq_data or not isinstance(mcq_data, dict):
                logger.warning("Concept '%s': MCQ generation returned invalid JSON; skipping", concept.name)
                failed_count += 1
                continue

            # Step 4: harden
            notify(idx, concept, "hardening options", 3)
            harden_prompt = MCQ_HARDENING_PROMPT.format(mcq=json.dumps(mcq_data, indent=2))
            harden_input_tokens = estimate_tokens(harden_prompt)
            raw_hard = llm_client.generate(harden_prompt)
            harden_output_tokens = estimate_tokens(raw_hard)

            logger.info(
                "MCQ hardening for '%s': %d in, %d out",
                concept.name,
                harden_input_tokens,
                harden_output_tokens,
            )
            if token_tracker:
                token_tracker.record_operation(
                    stage="mcq_generation",
                    input_tokens=harden_input_tokens,
                    output_tokens=harden_output_tokens,
                    success=True,
                    metadata={"concept": concept.name, "substep": "hardening"},
                )

            hardened = llm_client.parse_json_response(raw_hard)
            if hardened and isinstance(hardened, dict):
                mcq_data = hardened

            # Step 5: validate
            notify(idx, concept, "validating answer", 4)
            val_prompt = MCQ_VALIDATION_PROMPT.format(mcq=json.dumps(mcq_data, indent=2))
            val_input_tokens = estimate_tokens(val_prompt)
            raw_val = llm_client.generate(val_prompt)
            val_output_tokens = estimate_tokens(raw_val)

            logger.info("MCQ validation for '%s': %d in, %d out", concept.name, val_input_tokens, val_output_tokens)
            if token_tracker:
                token_tracker.record_operation(
                    stage="mcq_generation",
                    input_tokens=val_input_tokens,
                    output_tokens=val_output_tokens,
                    success=True,
                    metadata={"concept": concept.name, "substep": "validation"},
                )

            verdict = llm_client.parse_json_response(raw_val)
            mcq = _build_mcq(concept.job_id, concept, mcq_data)

            if verdict and isinstance(verdict, dict):
                mcq.validated = bool(verdict.get("valid", False))
                if not mcq.validated:
                    issues = verdict.get("issues", [])
                    mcq.validation_notes = (
                        "; ".join(issues) if issues else verdict.get("suggestion", "")
                    )

            mcqs.append(mcq)
            notify(idx, concept, "completed", 5)

        except Exception as e:
            logger.error("Concept '%s' MCQ generation failed: %s", concept.name, e)
            failed_count += 1
            continue

    if token_tracker:
        token_tracker.finish_stage("mcq_generation")

    logger.info(
        "Generated %d MCQs from %d concepts (%d failed/skipped)",
        len(mcqs), len(concepts), failed_count,
    )
    return mcqs
