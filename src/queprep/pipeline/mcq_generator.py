import json
import logging
import uuid
from typing import List

from tqdm import tqdm

from ..llm.client import OllamaClient
from ..llm.prompts import (
    DEEP_NOTES_PROMPT,
    MCQ_GENERATION_PROMPT,
    MCQ_HARDENING_PROMPT,
    MCQ_VALIDATION_PROMPT,
    MULTI_CONTEXT_RETRIEVAL_PROMPT,
)
from ..config import Settings
from ..models.domain import Concept, MCQ, MCQOption
from .embedder import EmbedderStore

logger = logging.getLogger(__name__)


def _retrieve_context(
    concept: Concept,
    embedder: EmbedderStore,
    chunks: List[str],
    llm_client: OllamaClient,
) -> str:
    query = f"{concept.name} {concept.definition}"
    indices = embedder.search(query, k=3)
    retrieved = [chunks[i] for i in indices if i < len(chunks)]
    if not retrieved:
        return concept.definition

    if len(retrieved) == 1:
        return retrieved[0]

    excerpts = "\n\n---\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(retrieved))
    prompt = MULTI_CONTEXT_RETRIEVAL_PROMPT.format(
        concept_name=concept.name,
        chunks=excerpts,
        n_chunks=len(retrieved),
    )
    try:
        return llm_client.generate(prompt)
    except Exception as e:
        logger.warning("Context retrieval LLM call failed: %s; using raw excerpts", e)
        return excerpts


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


def generate_mcqs_for_concepts(
    concepts: List[Concept],
    embedder: EmbedderStore,
    chunks: List[str],
    llm_client: OllamaClient,
    settings: Settings,
    progress_callback=None,
    cancel_check=None,
) -> List[MCQ]:
    mcqs: List[MCQ] = []

    def notify(idx: int, concept: Concept, detail: str, substep: int, substeps: int = 5) -> None:
        if progress_callback:
            progress_callback(idx, len(concepts), concept.name, detail, substep, substeps)

    for idx, concept in enumerate(tqdm(concepts, desc="Generating MCQs")):
        if cancel_check:
            cancel_check()
        try:
            # Step 1: retrieve context
            notify(idx, concept, "retrieving context", 0)
            context = _retrieve_context(concept, embedder, chunks, llm_client)

            # Step 2: deep notes
            notify(idx, concept, "writing deep notes", 1)
            notes_prompt = DEEP_NOTES_PROMPT.format(
                concept_name=concept.name,
                concept_definition=concept.definition,
                retrieved_context=context,
            )
            deep_notes = llm_client.generate(notes_prompt)
            concept.deep_notes = deep_notes

            # Step 3: generate MCQ
            notify(idx, concept, "generating question", 2)
            gen_prompt = MCQ_GENERATION_PROMPT.format(
                concept_name=concept.name,
                concept_definition=concept.definition,
                deep_notes=deep_notes,
            )
            raw_gen = llm_client.generate(gen_prompt)
            mcq_data = llm_client.parse_json_response(raw_gen)
            if not mcq_data or not isinstance(mcq_data, dict):
                logger.warning("Concept '%s': MCQ generation returned invalid JSON; skipping", concept.name)
                continue

            # Step 4: harden
            notify(idx, concept, "hardening options", 3)
            harden_prompt = MCQ_HARDENING_PROMPT.format(mcq=json.dumps(mcq_data, indent=2))
            raw_hard = llm_client.generate(harden_prompt)
            hardened = llm_client.parse_json_response(raw_hard)
            if hardened and isinstance(hardened, dict):
                mcq_data = hardened

            # Step 5: validate
            notify(idx, concept, "validating answer", 4)
            val_prompt = MCQ_VALIDATION_PROMPT.format(mcq=json.dumps(mcq_data, indent=2))
            raw_val = llm_client.generate(val_prompt)
            verdict = llm_client.parse_json_response(raw_val)

            mcq = _build_mcq(concept.job_id, concept, mcq_data)

            if verdict and isinstance(verdict, dict):
                mcq.validated = bool(verdict.get("valid", False))
                if not mcq.validated:
                    issues = verdict.get("issues", [])
                    mcq.validation_notes = "; ".join(issues) if issues else verdict.get("suggestion", "")

            mcqs.append(mcq)
            notify(idx, concept, "completed", 5)

        except Exception as e:
            logger.error("Concept '%s' MCQ generation failed: %s", concept.name, e)
            continue

    logger.info("Generated %d MCQs from %d concepts", len(mcqs), len(concepts))
    return mcqs
