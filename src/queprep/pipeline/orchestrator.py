import logging
from pathlib import Path

from ..config import Settings
from ..llm.client import create_llm_client
from ..models.domain import JobStatus
from ..pipeline.extractor import extract_text_from_pdf, chunk_text
from ..pipeline.embedder import EmbedderStore
from ..pipeline.concept_extractor import extract_concepts_from_chunks
from ..pipeline.concept_merger import merge_concepts
from ..pipeline.mcq_generator import generate_mcqs_for_concepts
from ..utils.token_tracker import TokenTracker

logger = logging.getLogger(__name__)


class PipelineCancelledError(Exception):
    pass


def _select_concepts_for_mcqs(concepts, settings: Settings):
    max_concepts = settings.max_mcq_concepts
    if not max_concepts or max_concepts >= len(concepts):
        return concepts

    importance_rank = {"high": 0, "medium": 1, "low": 2}
    indexed_concepts = list(enumerate(concepts))
    ranked = sorted(
        indexed_concepts,
        key=lambda item: (
            importance_rank.get((item[1].importance or "").lower(), 1),
            item[0],
        ),
    )
    selected = [concept for _, concept in ranked[:max_concepts]]
    logger.info(
        "Selected %d/%d concepts for MCQ generation",
        len(selected),
        len(concepts),
    )
    return selected


def run_pipeline(job_id: str, pdf_path: Path, store, settings: Settings) -> None:
    def cancel_check():
        if store.is_cancelled(job_id):
            raise PipelineCancelledError("Cancelled by user")

    llm_client = create_llm_client(settings, cancel_check=cancel_check)

    token_tracker = TokenTracker(job_id)
    logger.info("[%s] Starting pipeline with token tracking enabled", job_id)

    try:
        # ── Step 1: Extract + chunk ──────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.EXTRACTING,
                         progress="Extracting text from PDF", progress_pct=2.0)
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text, settings.chunk_size_words, settings.chunk_overlap_words)
        token_tracker.set_total_chunks(len(chunks))
        store.update_job(job_id, chunk_count=len(chunks),
                         progress=f"Extracted {len(chunks)} chunks", progress_pct=8.0)
        store.save_chunks(job_id, chunks)

        # ── Step 2: Embed ────────────────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.EMBEDDING,
                         progress="Building embedding index", progress_pct=10.0)
        embedder = EmbedderStore(settings.embedding_model, use_gpu=settings.use_gpu)
        embeddings = embedder.embed_chunks(chunks)
        embedder.build_index(embeddings)
        index_path = settings.jobs_dir / job_id / "faiss.index"
        embedder.save(index_path)
        store.update_job(job_id, progress_pct=18.0)

        # ── Step 3: Extract concepts ─────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.EXTRACTING_CONCEPTS,
                         progress="Extracting concepts from chunks", progress_pct=20.0)

        def concept_progress(done: int, total: int, detail: str) -> None:
            pct = 20.0 + ((done / total) * 32.0 if total else 0.0)
            store.update_job(job_id, progress=detail, progress_pct=round(pct, 1))

        raw_concepts = extract_concepts_from_chunks(
            chunks, llm_client, settings,
            cancel_check=cancel_check,
            progress_callback=concept_progress,
            token_tracker=token_tracker,
        )

        # ── Step 4: Merge concepts ───────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.MERGING_CONCEPTS,
                         progress=f"Merging {len(raw_concepts)} raw concepts",
                         progress_pct=53.0)

        def merge_progress(done: int, total: int, detail: str) -> None:
            pct = 53.0 + ((done / total) * 9.0 if total else 0.0)
            store.update_job(job_id, progress=detail, progress_pct=round(pct, 1))

        concepts = merge_concepts(
            raw_concepts, llm_client, settings, job_id,
            token_tracker=token_tracker,
            progress_callback=merge_progress,
        )
        store.update_job(job_id, concept_count=len(concepts), progress_pct=62.0)
        store.save_concepts(job_id, concepts)

        # ── Step 5: Generate MCQs ────────────────────────────────────────
        cancel_check()
        mcq_concepts = _select_concepts_for_mcqs(concepts, settings)
        store.update_job(job_id, status=JobStatus.GENERATING_MCQS,
                         progress=f"Generating MCQs for {len(mcq_concepts)} concepts",
                         progress_pct=64.0)

        def mcq_progress(idx: int, total: int, name: str, detail: str,
                         substep: int = 0, substeps: int = 1) -> None:
            pct = 64.0 + (((idx + (substep / substeps)) / total) * 34.0 if total else 0.0)
            store.update_job(job_id,
                             progress=f"MCQ {idx + 1}/{total}: {name} - {detail}",
                             progress_pct=round(pct, 1))

        mcqs = generate_mcqs_for_concepts(
            mcq_concepts, embedder, chunks, llm_client, settings,
            progress_callback=mcq_progress,
            cancel_check=cancel_check,
            token_tracker=token_tracker,
            retrieval_k=settings.retrieval_chunks,
        )
        store.update_job(job_id, mcq_count=len(mcqs))
        store.save_mcqs(job_id, mcqs)

        if mcq_concepts and not mcqs:
            raise RuntimeError(
                "No MCQs were generated. Concepts were saved, but every MCQ "
                "generation attempt failed or returned invalid JSON."
            )

        # ── Step 6: Save token stats ─────────────────────────────────────
        token_summary = token_tracker.get_summary()
        store.save_token_stats(job_id, token_summary)

        totals = token_summary["totals"]
        store.update_job(
            job_id,
            status=JobStatus.DONE,
            progress="Pipeline complete",
            progress_pct=100.0,
            total_input_tokens=totals["total_input_tokens"],
            total_output_tokens=totals["total_output_tokens"],
            total_tokens=totals["total_tokens"],
        )
        logger.info(
            "Pipeline complete for job %s: %d concepts, %d MCQs, %d total tokens",
            job_id, len(concepts), len(mcqs), totals["total_tokens"],
        )

    except PipelineCancelledError:
        logger.info("Pipeline cancelled for job %s", job_id)
        store.update_job(job_id, status=JobStatus.CANCELLED,
                         progress="Cancelled by user", progress_pct=0.0)

    except Exception as e:
        logger.exception("Pipeline failed for job %s", job_id)
        store.update_job(job_id, status=JobStatus.FAILED,
                         error=str(e), progress=None, progress_pct=0.0)
