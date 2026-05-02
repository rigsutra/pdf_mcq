import logging
from pathlib import Path

from ..config import Settings
from ..llm.client import OllamaClient
from ..models.domain import JobStatus
from ..pipeline.extractor import extract_text_from_pdf, chunk_text
from ..pipeline.embedder import EmbedderStore
from ..pipeline.concept_extractor import extract_concepts_from_chunks
from ..pipeline.concept_merger import merge_concepts
from ..pipeline.mcq_generator import generate_mcqs_for_concepts

logger = logging.getLogger(__name__)


class PipelineCancelledError(Exception):
    pass


def run_pipeline(job_id: str, pdf_path: Path, store, settings: Settings) -> None:
    def cancel_check():
        if store.is_cancelled(job_id):
            raise PipelineCancelledError("Cancelled by user")

    llm_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
        cancel_check=cancel_check,
        num_ctx=settings.ollama_num_ctx,
    )

    try:
        # ── Step 1: Extract + chunk ──────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.EXTRACTING,
                         progress="Extracting text from PDF", progress_pct=2.0)
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text, settings.chunk_size_words, settings.chunk_overlap_words)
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
            store.update_job(job_id,
                             progress=detail,
                             progress_pct=round(pct, 1))

        raw_concepts = extract_concepts_from_chunks(
            chunks, llm_client, settings,
            cancel_check=cancel_check,
            progress_callback=concept_progress,
        )

        # ── Step 4: Merge concepts ───────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.MERGING_CONCEPTS,
                         progress=f"Merging {len(raw_concepts)} raw concepts",
                         progress_pct=53.0)
        def merge_progress(done: int, total: int, detail: str) -> None:
            pct = 53.0 + ((done / total) * 9.0 if total else 0.0)
            store.update_job(job_id,
                             progress=detail,
                             progress_pct=round(pct, 1))

        concepts = merge_concepts(
            raw_concepts,
            llm_client,
            settings,
            job_id,
            progress_callback=merge_progress,
        )
        store.update_job(job_id, concept_count=len(concepts), progress_pct=62.0)
        store.save_concepts(job_id, concepts)

        # ── Step 5: Generate MCQs ────────────────────────────────────────
        cancel_check()
        store.update_job(job_id, status=JobStatus.GENERATING_MCQS,
                         progress=f"Generating MCQs for {len(concepts)} concepts",
                         progress_pct=64.0)

        def mcq_progress(
            idx: int,
            total: int,
            name: str,
            detail: str,
            substep: int = 0,
            substeps: int = 1,
        ) -> None:
            pct = 64.0 + (((idx + (substep / substeps)) / total) * 34.0 if total else 0.0)
            store.update_job(job_id,
                             progress=f"MCQ {idx + 1}/{total}: {name} - {detail}",
                             progress_pct=round(pct, 1))

        mcqs = generate_mcqs_for_concepts(
            concepts, embedder, chunks, llm_client, settings,
            progress_callback=mcq_progress,
            cancel_check=cancel_check,
            retrieval_k=settings.retrieval_chunks,
        )
        store.update_job(job_id, mcq_count=len(mcqs))
        store.save_mcqs(job_id, mcqs)

        store.update_job(job_id, status=JobStatus.DONE,
                         progress="Pipeline complete", progress_pct=100.0)
        logger.info("Pipeline complete for job %s: %d concepts, %d MCQs",
                    job_id, len(concepts), len(mcqs))

    except PipelineCancelledError:
        logger.info("Pipeline cancelled for job %s", job_id)
        store.update_job(job_id, status=JobStatus.CANCELLED,
                         progress="Cancelled by user", progress_pct=0.0)

    except Exception as e:
        logger.exception("Pipeline failed for job %s", job_id)
        store.update_job(job_id, status=JobStatus.FAILED,
                         error=str(e), progress=None, progress_pct=0.0)
