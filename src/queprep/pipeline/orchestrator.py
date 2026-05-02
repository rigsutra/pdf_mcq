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


def run_pipeline(job_id: str, pdf_path: Path, store, settings: Settings) -> None:
    llm_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
    )

    try:
        # Step 1: Extract + chunk
        store.update_job(job_id, status=JobStatus.EXTRACTING, progress="Extracting text from PDF")
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text, settings.chunk_size_words, settings.chunk_overlap_words)
        store.update_job(job_id, chunk_count=len(chunks), progress=f"Extracted {len(chunks)} chunks")
        store.save_chunks(job_id, chunks)

        # Step 2: Embed
        store.update_job(job_id, status=JobStatus.EMBEDDING, progress="Building embedding index")
        embedder = EmbedderStore(settings.embedding_model)
        embeddings = embedder.embed_chunks(chunks)
        embedder.build_index(embeddings)
        index_path = settings.jobs_dir / job_id / "faiss.index"
        embedder.save(index_path)

        # Step 3: Extract concepts
        store.update_job(
            job_id,
            status=JobStatus.EXTRACTING_CONCEPTS,
            progress="Extracting concepts from chunks",
        )
        raw_concepts = extract_concepts_from_chunks(chunks, llm_client, settings)

        # Step 4: Merge concepts
        store.update_job(
            job_id,
            status=JobStatus.MERGING_CONCEPTS,
            progress=f"Merging {len(raw_concepts)} raw concepts",
        )
        concepts = merge_concepts(raw_concepts, llm_client, settings, job_id)
        store.update_job(job_id, concept_count=len(concepts))
        store.save_concepts(job_id, concepts)

        # Step 5: Generate MCQs
        store.update_job(
            job_id,
            status=JobStatus.GENERATING_MCQS,
            progress=f"Generating MCQs for {len(concepts)} concepts",
        )

        def progress_callback(idx: int, total: int, name: str) -> None:
            if idx % 10 == 0:
                store.update_job(job_id, progress=f"MCQ {idx}/{total}: {name}")

        mcqs = generate_mcqs_for_concepts(
            concepts, embedder, chunks, llm_client, settings, progress_callback
        )
        store.update_job(job_id, mcq_count=len(mcqs))
        store.save_mcqs(job_id, mcqs)

        store.update_job(job_id, status=JobStatus.DONE, progress="Pipeline complete")
        logger.info("Pipeline complete for job %s: %d concepts, %d MCQs", job_id, len(concepts), len(mcqs))

    except Exception as e:
        logger.exception("Pipeline failed for job %s", job_id)
        store.update_job(job_id, status=JobStatus.FAILED, error=str(e), progress=None)
