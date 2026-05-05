import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from ...models.api import JobListResponse, JobStatusResponse, UploadResponse
from ...models.domain import ACTIVE_STATUSES
from ...pipeline.orchestrator import run_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


def _to_response(job) -> JobStatusResponse:
    return JobStatusResponse(
        job_id=job.job_id,
        filename=job.filename,
        status=job.status,
        progress=job.progress,
        progress_pct=job.progress_pct,
        chunk_count=job.chunk_count,
        concept_count=job.concept_count,
        mcq_count=job.mcq_count,
        error=job.error,
        total_input_tokens=job.total_input_tokens,
        total_output_tokens=job.total_output_tokens,
        total_tokens=job.total_tokens,
    )


@router.get("/jobs", response_model=JobListResponse)
async def list_jobs(request: Request):
    store = request.app.state.store
    jobs = store.list_jobs()
    return JobListResponse(jobs=[_to_response(j) for j in jobs])


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _to_response(job)


@router.post("/jobs/{job_id}/cancel", status_code=200)
async def cancel_job(job_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job.status not in ACTIVE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Job is not active (status: {job.status})"
        )
    store.cancel_job(job_id)
    return {"message": "Cancellation requested. The pipeline will stop as soon as the current Ollama stream yields."}


@router.delete("/jobs/{job_id}", status_code=200)
async def delete_job(job_id: str, request: Request):
    store = request.app.state.store
    settings = request.app.state.settings

    upload_path = settings.uploads_dir / f"{job_id}.pdf"
    upload_existed = upload_path.exists()
    existed = store.remove_job(job_id, remove_files=True)
    if upload_existed:
        upload_path.unlink()

    if not existed and not upload_existed:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    logger.info("Removed job %s and requested pipeline cancellation", job_id)
    return {"message": "Job removed. Active processing was asked to stop."}


@router.post("/jobs/{job_id}/restart", response_model=UploadResponse, status_code=202)
async def restart_job(job_id: str, request: Request):
    store = request.app.state.store
    settings = request.app.state.settings
    executor = request.app.state.executor

    old_job = store.get_job(job_id)
    if old_job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if old_job.status in ACTIVE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail="Job is still running. Cancel it first."
        )

    old_pdf = settings.uploads_dir / f"{job_id}.pdf"
    if not old_pdf.exists():
        raise HTTPException(status_code=404, detail="Original PDF no longer available. Please re-upload.")

    new_job = store.create_job(old_job.filename)
    new_pdf = settings.uploads_dir / f"{new_job.job_id}.pdf"
    new_pdf.write_bytes(old_pdf.read_bytes())

    loop = asyncio.get_running_loop()
    loop.run_in_executor(executor, run_pipeline, new_job.job_id, new_pdf, store, settings)

    return UploadResponse(job_id=new_job.job_id, message="Job restarted as a new run.")
