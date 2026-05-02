from fastapi import APIRouter, HTTPException, Request

from ...models.api import JobListResponse, JobStatusResponse

router = APIRouter()


def _to_response(job) -> JobStatusResponse:
    return JobStatusResponse(
        job_id=job.job_id,
        filename=job.filename,
        status=job.status,
        progress=job.progress,
        chunk_count=job.chunk_count,
        concept_count=job.concept_count,
        mcq_count=job.mcq_count,
        error=job.error,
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
