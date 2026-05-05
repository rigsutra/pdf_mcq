from fastapi import APIRouter, HTTPException, Request

from ...models.api import ConceptListResponse
from ...models.domain import JobStatus

router = APIRouter()


@router.get("/jobs/{job_id}/concepts", response_model=ConceptListResponse)
async def get_concepts(job_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    concepts = store.get_concepts(job_id)
    if concepts:
        return ConceptListResponse(job_id=job_id, concepts=concepts, total=len(concepts))

    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=422, detail=f"Job {job_id} failed: {job.error}")
    if job.status not in (JobStatus.GENERATING_MCQS, JobStatus.DONE):
        raise HTTPException(
            status_code=409,
            detail=f"Concepts not yet available. Current status: {job.status}",
        )
    return ConceptListResponse(job_id=job_id, concepts=concepts, total=len(concepts))
