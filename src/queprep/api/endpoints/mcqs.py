import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from ...models.api import MCQListResponse
from ...models.domain import JobStatus, MCQ

router = APIRouter()


def _check_job_done(job, job_id: str):
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=422, detail=f"Job {job_id} failed: {job.error}")
    if job.status != JobStatus.DONE:
        raise HTTPException(
            status_code=409,
            detail=f"MCQs not yet available. Current status: {job.status}",
        )


@router.get("/jobs/{job_id}/mcqs/export")
async def export_mcqs(job_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    _check_job_done(job, job_id)
    mcqs = store.get_mcqs(job_id)
    content = json.dumps([m.model_dump() for m in mcqs], indent=2, ensure_ascii=False, default=str)
    return JSONResponse(
        content=json.loads(content),
        headers={"Content-Disposition": f'attachment; filename="mcqs_{job_id}.json"'},
    )


@router.get("/jobs/{job_id}/mcqs/{mcq_id}", response_model=MCQ)
async def get_mcq(job_id: str, mcq_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    _check_job_done(job, job_id)
    mcqs = store.get_mcqs(job_id)
    for m in mcqs:
        if m.mcq_id == mcq_id:
            return m
    raise HTTPException(status_code=404, detail=f"MCQ {mcq_id} not found in job {job_id}")


@router.get("/jobs/{job_id}/mcqs", response_model=MCQListResponse)
async def list_mcqs(
    job_id: str,
    request: Request,
    concept_id: Optional[str] = Query(None),
    difficulty: Optional[str] = Query(None),
    validated_only: bool = Query(False),
):
    store = request.app.state.store
    job = store.get_job(job_id)
    _check_job_done(job, job_id)
    mcqs = store.get_mcqs(job_id, concept_id=concept_id, difficulty=difficulty, validated_only=validated_only)
    return MCQListResponse(job_id=job_id, mcqs=mcqs, total=len(mcqs))
