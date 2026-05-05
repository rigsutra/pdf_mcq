from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("/jobs/{job_id}/token-stats")
async def get_token_stats(job_id: str, request: Request):
    store = request.app.state.store
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stats = store.get_token_stats(job_id)
    if stats is None:
        return {
            "job_id": job_id,
            "available": False,
            "message": "Token stats not yet available. Pipeline may still be running.",
        }

    return {"job_id": job_id, "available": True, **stats}
