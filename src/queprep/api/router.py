from fastapi import APIRouter

from .endpoints import upload, jobs, concepts, mcqs

router = APIRouter()
router.include_router(upload.router, tags=["upload"])
router.include_router(jobs.router, tags=["jobs"])
router.include_router(concepts.router, tags=["concepts"])
router.include_router(mcqs.router, tags=["mcqs"])
