import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request, UploadFile

from ...models.api import UploadResponse
from ...pipeline.orchestrator import run_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()

PDF_MAGIC = b"%PDF"


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_pdf(request: Request, file: UploadFile):
    content = await file.read()
    if content[:4] != PDF_MAGIC:
        raise HTTPException(status_code=400, detail="File does not appear to be a valid PDF")

    settings = request.app.state.settings
    store = request.app.state.store
    executor = request.app.state.executor

    job = store.create_job(file.filename or "upload.pdf")
    pdf_path = settings.uploads_dir / f"{job.job_id}.pdf"
    pdf_path.write_bytes(content)

    loop = asyncio.get_running_loop()
    loop.run_in_executor(executor, run_pipeline, job.job_id, pdf_path, store, settings)

    return UploadResponse(job_id=job.job_id, message="PDF uploaded. Processing started.")
