import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import torch

from .api.router import router
from .config import settings
from .llm.client import create_llm_client, gemini_tracker
from .models.api import HealthResponse
from .storage.store import JobStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)

    store = JobStore(settings.jobs_dir)
    store.load_all_jobs_from_disk()

    llm_client = create_llm_client(settings)
    if not llm_client.health_check():
        endpoint = getattr(llm_client, "base_url", settings.ollama_base_url)
        logger.warning("LLM backend not reachable at %s - start it before uploading PDFs", endpoint)

    executor = ThreadPoolExecutor(max_workers=settings.max_workers)

    app.state.settings = settings
    app.state.store = store
    app.state.llm_client = llm_client
    app.state.executor = executor

    yield

    executor.shutdown(wait=False)


app = FastAPI(
    title="PDF QuePRep",
    description="Accuracy-first pipeline: Extract → Normalize → Merge → Generate → Refine → Validate",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)

app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(_STATIC_DIR / "index.html")


_CLOUD_BACKENDS = {"gemini", "openai", "openrouter", "anthropic", "claude", "krutrim", "cerebras"}


@app.get("/rate-limits", tags=["health"])
async def rate_limits():
    backend = settings.llm_backend.lower()
    if backend == "gemini":
        return {"backend": backend, **gemini_tracker.stats()}
    return {"backend": backend}


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health():
    llm = app.state.llm_client
    backend = settings.llm_backend.lower()

    if backend in _CLOUD_BACKENDS:
        llm_ok = bool(getattr(llm, "api_key", None))
    else:
        llm.timeout = 2
        llm_ok = llm.health_check()

    cuda_available = torch.cuda.is_available()
    cuda_device = torch.cuda.get_device_name(0) if cuda_available else None
    embedding_device = "cuda" if settings.use_gpu and cuda_available else "cpu"

    rate_limits = gemini_tracker.stats() if backend == "gemini" else None

    return HealthResponse(
        ollama=llm_ok,
        llm=llm_ok,
        llm_backend=settings.llm_backend,
        llm_model=llm.model,
        store="ok",
        use_gpu=settings.use_gpu,
        embedding_device=embedding_device,
        cuda_available=cuda_available,
        cuda_device=cuda_device,
        rate_limits=rate_limits,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.queprep.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        workers=1,
    )
