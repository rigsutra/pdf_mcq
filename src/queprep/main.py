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
from .llm.client import OllamaClient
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

    llm_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
    )
    if not llm_client.health_check():
        logger.warning("Ollama is not reachable at %s — start Ollama before uploading PDFs", settings.ollama_base_url)

    executor = ThreadPoolExecutor(max_workers=settings.max_workers)

    app.state.settings = settings
    app.state.store = store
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


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health():
    llm = OllamaClient(settings.ollama_base_url, settings.ollama_model, timeout=2)
    cuda_available = torch.cuda.is_available()
    cuda_device = torch.cuda.get_device_name(0) if cuda_available else None
    embedding_device = "cuda" if settings.use_gpu and cuda_available else "cpu"
    return HealthResponse(
        ollama=llm.health_check(),
        store="ok",
        use_gpu=settings.use_gpu,
        embedding_device=embedding_device,
        cuda_available=cuda_available,
        cuda_device=cuda_device,
    )
