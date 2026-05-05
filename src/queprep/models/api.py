from typing import List, Optional
from pydantic import BaseModel
from .domain import JobStatus, Concept, MCQ


class UploadResponse(BaseModel):
    job_id: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    filename: str
    status: JobStatus
    progress: Optional[str] = None
    progress_pct: float = 0.0
    chunk_count: int
    concept_count: int
    mcq_count: int
    error: Optional[str] = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0


class JobListResponse(BaseModel):
    jobs: List[JobStatusResponse]


class ConceptListResponse(BaseModel):
    job_id: str
    concepts: List[Concept]
    total: int


class MCQListResponse(BaseModel):
    job_id: str
    mcqs: List[MCQ]
    total: int


class HealthResponse(BaseModel):
    ollama: bool
    llm: bool
    llm_backend: str
    llm_model: str
    store: str
    use_gpu: bool
    embedding_device: str
    cuda_available: bool
    cuda_device: Optional[str] = None
    rate_limits: Optional[dict] = None
