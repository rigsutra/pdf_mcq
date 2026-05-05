from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field
import uuid


class JobStatus(str, Enum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    EMBEDDING = "embedding"
    EXTRACTING_CONCEPTS = "extracting_concepts"
    MERGING_CONCEPTS = "merging_concepts"
    GENERATING_MCQS = "generating_mcqs"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE_STATUSES = {
    JobStatus.EXTRACTING,
    JobStatus.EMBEDDING,
    JobStatus.EXTRACTING_CONCEPTS,
    JobStatus.MERGING_CONCEPTS,
    JobStatus.GENERATING_MCQS,
}


class Job(BaseModel):
    job_id: str
    filename: str
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    error: Optional[str] = None
    progress: Optional[str] = None
    progress_pct: float = 0.0
    cancelled: bool = False
    chunk_count: int = 0
    concept_count: int = 0
    mcq_count: int = 0
    # Token tracking fields
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0


class Concept(BaseModel):
    concept_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    job_id: str
    name: str
    definition: str
    importance: str = "medium"
    source_chunks: List[int] = Field(default_factory=list)
    deep_notes: Optional[str] = None


class MCQOption(BaseModel):
    label: str
    text: str
    is_correct: bool


class MCQ(BaseModel):
    mcq_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    job_id: str
    concept_id: str
    question: str
    options: List[MCQOption]
    explanation: str
    difficulty: str = "medium"
    validated: bool = False
    validation_notes: Optional[str] = None
