import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

from ..models.domain import Concept, Job, JobStatus, MCQ

logger = logging.getLogger(__name__)


class JobStore:
    def __init__(self, jobs_dir: Path):
        self.jobs_dir = jobs_dir
        self._jobs: Dict[str, Job] = {}
        self._lock = Lock()

    def _job_dir(self, job_id: str) -> Path:
        d = self.jobs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _flush_state(self, job: Job) -> None:
        path = self._job_dir(job.job_id) / "state.json"
        path.write_text(job.model_dump_json(indent=2), encoding="utf-8")

    def load_all_jobs_from_disk(self) -> None:
        if not self.jobs_dir.exists():
            return
        for state_file in self.jobs_dir.glob("*/state.json"):
            try:
                job = Job.model_validate_json(state_file.read_text(encoding="utf-8"))
                with self._lock:
                    self._jobs[job.job_id] = job
            except Exception as e:
                logger.warning("Could not load job from %s: %s", state_file, e)
        logger.info("Loaded %d jobs from disk", len(self._jobs))

    def create_job(self, filename: str) -> Job:
        job = Job(
            job_id=str(uuid.uuid4()),
            filename=filename,
            status=JobStatus.PENDING,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        with self._lock:
            self._jobs[job.job_id] = job
        self._flush_state(job)
        return job

    def update_job(self, job_id: str, **kwargs) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                logger.warning("update_job: job %s not found", job_id)
                return None
            for k, v in kwargs.items():
                if hasattr(job, k):
                    setattr(job, k, v)
            job.updated_at = datetime.utcnow()
        self._flush_state(job)
        return job

    def cancel_job(self, job_id: str) -> Optional[Job]:
        return self.update_job(job_id, cancelled=True)

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[Job]:
        with self._lock:
            return list(self._jobs.values())

    def save_chunks(self, job_id: str, chunks: List[str]) -> None:
        path = self._job_dir(job_id) / "chunks.json"
        path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_chunks(self, job_id: str) -> List[str]:
        path = self._job_dir(job_id) / "chunks.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def save_concepts(self, job_id: str, concepts: List[Concept]) -> None:
        path = self._job_dir(job_id) / "concepts.json"
        data = [c.model_dump() for c in concepts]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get_concepts(self, job_id: str) -> List[Concept]:
        path = self._job_dir(job_id) / "concepts.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [Concept.model_validate(c) for c in raw]

    def save_mcqs(self, job_id: str, mcqs: List[MCQ]) -> None:
        path = self._job_dir(job_id) / "mcqs.json"
        data = [m.model_dump() for m in mcqs]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get_mcqs(
        self,
        job_id: str,
        concept_id: Optional[str] = None,
        difficulty: Optional[str] = None,
        validated_only: bool = False,
    ) -> List[MCQ]:
        path = self._job_dir(job_id) / "mcqs.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        mcqs = [MCQ.model_validate(m) for m in raw]
        if concept_id:
            mcqs = [m for m in mcqs if m.concept_id == concept_id]
        if difficulty:
            mcqs = [m for m in mcqs if m.difficulty == difficulty]
        if validated_only:
            mcqs = [m for m in mcqs if m.validated]
        return mcqs
