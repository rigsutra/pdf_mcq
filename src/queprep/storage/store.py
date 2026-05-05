import json
import logging
import shutil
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
        self._cancelled_job_ids: set[str] = set()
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
            if job_id in self._cancelled_job_ids and kwargs.get("status") not in {
                JobStatus.CANCELLED,
                JobStatus.FAILED,
            } and not kwargs.get("cancelled"):
                logger.info("Ignoring update for cancelled/removed job %s", job_id)
                return None
            job = self._jobs.get(job_id)
            if job is None:
                logger.warning("update_job: job %s not found", job_id)
                return None
            old_status = job.status
            old_progress = job.progress
            old_progress_pct = job.progress_pct
            for k, v in kwargs.items():
                if hasattr(job, k):
                    setattr(job, k, v)
            job.updated_at = datetime.utcnow()
            should_log = (
                job.status != old_status
                or job.progress != old_progress
                or job.progress_pct != old_progress_pct
            )
            job_snapshot = job.model_copy()
        self._flush_state(job_snapshot)
        if should_log:
            logger.info(
                "Job %s [%s] %.1f%% - %s",
                job_snapshot.job_id,
                job_snapshot.status.value,
                job_snapshot.progress_pct,
                job_snapshot.progress or "",
            )
        return job

    def cancel_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            self._cancelled_job_ids.add(job_id)
        return self.update_job(
            job_id,
            cancelled=True,
            progress="Cancellation requested",
        )

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job_id in self._cancelled_job_ids or bool(job and job.cancelled)

    def remove_job(self, job_id: str, remove_files: bool = True) -> bool:
        with self._lock:
            self._cancelled_job_ids.add(job_id)
            existed = self._jobs.pop(job_id, None) is not None
        if remove_files:
            job_dir = self.jobs_dir / job_id
            if job_dir.exists():
                shutil.rmtree(job_dir)
        return existed

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[Job]:
        with self._lock:
            return list(self._jobs.values())

    def save_chunks(self, job_id: str, chunks: List[str]) -> None:
        if self.is_cancelled(job_id):
            logger.info("Skipping chunk save for cancelled/removed job %s", job_id)
            return
        path = self._job_dir(job_id) / "chunks.json"
        path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_chunks(self, job_id: str) -> List[str]:
        path = self._job_dir(job_id) / "chunks.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def save_concepts(self, job_id: str, concepts: List[Concept]) -> None:
        if self.is_cancelled(job_id):
            logger.info("Skipping concept save for cancelled/removed job %s", job_id)
            return
        path = self._job_dir(job_id) / "concepts.json"
        data = [c.model_dump() for c in concepts]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get_concepts(self, job_id: str) -> List[Concept]:
        path = self._job_dir(job_id) / "concepts.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [Concept.model_validate(c) for c in raw]

    def save_token_stats(self, job_id: str, token_stats: dict) -> None:
        """Save detailed token usage statistics for a job."""
        if self.is_cancelled(job_id):
            logger.info("Skipping token stats save for cancelled/removed job %s", job_id)
            return
        path = self._job_dir(job_id) / "token_stats.json"
        path.write_text(json.dumps(token_stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def get_token_stats(self, job_id: str) -> Optional[dict]:
        """Get detailed token usage statistics for a job."""
        path = self._job_dir(job_id) / "token_stats.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save_mcqs(self, job_id: str, mcqs: List[MCQ]) -> None:
        if self.is_cancelled(job_id):
            logger.info("Skipping MCQ save for cancelled/removed job %s", job_id)
            return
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
