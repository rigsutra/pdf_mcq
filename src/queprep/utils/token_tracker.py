"""Token usage tracking utilities for monitoring LLM API consumption."""
import logging
from typing import Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class TokenMetrics:
    """Token usage metrics for a single operation."""
    operation: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if self.total_tokens == 0:
            self.total_tokens = self.input_tokens + self.output_tokens


@dataclass
class ProcessTokenStats:
    """Aggregated token statistics for a pipeline stage."""
    stage: str
    operations_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    successful_operations: int = 0
    failed_operations: int = 0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    def add_operation(self, input_tokens: int, output_tokens: int, success: bool = True):
        """Record tokens for a single operation."""
        self.operations_count += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_tokens += input_tokens + output_tokens
        if success:
            self.successful_operations += 1
        else:
            self.failed_operations += 1

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "stage": self.stage,
            "operations_count": self.operations_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "successful_operations": self.successful_operations,
            "failed_operations": self.failed_operations,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }


class TokenTracker:
    """Tracks token usage across all pipeline stages for a job."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.stages: Dict[str, ProcessTokenStats] = {}
        self.chunk_tokens: list[int] = []
        self.total_chunks: int = 0

    def init_stage(self, stage_name: str):
        """Initialize a new pipeline stage."""
        if stage_name not in self.stages:
            self.stages[stage_name] = ProcessTokenStats(stage=stage_name)
        self.stages[stage_name].start_time = datetime.utcnow()
        logger.info(f"[{self.job_id}] Stage '{stage_name}' started")

    def finish_stage(self, stage_name: str):
        """Mark a pipeline stage as complete."""
        if stage_name in self.stages:
            self.stages[stage_name].end_time = datetime.utcnow()
            stats = self.stages[stage_name]
            logger.info(
                f"[{self.job_id}] Stage '{stage_name}' completed - "
                f"Operations: {stats.operations_count}, "
                f"Input tokens: {stats.total_input_tokens:,}, "
                f"Output tokens: {stats.total_output_tokens:,}, "
                f"Total tokens: {stats.total_tokens:,}"
            )

    def record_chunk_tokens(self, chunk_idx: int, tokens: int):
        """Record token count for a specific chunk."""
        while len(self.chunk_tokens) <= chunk_idx:
            self.chunk_tokens.append(0)
        self.chunk_tokens[chunk_idx] = tokens

    def set_total_chunks(self, count: int):
        """Set the total number of chunks."""
        self.total_chunks = count
        logger.info(f"[{self.job_id}] Total chunks created: {count}")

    def record_operation(
        self,
        stage: str,
        input_tokens: int,
        output_tokens: int,
        success: bool = True,
        metadata: Optional[Dict] = None
    ):
        """Record token usage for a single LLM operation."""
        if stage not in self.stages:
            self.init_stage(stage)

        self.stages[stage].add_operation(input_tokens, output_tokens, success)

        log_msg = (
            f"[{self.job_id}] {stage} - "
            f"Input: {input_tokens:,}, Output: {output_tokens:,}, "
            f"Total: {input_tokens + output_tokens:,}"
        )
        if metadata:
            log_msg += f" | {metadata}"
        logger.info(log_msg)

    def get_summary(self) -> Dict:
        """Get complete token usage summary."""
        total_input = sum(s.total_input_tokens for s in self.stages.values())
        total_output = sum(s.total_output_tokens for s in self.stages.values())
        total_operations = sum(s.operations_count for s in self.stages.values())

        return {
            "job_id": self.job_id,
            "total_chunks": self.total_chunks,
            "chunks_processed": len([t for t in self.chunk_tokens if t > 0]),
            "chunk_tokens": self.chunk_tokens,
            "total_chunk_tokens": sum(self.chunk_tokens),
            "avg_chunk_tokens": sum(self.chunk_tokens) / len(self.chunk_tokens) if self.chunk_tokens else 0,
            "min_chunk_tokens": min(self.chunk_tokens) if self.chunk_tokens else 0,
            "max_chunk_tokens": max(self.chunk_tokens) if self.chunk_tokens else 0,
            "pipeline_stages": {name: stats.to_dict() for name, stats in self.stages.items()},
            "totals": {
                "total_operations": total_operations,
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "total_tokens": total_input + total_output,
            }
        }


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text.
    Uses a simple heuristic: ~1.3 tokens per word for English text.
    For more accuracy, use tiktoken or the model's tokenizer.
    """
    words = len(text.split())
    # Rough estimate: 1.3 tokens per word
    return int(words * 1.3)


def estimate_tokens_precise(text: str, model: str = "gpt-3.5-turbo") -> int:
    """
    More precise token estimation using tiktoken if available.
    Falls back to word-based estimation if tiktoken is not installed.
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except ImportError:
        return estimate_tokens(text)
    except Exception:
        return estimate_tokens(text)
