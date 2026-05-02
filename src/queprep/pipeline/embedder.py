import logging
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

logger = logging.getLogger(__name__)


class EmbedderStore:
    def __init__(self, model_name: str = "all-mpnet-base-v2", use_gpu: bool = False):
        self.device = self._select_device(use_gpu)
        logger.info(
            "Loading embedding model: %s on %s (may download ~420MB on first use)",
            model_name,
            self.device,
        )
        self.model = SentenceTransformer(model_name, device=self.device)
        self.index: faiss.IndexFlatL2 | None = None
        self.dim: int = 0

    @staticmethod
    def _select_device(use_gpu: bool) -> str:
        if not use_gpu:
            return "cpu"
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            logger.info("GPU enabled for embeddings: %s", device_name)
            return "cuda"
        logger.warning(
            "QUEPREP_USE_GPU is enabled, but PyTorch cannot access CUDA. "
            "Falling back to CPU. Check that a CUDA-enabled torch build is installed."
        )
        return "cpu"

    def embed_chunks(self, chunks: List[str]) -> np.ndarray:
        embeddings = self.model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        return embeddings.astype("float32")

    def build_index(self, embeddings: np.ndarray) -> None:
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(embeddings)
        logger.info("FAISS index built with %d vectors (dim=%d)", self.index.ntotal, self.dim)

    def search(self, query: str, k: int = 3) -> List[int]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q_vec = self.model.encode([query], convert_to_numpy=True).astype("float32")
        k = min(k, self.index.ntotal)
        _, indices = self.index.search(q_vec, k)
        return indices[0].tolist()

    def save(self, path: Path) -> None:
        faiss.write_index(self.index, str(path))
        logger.info("FAISS index saved to %s", path)

    def load(self, path: Path) -> None:
        self.index = faiss.read_index(str(path))
        self.dim = self.index.d
        logger.info("FAISS index loaded from %s (%d vectors)", path, self.index.ntotal)
