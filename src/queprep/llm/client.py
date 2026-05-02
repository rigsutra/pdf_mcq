import logging
import re
from typing import Any, Optional

import json5
import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: Optional[int] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout  # None = no timeout (safe for CPU-only machines)

    def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()["response"]
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out after %ss", self.timeout)
            raise
        except requests.exceptions.RequestException as e:
            logger.error("Ollama request failed: %s", e)
            raise

    def parse_json_response(self, raw: str) -> Optional[Any]:
        if not raw:
            return None
        text = raw.strip()
        # Strip markdown code fences (```json ... ``` or ``` ... ```)
        fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        # Also handle inline fences that weren't caught
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline:].strip()
            last_fence = text.rfind("```")
            if last_fence != -1:
                text = text[:last_fence].strip()
        try:
            return json5.loads(text)
        except Exception as e:
            logger.warning("JSON parse failed: %s | Raw (first 200): %s", e, raw[:200])
            return None

    def health_check(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
