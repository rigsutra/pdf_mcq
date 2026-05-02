import logging
import json
import re
from typing import Any, Callable, Optional

import json5
import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
        num_ctx: Optional[int] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.cancel_check = cancel_check
        self.num_ctx = num_ctx

    def _raise_if_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": True}
        if self.num_ctx:
            payload["options"] = {"num_ctx": self.num_ctx}
        response_parts: list[str] = []
        try:
            self._raise_if_cancelled()
            timeout = self.timeout if self.timeout is not None else (5, 30)
            with requests.post(url, json=payload, timeout=timeout, stream=True) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    self._raise_if_cancelled()
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    response_parts.append(event.get("response", ""))
                    if event.get("done"):
                        break
            self._raise_if_cancelled()
            return "".join(response_parts)
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out after %ss", self.timeout)
            raise
        except requests.exceptions.RequestException as e:
            logger.error("Ollama request failed: %s", e)
            raise

    def _extract_json_segment(self, text: str) -> str:
        # Try to extract the first top-level JSON object or array from the text.
        start = None
        stack: list[str] = []
        for i, char in enumerate(text):
            if char in "[{":
                if start is None:
                    start = i
                stack.append(char)
            elif char in "]}":
                if not stack:
                    continue
                opener = stack.pop()
                if (opener == "[" and char != "]") or (opener == "{" and char != "}"):
                    continue
                if not stack and start is not None:
                    return text[start : i + 1].strip()
        return text.strip()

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
        # Extract JSON from text if there is prose before/after it.
        text = self._extract_json_segment(text)
        try:
            return json5.loads(text)
        except Exception as e:
            logger.warning("JSON parse failed: %s | Raw (first 200): %s", e, raw[:200])
            return None

    def health_check(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout or 5)
            return resp.status_code == 200
        except Exception:
            return False
