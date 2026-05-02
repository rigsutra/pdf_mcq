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


class OpenAICompatClient:
    """
    Client for any OpenAI-compatible /v1/chat/completions endpoint.
    Use when QUEPREP_LLM_BACKEND=openai_compat, e.g. Colab + ngrok.

    Quick Colab setup — paste into a cell and run:

        !curl -fsSL https://ollama.com/install.sh | sh
        import subprocess, time
        subprocess.Popen(["ollama", "serve"])
        time.sleep(3)
        !ollama pull qwen2.5:3b

        !pip install -q pyngrok
        from pyngrok import ngrok
        tunnel = ngrok.connect(11434, bind_tls=True)
        print("Add these to your local .env:")
        print(f"QUEPREP_LLM_BACKEND=openai_compat")
        print(f"QUEPREP_LLM_API_URL={tunnel.public_url}")
        print("QUEPREP_LLM_API_KEY=dummy")
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "dummy",
        timeout: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
        num_ctx: Optional[int] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.cancel_check = cancel_check
        self.num_ctx = num_ctx

    def _raise_if_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        if self.num_ctx:
            payload["max_tokens"] = self.num_ctx

        response_parts: list[str] = []
        try:
            self._raise_if_cancelled()
            timeout = self.timeout if self.timeout is not None else (10, 120)
            with requests.post(url, json=payload, headers=headers, timeout=timeout, stream=True) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    self._raise_if_cancelled()
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                        delta = event["choices"][0].get("delta", {})
                        response_parts.append(delta.get("content", ""))
                    except (KeyError, json.JSONDecodeError):
                        continue
            self._raise_if_cancelled()
            return "".join(response_parts)
        except requests.exceptions.Timeout:
            logger.error("OpenAI-compat request timed out after %ss", self.timeout)
            raise
        except requests.exceptions.RequestException as e:
            logger.error("OpenAI-compat request failed: %s", e)
            raise

    def parse_json_response(self, raw: str) -> Optional[Any]:
        if not raw:
            return None
        text = raw.strip()
        fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline:].strip()
            last_fence = text.rfind("```")
            if last_fence != -1:
                text = text[:last_fence].strip()
        text = self._extract_json_segment(text)
        try:
            return json5.loads(text)
        except Exception as e:
            logger.warning("JSON parse failed: %s | Raw (first 200): %s", e, raw[:200])
            return None

    def _extract_json_segment(self, text: str) -> str:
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
                    return text[start: i + 1].strip()
        return text.strip()

    def health_check(self) -> bool:
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            resp = requests.get(f"{self.base_url}/v1/models", headers=headers, timeout=self.timeout or 5)
            return resp.status_code == 200
        except Exception:
            return False


def create_llm_client(settings, cancel_check=None):
    """Factory — returns the right client based on QUEPREP_LLM_BACKEND."""
    if settings.llm_backend == "openai_compat":
        if not settings.llm_api_url:
            raise ValueError(
                "QUEPREP_LLM_API_URL must be set when QUEPREP_LLM_BACKEND=openai_compat. "
                "Set it to your Colab/ngrok tunnel URL."
            )
        logger.info("LLM backend: openai_compat → %s", settings.llm_api_url)
        return OpenAICompatClient(
            base_url=settings.llm_api_url,
            model=settings.ollama_model,
            api_key=settings.llm_api_key,
            timeout=settings.ollama_timeout_seconds,
            cancel_check=cancel_check,
            num_ctx=settings.ollama_num_ctx,
        )
    logger.info("LLM backend: ollama → %s", settings.ollama_base_url)
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout_seconds,
        cancel_check=cancel_check,
        num_ctx=settings.ollama_num_ctx,
    )
