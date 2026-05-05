import json
import json5
import logging
import re
import time
from threading import Lock
from typing import Any, Callable, List, Optional, Protocol

import requests
from cerebras.cloud.sdk import Cerebras


class RateLimitTracker:
    """Sliding-window counter for RPM / RPD with 429 cooldown tracking."""

    def __init__(self, rpm_limit: int = 20, rpd_limit: int = 1_000):
        self.rpm_limit = rpm_limit
        self.rpd_limit = rpd_limit
        self._lock = Lock()
        self._minute_start = time.monotonic()
        self._minute_count = 0
        self._day_start = time.monotonic()
        self._day_count = 0
        self._cooldown_until: float = 0.0
        self._hit_count: int = 0
        self._last_metric: Optional[str] = None
        self._google_limit: Optional[int] = None

    def record(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now - self._minute_start >= 60:
                self._minute_start = now
                self._minute_count = 0
            if now - self._day_start >= 86_400:
                self._day_start = now
                self._day_count = 0
            self._minute_count += 1
            self._day_count += 1

    def record_rate_limited(self, details: dict) -> None:
        with self._lock:
            retry_after = details.get("retry_after", 60.0)
            self._cooldown_until = time.monotonic() + retry_after
            self._hit_count += 1
            if details.get("metric"):
                self._last_metric = details["metric"]
            if details.get("google_limit"):
                self._google_limit = details["google_limit"]

    def stats(self) -> dict:
        with self._lock:
            now = time.monotonic()
            reset_in = max(0, round(60 - (now - self._minute_start)))
            cooldown = max(0.0, self._cooldown_until - now)
            return {
                "rpm_used": self._minute_count,
                "rpm_limit": self.rpm_limit,
                "rpd_used": self._day_count,
                "rpd_limit": self.rpd_limit,
                "rpm_reset_seconds": reset_in,
                "rate_limited": cooldown > 0,
                "cooldown_seconds": round(cooldown),
                "hit_count": self._hit_count,
                "quota_metric": self._last_metric,
                "google_limit": self._google_limit,
            }


gemini_tracker = RateLimitTracker(rpm_limit=20, rpd_limit=1_000)


logger = logging.getLogger(__name__)


def _parse_429_details(text: str) -> dict:
    """Parse Gemini 429 body for retry-after, quota metric, and Google-reported limit."""
    retry_after = 60.0
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        retry_after = float(m.group(1))

    metric = None
    m2 = re.search(r"metric:\s+[\w./]*/(\w+)", text)
    if m2:
        metric = m2.group(1)

    google_limit = None
    m3 = re.search(r"limit:\s*(\d+)", text)
    if m3:
        google_limit = int(m3.group(1))

    return {"retry_after": retry_after, "metric": metric, "google_limit": google_limit}


def _log_request_exception(provider: str, exc: requests.exceptions.RequestException) -> None:
    response = getattr(exc, "response", None)
    if response is not None:
        logger.error(
            "%s request failed: %s | Response: %s",
            provider,
            exc,
            response.text[:500],
        )
        return
    logger.error("%s request failed: %s", provider, exc)


class LLMClient(Protocol):
    model: str
    timeout: Optional[int]

    def generate(self, prompt: str) -> str:
        ...

    def parse_json_response(self, raw: str) -> Optional[Any]:
        ...

    def health_check(self) -> bool:
        ...


class RateLimitedLLMClient:
    def __init__(self, client: LLMClient, min_interval_seconds: float):
        self.client = client
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_request_started_at = 0.0
        self._lock = Lock()

    @property
    def model(self) -> str:
        return self.client.model

    @property
    def timeout(self) -> Optional[int]:
        return self.client.timeout

    @timeout.setter
    def timeout(self, value: Optional[int]) -> None:
        self.client.timeout = value

    def generate(self, prompt: str) -> str:
        with self._lock:
            elapsed = time.monotonic() - self._last_request_started_at
            wait_seconds = self.min_interval_seconds - elapsed
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            self._last_request_started_at = time.monotonic()
        return self.client.generate(prompt)

    def parse_json_response(self, raw: str) -> Optional[Any]:
        return self.client.parse_json_response(raw)

    def health_check(self) -> bool:
        return self.client.health_check()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)


class ModelFailoverClient:
    """Automatically rotates through models when rate limits are hit."""

    def __init__(self, models: List[str], settings, cancel_check=None):
        self.models = [m for m in models if m]
        if not self.models:
            raise ValueError("llm_model_pool must contain at least one model")
        self.settings = settings
        self.cancel_check = cancel_check
        self.current_idx = 0
        self._clients: dict[str, LLMClient] = {}
        self._rate_limited_until: dict[str, float] = {}

    def _get_client(self, model: str) -> LLMClient:
        if model not in self._clients:
            self._clients[model] = create_llm_client(
                self.settings, self.cancel_check, model=model
            )
        return self._clients[model]

    @property
    def model(self) -> str:
        return self.models[self.current_idx]

    @property
    def timeout(self) -> Optional[int]:
        return self._get_client(self.model).timeout

    @timeout.setter
    def timeout(self, value: Optional[int]) -> None:
        for client in self._clients.values():
            try:
                client.timeout = value
            except Exception:
                pass
        self.settings.llm_timeout_seconds = value

    def _advance_index(self) -> None:
        self.current_idx = (self.current_idx + 1) % len(self.models)

    @property
    def api_key(self) -> Optional[str]:
        return getattr(self._get_client(self.model), "api_key", None)

    @property
    def base_url(self) -> Optional[str]:
        return getattr(self._get_client(self.model), "base_url", None)

    def generate(self, prompt: str) -> str:
        attempts = 0
        while attempts < len(self.models):
            model = self.models[self.current_idx]
            if model in self._rate_limited_until and time.time() < self._rate_limited_until[model]:
                self._advance_index()
                attempts += 1
                continue

            try:
                client = self._get_client(model)
                return client.generate(prompt)
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "rate limit" in error_msg:
                    self._rate_limited_until[model] = time.time() + 60
                    logger.warning("Model %s rate limited. Switching to next model.", model)
                    self._advance_index()
                    attempts += 1
                    time.sleep(5)
                else:
                    logger.warning("Model %s failed: %s. Switching to next model.", model, e)
                    self._advance_index()
                    attempts += 1

        raise RuntimeError(
            f"All {len(self.models)} models failed or were rate limited. "
            f"Models: {self.models}"
        )

    def parse_json_response(self, raw: str) -> Optional[Any]:
        client = self._get_client(self.models[self.current_idx])
        return client.parse_json_response(raw)

    def health_check(self) -> bool:
        return any(self._get_client(model).health_check() for model in self.models)


class JsonResponseMixin:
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


class OllamaClient(JsonResponseMixin):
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

        if "qwen" in self.model.lower():
            payload["response_format"] = {"type": "json_object"}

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
            _log_request_exception("Ollama", e)
            raise

    def health_check(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout or 5)
            return resp.status_code == 200
        except Exception:
            return False


class OpenAICompatClient(JsonResponseMixin):
    """
    Client for OpenAI-compatible chat-completions providers.

    Works with OpenAI, OpenRouter, Gemini's OpenAI-compatible endpoint, and
    custom /chat/completions or /v1/chat/completions servers.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "dummy",
        timeout: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
        max_tokens: Optional[int] = None,
        extra_headers: Optional[dict[str, str]] = None,
        token_limit_param: str = "max_tokens",
        provider_name: str = "OpenAI-compatible",
        on_request: Optional[Callable[[], None]] = None,
        on_rate_limited: Optional[Callable[[dict], None]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.cancel_check = cancel_check
        self.max_tokens = max_tokens
        self.extra_headers = extra_headers or {}
        self.token_limit_param = token_limit_param
        self.provider_name = provider_name
        self.on_request = on_request
        self.on_rate_limited = on_rate_limited

    def _raise_if_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def _endpoint(self, path: str) -> str:
        base = self.base_url.rstrip("/")
        path = path.strip("/")

        if base.endswith("/chat/completions"):
            chat_base = base.removesuffix("/chat/completions")
            return base if path == "chat/completions" else f"{chat_base}/{path}"

        if (
            re.search(r"/v\d+(?:beta)?$", base)
            or base.endswith("/api/v1")
            or base.endswith("/openai")
        ):
            return f"{base}/{path}"

        return f"{base}/v1/{path}"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def generate(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.max_tokens:
            payload[self.token_limit_param] = self.max_tokens

        try:
            self._raise_if_cancelled()
            # Count every attempt so the tracker reflects real usage
            if self.on_request:
                self.on_request()
            timeout = self.timeout if self.timeout is not None else (10, 120)
            resp = requests.post(
                self._endpoint("chat/completions"),
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
            # On 429 parse details, sleep, then re-raise for caller's retry logic
            if resp.status_code == 429:
                details = _parse_429_details(resp.text)
                retry_secs = details["retry_after"]
                logger.warning(
                    "%s rate limited (quota: %s, limit: %s) — sleeping %.1fs",
                    self.provider_name,
                    details.get("metric") or "unknown",
                    details.get("google_limit") or "?",
                    retry_secs,
                )
                if self.on_rate_limited:
                    self.on_rate_limited(details)
                time.sleep(retry_secs + 1)
            resp.raise_for_status()
            self._raise_if_cancelled()
            data = resp.json()
        except requests.exceptions.Timeout:
            logger.error("%s request timed out after %ss", self.provider_name, self.timeout)
            raise
        except requests.exceptions.RequestException as e:
            _log_request_exception(self.provider_name, e)
            raise

        try:
            message = data["choices"][0]["message"]
            content = message.get("content", "")
            if isinstance(content, list):
                return "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content or ""
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Unexpected OpenAI-compatible response shape: {data}") from e

    def health_check(self) -> bool:
        try:
            resp = requests.get(
                self._endpoint("models"),
                headers=self._headers(),
                timeout=self.timeout or 5,
            )
            return 200 <= resp.status_code < 300
        except Exception:
            return False


class AnthropicClient(JsonResponseMixin):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
        max_tokens: Optional[int] = None,
        anthropic_version: str = "2023-06-01",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.cancel_check = cancel_check
        self.max_tokens = max_tokens or 4096
        self.anthropic_version = anthropic_version

    def _raise_if_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def _endpoint(self, path: str) -> str:
        base = self.base_url.rstrip("/")
        if re.search(r"/v\d+$", base):
            return f"{base}/{path.strip('/')}"
        return f"{base}/v1/{path.strip('/')}"

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }

        try:
            self._raise_if_cancelled()
            timeout = self.timeout if self.timeout is not None else (10, 120)
            resp = requests.post(
                self._endpoint("messages"),
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
            resp.raise_for_status()
            self._raise_if_cancelled()
            data = resp.json()
        except requests.exceptions.Timeout:
            logger.error("Anthropic request timed out after %ss", self.timeout)
            raise
        except requests.exceptions.RequestException as e:
            _log_request_exception("Anthropic", e)
            raise

        try:
            content = data["content"]
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        except (KeyError, TypeError) as e:
            raise RuntimeError(f"Unexpected Anthropic response shape: {data}") from e

    def health_check(self) -> bool:
        try:
            resp = requests.get(
                self._endpoint("models"),
                headers=self._headers(),
                timeout=self.timeout or 5,
            )
            return 200 <= resp.status_code < 300
        except Exception:
            return False


class CerebrasClient(JsonResponseMixin):
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        cancel_check: Optional[Callable[[], None]] = None,
        max_tokens: Optional[int] = None,
    ):
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.cancel_check = cancel_check
        self.max_tokens = max_tokens
        self.client = Cerebras(api_key=api_key, base_url=base_url, timeout=timeout)

    def _raise_if_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def generate(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens

        response = self.client.chat.completions.create(**payload)
        choices = getattr(response, "choices", None)
        if choices:
            first_choice = choices[0]
            message = getattr(first_choice, "message", None)
            if message is not None:
                content = getattr(message, "content", None)
                if content is not None:
                    return content
        return str(response)

    def health_check(self) -> bool:
        return bool(self.api_key)


def _timeout(settings) -> Optional[int]:
    if settings.llm_timeout_seconds is not None:
        return settings.llm_timeout_seconds
    return settings.ollama_timeout_seconds


def _max_tokens(settings) -> Optional[int]:
    return settings.llm_max_tokens


def _model(settings, backend: str) -> str:
    if settings.llm_model:
        return settings.llm_model
    if backend in {"ollama", "openai_compat"}:
        return settings.ollama_model
    raise ValueError(
        f"QUEPREP_LLM_MODEL must be set when QUEPREP_LLM_BACKEND={backend}. "
        "Use the exact model id from your provider."
    )


def _api_key(value: Optional[str], names: str) -> str:
    if value:
        return value
    raise ValueError(f"Set one of these API key environment variables: {names}")


def _with_rate_limit(client: LLMClient, min_interval_seconds: float) -> LLMClient:
    if min_interval_seconds <= 0:
        return client
    return RateLimitedLLMClient(client, min_interval_seconds)


def create_llm_client(settings, cancel_check=None, model: Optional[str] = None) -> LLMClient:
    """Factory that returns the client selected by QUEPREP_LLM_BACKEND."""
    if model is not None:
        settings.llm_model = model

    model_pool = getattr(settings, "llm_model_pool", None)
    if model is None and model_pool and "," in model_pool:
        models = [m.strip() for m in model_pool.split(",") if m.strip()]
        if not models:
            raise ValueError("QUEPREP_LLM_MODEL_POOL must contain at least one model")
        logger.info("Creating failover client with %d models: %s", len(models), models)
        return _with_rate_limit(
            ModelFailoverClient(models, settings, cancel_check),
            settings.llm_min_request_interval_seconds,
        )

    backend = settings.llm_backend.lower()
    timeout = _timeout(settings)
    max_tokens = _max_tokens(settings)
    min_interval = settings.llm_min_request_interval_seconds

    if backend == "ollama":
        logger.info("LLM backend: ollama -> %s", settings.ollama_base_url)
        client = OllamaClient(
            base_url=settings.ollama_base_url,
            model=_model(settings, backend),
            timeout=timeout,
            cancel_check=cancel_check,
            num_ctx=settings.ollama_num_ctx,
        )
        return _with_rate_limit(client, min_interval)

    if backend == "openai_compat":
        if not settings.llm_api_url:
            raise ValueError(
                "QUEPREP_LLM_API_URL must be set when QUEPREP_LLM_BACKEND=openai_compat."
            )
        logger.info("LLM backend: openai_compat -> %s", settings.llm_api_url)
        client = OpenAICompatClient(
            base_url=settings.llm_api_url,
            model=_model(settings, backend),
            api_key=settings.llm_api_key or "dummy",
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            provider_name="OpenAI-compatible",
        )
        return _with_rate_limit(client, min_interval)

    if backend == "openai":
        logger.info("LLM backend: openai -> %s", settings.openai_base_url)
        client = OpenAICompatClient(
            base_url=settings.openai_base_url,
            model=_model(settings, backend),
            api_key=_api_key(
                settings.openai_api_key or settings.llm_api_key,
                "QUEPREP_OPENAI_API_KEY or OPENAI_API_KEY",
            ),
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            token_limit_param="max_completion_tokens",
            provider_name="OpenAI",
        )
        return _with_rate_limit(client, min_interval)

    if backend == "openrouter":
        extra_headers = {}
        if settings.openrouter_site_url:
            extra_headers["HTTP-Referer"] = settings.openrouter_site_url
        if settings.openrouter_app_name:
            extra_headers["X-Title"] = settings.openrouter_app_name

        logger.info("LLM backend: openrouter -> %s", settings.openrouter_base_url)
        client = OpenAICompatClient(
            base_url=settings.openrouter_base_url,
            model=_model(settings, backend),
            api_key=_api_key(
                settings.openrouter_api_key or settings.llm_api_key,
                "QUEPREP_OPENROUTER_API_KEY or OPENROUTER_API_KEY",
            ),
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            extra_headers=extra_headers,
            provider_name="OpenRouter",
        )
        return _with_rate_limit(client, min_interval)

    if backend == "gemini":
        logger.info("LLM backend: gemini -> %s", settings.gemini_base_url)
        client = OpenAICompatClient(
            base_url=settings.gemini_base_url,
            model=_model(settings, backend),
            api_key=_api_key(
                settings.gemini_api_key or settings.google_api_key or settings.llm_api_key,
                "QUEPREP_GEMINI_API_KEY, GEMINI_API_KEY, QUEPREP_GOOGLE_API_KEY, or GOOGLE_API_KEY",
            ),
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            token_limit_param="max_tokens",
            provider_name="Gemini",
            on_request=gemini_tracker.record,
            on_rate_limited=gemini_tracker.record_rate_limited,
        )
        return _with_rate_limit(client, min_interval)

    if backend == "cerebras":
        logger.info(
            "LLM backend: cerebras -> %s",
            settings.cerebras_base_url or "Cerebras default endpoint",
        )
        client = CerebrasClient(
            model=_model(settings, backend),
            api_key=_api_key(
                settings.cerebras_api_key or settings.llm_api_key,
                "QUEPREP_CEREBRAS_API_KEY or CEREBRAS_API_KEY",
            ),
            base_url=settings.cerebras_base_url,
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
        )
        return _with_rate_limit(client, min_interval)

    if backend in {"anthropic", "claude"}:
        logger.info("LLM backend: anthropic -> %s", settings.anthropic_base_url)
        client = AnthropicClient(
            base_url=settings.anthropic_base_url,
            model=_model(settings, backend),
            api_key=_api_key(
                settings.anthropic_api_key or settings.claude_api_key or settings.llm_api_key,
                "QUEPREP_ANTHROPIC_API_KEY, ANTHROPIC_API_KEY, "
                "QUEPREP_CLAUDE_API_KEY, or CLAUDE_API_KEY",
            ),
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            anthropic_version=settings.anthropic_version,
        )
        return _with_rate_limit(client, min_interval)

    if backend == "krutrim":
        logger.info("LLM backend: krutrim -> %s", settings.krutrim_base_url)
        client = OpenAICompatClient(
            base_url=settings.krutrim_base_url,
            model=_model(settings, backend),
            api_key=_api_key(
                settings.krutrim_api_key or settings.llm_api_key,
                "QUEPREP_KRUTRIM_API_KEY, KRUTRIM_CLOUD_API_KEY, or KRUTRIM_API_KEY",
            ),
            timeout=timeout,
            cancel_check=cancel_check,
            max_tokens=max_tokens,
            provider_name="Krutrim",
        )
        return _with_rate_limit(client, min_interval)

    raise ValueError(f"Unsupported QUEPREP_LLM_BACKEND={settings.llm_backend!r}")
