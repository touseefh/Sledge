"""OpenAI-compatible LLM client configured for Gemini by default."""

from __future__ import annotations

import logging
import random
import time
from typing import Callable, Protocol

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from app.config import AppConfig
from app.exceptions import (
    LLMAuthenticationError,
    LLMClientError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


class ExtractionLLMClient(Protocol):
    def extract_raw_json(self, document_text: str) -> str: ...


class OpenAICompatibleLLMClient:
    """Communicates with Gemini (or any OpenAI-compatible provider) via the OpenAI SDK."""

    def __init__(
        self,
        config: AppConfig,
        *,
        client: OpenAI | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._sleep_fn = sleep_fn
        # Disable SDK retries so our bounded backoff policy is the single source of truth.
        self._client = client or OpenAI(
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            timeout=config.llm_timeout,
            max_retries=0,
        )

    def _backoff_delay(self, attempt: int) -> float:
        return min(8.0, 0.75 * (2**attempt)) + random.uniform(0.0, 0.25)

    def _retry_or_raise(
        self,
        attempt: int,
        max_attempts: int,
        log_msg: str,
        exc: Exception,
        final_error: LLMClientError,
    ) -> None:
        logger.warning("%s: model=%s attempt=%d/%d", log_msg, self._config.llm_model, attempt + 1, max_attempts)
        if attempt < max_attempts - 1:
            self._sleep_fn(self._backoff_delay(attempt))
            return
        raise final_error from exc

    def _call_completion(self, messages: list[dict[str, str]], *, use_json_mode: bool) -> str:
        kwargs: dict[str, object] = {
            "model": self._config.llm_model,
            "messages": messages,
            "temperature": 0.0,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self._client.chat.completions.create(**kwargs)
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMResponseError("LLM returned no choices in the response.")
        content = getattr(choices[0].message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("LLM returned an empty response content.")
        return content

    def extract_raw_json(self, document_text: str) -> str:
        """Request structured JSON extraction with bounded retries on transient errors."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(document_text)},
        ]
        max_attempts = self._config.llm_max_retries + 1
        use_json_mode = True

        for attempt in range(max_attempts):
            started = time.monotonic()
            try:
                content = self._call_completion(messages, use_json_mode=use_json_mode)
                elapsed_ms = (time.monotonic() - started) * 1000.0
                logger.info(
                    "LLM extraction succeeded: model=%s attempt=%d/%d elapsed_ms=%.0f",
                    self._config.llm_model,
                    attempt + 1,
                    max_attempts,
                    elapsed_ms,
                )
                return content
            except AuthenticationError as exc:
                raise LLMAuthenticationError(
                    "LLM provider rejected the API key (authentication failed). "
                    "Verify LLM_API_KEY and LLM_BASE_URL."
                ) from exc
            except BadRequestError as exc:
                msg = str(exc).lower()
                if use_json_mode and ("response_format" in msg or "json_object" in msg):
                    logger.warning("Provider rejected response_format=json_object; retrying once without it.")
                    use_json_mode = False
                    continue
                raise LLMClientError(f"LLM request rejected by provider (HTTP 400): {exc}") from exc
            except RateLimitError as exc:
                self._retry_or_raise(
                    attempt, max_attempts, "LLM rate limit hit", exc,
                    LLMRateLimitError("LLM rate limit exceeded after retrying. Please try again later."),
                )
            except APITimeoutError as exc:
                self._retry_or_raise(
                    attempt, max_attempts, f"LLM request timed out ({self._config.llm_timeout:.1f}s)", exc,
                    LLMTimeoutError(f"LLM request timed out after {max_attempts} attempt(s) (timeout={self._config.llm_timeout}s)."),
                )
            except APIConnectionError as exc:
                self._retry_or_raise(
                    attempt, max_attempts, "LLM connection error", exc,
                    LLMClientError("Failed to connect to the LLM endpoint after retrying. Check network connectivity and LLM_BASE_URL."),
                )
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status is not None and 500 <= status < 600:
                    self._retry_or_raise(
                        attempt, max_attempts, f"LLM server error HTTP {status}", exc,
                        LLMClientError(f"LLM provider returned server error (HTTP {status}) after retrying."),
                    )
                    continue
                raise LLMClientError(f"LLM provider returned unexpected error (HTTP {status}): {exc}") from exc
            except APIError as exc:
                raise LLMClientError(f"LLM API error: {exc}") from exc

        raise LLMClientError(f"LLM extraction failed after {max_attempts} attempt(s).")
