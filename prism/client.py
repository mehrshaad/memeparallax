from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from prism.schema import extract_json, response_format

if TYPE_CHECKING:
    from prism.settings import Config

REFUSAL_RE = re.compile(r"I can't|I cannot|I'm unable|not able to assist|against my guidelines", re.IGNORECASE)
RETRYABLE_STATUS = {408, 429, 502, 503}


class _RetryableError(Exception):
    pass


@dataclass
class CallResult:
    status: str
    content: str | None
    parsed: dict | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    provider: str | None
    gen_id: str | None
    latency_s: float
    error: str | None


def _mentions_response_format(exc: openai.APIStatusError) -> bool:
    text = str(exc).lower()
    return "response_format" in text or "json_schema" in text


def _failure(status: str, error: str, start: float) -> CallResult:
    return CallResult(
        status=status,
        content=None,
        parsed=None,
        prompt_tokens=None,
        completion_tokens=None,
        cost_usd=None,
        provider=None,
        gen_id=None,
        latency_s=time.monotonic() - start,
        error=error,
    )


class OpenRouterClient:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self._client = openai.OpenAI(
            base_url=cfg.api.base_url,
            api_key=os.environ[cfg.api.api_key_env],
            default_headers={"X-OpenRouter-Title": cfg.api.title},
            timeout=cfg.api.timeout_s,
            max_retries=0,
        )

    def _create(self, **kwargs):
        @retry(
            retry=retry_if_exception_type(_RetryableError),
            stop=stop_after_attempt(self.cfg.api.max_retries),
            wait=wait_exponential(multiplier=self.cfg.api.backoff_base_s),
            reraise=True,
        )
        def _attempt():
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.APIStatusError as exc:
                if exc.status_code in RETRYABLE_STATUS:
                    raise _RetryableError(str(exc)) from exc
                raise
            except (openai.APITimeoutError, openai.APIConnectionError) as exc:
                raise _RetryableError(str(exc)) from exc

        return _attempt()

    def chat(
        self,
        model: str,
        messages: list,
        *,
        structured: bool,
        provider: dict | None,
        temperature: float,
        seed: int | None,
        max_tokens: int,
        schema: dict | None = None,
        extra_body: dict | None = None,
    ) -> CallResult:
        start = time.monotonic()
        kwargs: dict = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            kwargs["seed"] = seed
        body = dict(extra_body or {})
        if provider is not None:
            body["provider"] = provider
        if body:
            kwargs["extra_body"] = body

        resp_format = response_format(schema) if structured else None
        try:
            call_kwargs = dict(kwargs)
            if resp_format is not None:
                call_kwargs["response_format"] = resp_format
            resp = self._create(**call_kwargs)
        except openai.APIStatusError as exc:
            if exc.status_code == 403:
                return _failure("refused_403", str(exc), start)
            if exc.status_code == 400 and resp_format is not None and _mentions_response_format(exc):
                try:
                    resp = self._create(**kwargs)
                except openai.APIStatusError as exc2:
                    return _failure("error", str(exc2), start)
            else:
                return _failure("error", str(exc), start)
        except Exception as exc:
            return _failure("error", str(exc), start)

        latency = time.monotonic() - start
        dump = resp.model_dump()
        content = resp.choices[0].message.content
        parsed = extract_json(content)
        if parsed is not None:
            status = "ok"
        elif content and REFUSAL_RE.search(content):
            status = "refused_text"
        else:
            status = "parse_error"

        usage = dump.get("usage") or {}
        return CallResult(
            status=status,
            content=content,
            parsed=parsed,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=usage.get("cost"),
            provider=dump.get("provider"),
            gen_id=dump.get("id"),
            latency_s=latency,
            error=None,
        )
