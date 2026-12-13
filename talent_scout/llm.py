"""LLM construction and a resilient structured-output helper."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from .adzuna import AdzunaClient
from .config import Settings
from .logging_setup import log_event


class StructuredOutputError(Exception):
    """Raised when every model/attempt returned malformed structured output."""


def get_llm(settings: Settings, model: str | None = None):
    model = model or settings.llm_model
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0, timeout=60, max_retries=2)
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0, timeout=60, max_retries=2)
    if settings.llm_provider == "nvidia":
        from langchain_openai import ChatOpenAI
        # NVIDIA Nemotron 3 Ultra via OpenAI-compatible API
        base_url = os.getenv("NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1")
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY is required when using nvidia provider")
        return ChatOpenAI(
            model=model,
            temperature=0,
            timeout=60,
            max_retries=2,
            base_url=base_url,
            api_key=api_key,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER '{settings.llm_provider}' (use anthropic, openai, or nvidia)")


def invoke_structured(llms: list, schema, messages: list, *, retries: int = 1):
    """Try each model up to retries+1 times; feed validation errors back to the model on retry."""
    last: Exception | None = None
    for idx, llm in enumerate(llms):
        msgs = list(messages)
        for attempt in range(retries + 1):
            try:
                out = llm.with_structured_output(schema).invoke(msgs)
                if isinstance(out, schema):
                    return out
                if isinstance(out, dict):
                    return schema.model_validate(out)
                raise ValueError(f"unexpected output type {type(out).__name__}")
            except Exception as e:  # malformed output, validation error, transient provider error
                last = e
                log_event("llm_structured_retry", schema=schema.__name__, model_idx=idx, attempt=attempt,
                          error=type(e).__name__)
                msgs = list(messages) + [HumanMessage(
                    f"Your previous reply was invalid ({str(e)[:200]}). Reply again with valid structured output only.")]
    raise StructuredOutputError(f"{schema.__name__}: {type(last).__name__}: {str(last)[:200]}")


@dataclass
class Deps:
    """Injected dependencies: swap in fakes for tests, no paid calls needed."""
    llm: Any
    adzuna: Any
    settings: Settings = field(default_factory=Settings)
    fallback_llm: Any = None
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    synthetic: bool = False

    def structured(self, schema, messages):
        llms = [self.llm] + ([self.fallback_llm] if self.fallback_llm else [])
        return invoke_structured(llms, schema, messages)


def build_default_deps(settings: Settings | None = None) -> Deps:
    s = settings or Settings.from_env()
    client = AdzunaClient(s.adzuna_app_id, s.adzuna_app_key, timeout=s.http_timeout_s,
                          max_retries=s.http_max_retries, backoff_base=s.http_backoff_base_s)
    fb = get_llm(s, s.llm_fallback_model) if s.llm_fallback_model else None
    return Deps(llm=get_llm(s), adzuna=client, settings=s, fallback_llm=fb)
