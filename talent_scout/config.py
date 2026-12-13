"""Environment-driven configuration. Secrets are read from env only and never printed."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str = field(default="", repr=False)
    adzuna_app_key: str = field(default="", repr=False)
    llm_provider: str = "nvidia"
    llm_model: str = "nvidia/nemotron-3-ultra"
    llm_fallback_model: str = ""          # optional second model tried on malformed output
    http_timeout_s: float = 15.0
    http_max_retries: int = 3             # network retries per request
    http_backoff_base_s: float = 1.0      # exponential: base * 2**attempt
    batch_size: int = 40                  # postings per LLM analysis batch
    min_relevant: int = 15                # evidence-sufficiency threshold
    max_broaden_retries: int = 2          # hard cap required by the assessment
    max_clarification_rounds: int = 2
    max_tool_calls_per_round: int = 6
    max_pages_per_call: int = 4
    require_plan_approval: bool = False   # optional second interrupt

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
            llm_provider=os.getenv("LLM_PROVIDER", "nvidia").lower(),
            llm_model=os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra"),
            llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", ""),
            batch_size=_int("SCOUT_BATCH_SIZE", 40),
            min_relevant=_int("SCOUT_MIN_RELEVANT", 15),
            max_clarification_rounds=_int("SCOUT_MAX_CLARIFICATION_ROUNDS", 2),
            require_plan_approval=_bool("SCOUT_REQUIRE_PLAN_APPROVAL", False),
        )
