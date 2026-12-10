"""Runtime configuration, read from environment variables (and an optional .env file).

Generation settings are held constant across the Baseline and TechLab conditions so that
explicit learner state is the only intended difference between them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:  # optional dependency; the app still works with plain environment variables
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return int(value)


@dataclass
class Settings:
    # Provider: "gemini" (default) or "mock" (offline, deterministic; for tests and UI dry runs only).
    provider: str = field(default_factory=lambda: os.getenv("TECHLAB_LLM", "gemini").lower())
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

    # Model used for the learner, state tracker and feedback (identical in both conditions).
    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    # Model used by the automatic judge / feedback auditor. Can be set to a different model to reduce self-preference bias.
    judge_model: str = field(default_factory=lambda: os.getenv("GEMINI_JUDGE_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))

    learner_temperature: float = field(default_factory=lambda: _env_float("TECHLAB_LEARNER_TEMPERATURE", 0.7))
    tool_temperature: float = field(default_factory=lambda: _env_float("TECHLAB_TOOL_TEMPERATURE", 0.0))
    max_output_tokens: int = field(default_factory=lambda: _env_int("TECHLAB_MAX_OUTPUT_TOKENS", 8192) or 8192)
    # Thinking models reason before answering. A budget of 0 disables thinking (lower latency/cost) on models
    # that allow it; models that reject a budget automatically fall back to their default. Empty = model default.
    # Thinking tokens count against max_output_tokens; an empty MAX_TOKENS reply is retried with a doubled limit.
    thinking_budget: Optional[int] = field(default_factory=lambda: _env_int("GEMINI_THINKING_BUDGET", 0))

    # Retry policy for rate limits / transient server errors.
    max_retries: int = field(default_factory=lambda: _env_int("TECHLAB_MAX_RETRIES", 6) or 6)
    # Optional pause between calls (seconds) to stay under free-tier rate limits during experiments.
    min_call_interval: float = field(default_factory=lambda: _env_float("TECHLAB_MIN_CALL_INTERVAL", 0.0))

    # Price estimates in USD per 1M tokens (used only for the feasibility/cost metric; adjust to current pricing).
    price_input_per_m: float = field(default_factory=lambda: _env_float("TECHLAB_PRICE_INPUT_PER_M", 0.30))
    price_output_per_m: float = field(default_factory=lambda: _env_float("TECHLAB_PRICE_OUTPUT_PER_M", 2.50))

    db_path: Path = field(default_factory=lambda: Path(os.getenv("TECHLAB_DB", str(PROJECT_ROOT / "techlab.db"))))

    def cost_usd(self, prompt_tokens: int, output_tokens: int) -> float:
        return prompt_tokens / 1e6 * self.price_input_per_m + output_tokens / 1e6 * self.price_output_per_m


def get_settings() -> Settings:
    return Settings()
