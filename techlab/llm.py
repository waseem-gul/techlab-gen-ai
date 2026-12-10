"""LLM client layer.

`GeminiLLM` wraps the official `google-genai` SDK. `MockLLM` is a deterministic offline stand-in
used by the unit tests and for trying the interface without an API key; it is never used to
produce reported results.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import Settings, get_settings


class LLMError(RuntimeError):
    pass


@dataclass
class Message:
    role: str  # "user" or "model"
    text: str


@dataclass
class LLMResponse:
    text: str
    model: str
    purpose: str
    latency_ms: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0

    @property
    def billed_output_tokens(self) -> int:
        return self.output_tokens + self.thoughts_tokens


@dataclass
class CallRecord:
    purpose: str
    model: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    ok: bool
    error: Optional[str] = None


class BaseLLM:
    name = "base"

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.calls: List[CallRecord] = []
        self._listeners: List[Callable[[CallRecord], None]] = []

    def add_listener(self, fn: Callable[[CallRecord], None]) -> None:
        self._listeners.append(fn)

    def _record(self, rec: CallRecord) -> None:
        self.calls.append(rec)
        for fn in self._listeners:
            fn(rec)

    def generate(
        self,
        system: str,
        messages: List[Message],
        *,
        purpose: str,
        temperature: float,
        json_mode: bool = False,
        model: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        raise NotImplementedError


# --------------------------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------------------------
class GeminiLLM(BaseLLM):
    name = "gemini"
    # Shared across instances so the experiment runner's threads respect one global call interval.
    _throttle_lock = threading.Lock()
    _last_call = 0.0

    def __init__(self, settings: Optional[Settings] = None):
        super().__init__(settings)
        if not self.settings.api_key:
            raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key, or set TECHLAB_LLM=mock.")
        from google import genai  # imported lazily so the mock path has no SDK dependency

        self._client = genai.Client(api_key=self.settings.api_key)
        # Models that rejected a thinking budget; we stop sending one to them.
        self._no_thinking_config: set = set()

    def _config(self, system: str, temperature: float, json_mode: bool, model: str, max_tokens: int):
        from google.genai import types

        kwargs: Dict[str, Any] = dict(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        if self.settings.thinking_budget is not None and model not in self._no_thinking_config:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.settings.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    def _throttle(self) -> None:
        interval = self.settings.min_call_interval
        if interval <= 0:
            return
        with GeminiLLM._throttle_lock:
            wait = GeminiLLM._last_call + interval - time.time()
            if wait > 0:
                time.sleep(wait)
            GeminiLLM._last_call = time.time()

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        if code in (408, 429, 500, 502, 503, 504):
            return True
        text = str(exc).lower()
        return any(s in text for s in ("resource_exhausted", "unavailable", "deadline", "timeout", "overloaded"))

    def generate(self, system, messages, *, purpose, temperature, json_mode=False, model=None, meta=None):
        from google.genai import types

        model = model or self.settings.model
        contents = [types.Content(role=m.role, parts=[types.Part(text=m.text)]) for m in messages]
        max_tokens = self.settings.max_output_tokens
        last_exc: Optional[Exception] = None
        for attempt in range(self.settings.max_retries + 1):
            config = self._config(system, temperature, json_mode, model, max_tokens)
            self._throttle()
            start = time.perf_counter()
            try:
                resp = self._client.models.generate_content(model=model, contents=contents, config=config)
                latency = (time.perf_counter() - start) * 1000
                text = _response_text(resp)
                usage = resp.usage_metadata
                prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
                output_tokens = (usage.candidates_token_count or 0) if usage else 0
                thoughts = (getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0
                if not text:
                    reason = _finish_reason(resp)
                    # Thinking models can spend the whole output budget on reasoning: retry with a larger budget.
                    self._record(CallRecord(purpose, model, latency, prompt_tokens, output_tokens + thoughts, False,
                                            f"empty response (finish reason: {reason}, max_output_tokens={max_tokens})"))
                    if "MAX_TOKENS" in reason and max_tokens < MAX_OUTPUT_TOKENS_CAP and attempt < self.settings.max_retries:
                        max_tokens = min(MAX_OUTPUT_TOKENS_CAP, max_tokens * 2)
                        last_exc = LLMError(f"Empty response from {model} (finish reason: {reason})")
                        continue
                    raise _RecordedError(f"Empty response from {model} (finish reason: {reason}, max_output_tokens={max_tokens})")
                self._record(CallRecord(purpose, model, latency, prompt_tokens, output_tokens + thoughts, True))
                return LLMResponse(text, model, purpose, latency, prompt_tokens, output_tokens, thoughts)
            except Exception as exc:  # noqa: BLE001 - surface every SDK error type uniformly
                latency = (time.perf_counter() - start) * 1000
                last_exc = exc
                if not isinstance(exc, _RecordedError):
                    self._record(CallRecord(purpose, model, latency, 0, 0, False, str(exc)[:300]))
                if (getattr(exc, "code", None) == 400 and "thinking" in str(exc).lower()
                        and model not in self._no_thinking_config and attempt < self.settings.max_retries):
                    self._no_thinking_config.add(model)  # model does not accept a thinking budget: use its default
                    continue
                retryable = self._is_retryable(exc) or isinstance(exc, LLMError)
                if not retryable or attempt == self.settings.max_retries:
                    break
                delay = min(60.0, 2.0 * (2 ** attempt)) + random.uniform(0, 1.0)
                retry_hint = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
                if retry_hint:
                    delay = max(delay, float(retry_hint.group(1)) + 1.0)
                time.sleep(delay)
        raise LLMError(f"Gemini call failed for purpose '{purpose}': {last_exc}") from last_exc


class _RecordedError(LLMError):
    """An LLMError whose failed call has already been logged."""


MAX_OUTPUT_TOKENS_CAP = 32768


def _response_text(resp: Any) -> str:
    """Concatenate the answer's text parts, skipping thought parts (avoids the SDK's thought_signature warning)."""
    try:
        parts = resp.candidates[0].content.parts or []
    except (AttributeError, IndexError, TypeError):
        return ""
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()


def _finish_reason(resp: Any) -> str:
    try:
        return str(resp.candidates[0].finish_reason)
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------------------------
# Offline mock
# --------------------------------------------------------------------------------------------
class MockLLM(BaseLLM):
    """Deterministic, rule-based stand-in. Behaviour is driven by the `meta` dict that the
    pipeline passes alongside every prompt (the real model ignores `meta`)."""

    name = "mock"

    def generate(self, system, messages, *, purpose, temperature, json_mode=False, model=None, meta=None):
        meta = meta or {}
        start = time.perf_counter()
        handler = getattr(self, "_mock_" + purpose.split(":")[0], None)
        text = handler(meta) if handler else "{}"
        latency = (time.perf_counter() - start) * 1000 + 1.0
        prompt_tokens = sum(len(m.text) for m in messages) // 4 + len(system) // 4
        output_tokens = len(text) // 4
        model = model or "mock"
        self._record(CallRecord(purpose, model, latency, prompt_tokens, output_tokens, True))
        return LLMResponse(text, model, purpose, latency, prompt_tokens, output_tokens)

    @staticmethod
    def _mock_learner(meta: Dict[str, Any]) -> str:
        teacher = meta.get("teacher_text", "")
        name = meta.get("profile_name", "I")
        unknown = meta.get("unknown_terms_in_turn") or []
        if unknown:
            return f"Wait, what does '{unknown[0]}' mean? I haven't learned that yet."
        first = re.split(r"(?<=[.?!])\s+", teacher.strip())[0] if teacher.strip() else ""
        return f"Okay, so {first[:1].lower() + first[1:] if first else 'that'} I think I get it, but can you give me an example? ({name})"

    @staticmethod
    def _mock_state_tracker(meta: Dict[str, Any]) -> str:
        teacher_turn = meta.get("teacher_turn_id")
        teacher_text = (meta.get("teacher_text") or "").lower()
        explained = []
        for concept in meta.get("concepts", []):
            for term in concept["terms"]:
                if re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", teacher_text):
                    explained.append({
                        "concept_id": concept["id"],
                        "turn_id": teacher_turn,
                        "evidence": term,
                        "summary": f"Teacher mentioned {concept['name'].lower()}.",
                    })
                    break
        return json.dumps({"explained": explained, "misconceptions_corrected": [], "confusions_added": [], "confusions_resolved": []})

    @staticmethod
    def _mock_feedback(meta: Dict[str, Any]) -> str:
        turns = meta.get("teacher_turns", [])
        claims = []
        for t in turns[:2]:
            words = t["text"].split()
            claims.append({
                "type": "strength",
                "claim": "You introduced the idea with a clear statement.",
                "turn_ids": [t["turn_id"]],
                "evidence": " ".join(words[:6]),
            })
        next_ids = [turns[-1]["turn_id"]] if turns else []
        return json.dumps({"claims": claims, "next_action": {"suggestion": "Ask the learner to predict an outcome before explaining it.", "turn_ids": next_ids}})

    @staticmethod
    def _mock_feedback_audit(meta: Dict[str, Any]) -> str:
        return json.dumps({"verdicts": [{"index": i, "verdict": "supported", "reason": "mock"} for i in range(meta.get("n_claims", 0))]})

    @staticmethod
    def _mock_judge(meta: Dict[str, Any]) -> str:
        turns = [{"turn_id": t, "profile_violation": False, "violation_type": None, "contradiction": False, "reason": "mock"} for t in meta.get("learner_turn_ids", [])]
        return json.dumps({"turns": turns, "continuity": 2, "relevance": 2, "comment": "mock judge"})


def get_llm(settings: Optional[Settings] = None, provider: Optional[str] = None) -> BaseLLM:
    settings = settings or get_settings()
    provider = (provider or settings.provider).lower()
    if provider == "mock":
        return MockLLM(settings)
    if provider == "gemini":
        return GeminiLLM(settings)
    raise LLMError(f"Unknown provider '{provider}'. Use 'gemini' or 'mock'.")
