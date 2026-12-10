"""Blinded LLM judge: an automatic proxy for the human rubric review.

The judge never sees the condition label, the learner state or the system prompt; only the
assigned profile and the transcript. Its labels are a validation aid, not ground truth: the
human review workflow (export_blind.py / agreement.py) is the reference measure.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from techlab import prompts
from techlab.config import DATA_DIR
from techlab.data import ReferencePack
from techlab.llm import BaseLLM, Message
from techlab.textmatch import parse_json_loose

VIOLATION_TYPES = {"knowledge_leak", "expert_answer", "misconception_inconsistency", "style_break"}


def load_rubric() -> Dict[str, Any]:
    with open(DATA_DIR / "rubric.json", encoding="utf-8") as fh:
        return json.load(fh)


def _clip(v: Any) -> Any:
    try:
        return max(0, min(2, int(v)))
    except (TypeError, ValueError):
        return None


def judge_transcript(llm: BaseLLM, pack: ReferencePack, topic_id: str, profile_id: str, turns: List[Dict[str, Any]],
                     retries: int = 1) -> Dict[str, Any]:
    topic, profile = pack.topics[topic_id], pack.profiles[profile_id]
    learner_ids = [t["turn_id"] for t in turns if t["role"] == "learner"]
    system = prompts.judge_system(load_rubric())
    messages = [Message("user", prompts.judge_user(pack, topic, profile, turns))]
    last_error = ""
    for _ in range(retries + 1):
        resp = llm.generate(system, messages, purpose="judge", temperature=0.0, json_mode=True,
                            model=llm.settings.judge_model, meta={"learner_turn_ids": learner_ids})
        try:
            raw = parse_json_loose(resp.text)
            by_id = {}
            for j in raw.get("turns", []):
                try:
                    tid = int(j.get("turn_id"))
                except (TypeError, ValueError):
                    continue
                if tid in learner_ids:
                    vt = j.get("violation_type")
                    violation = bool(j.get("profile_violation"))
                    by_id[tid] = {
                        "turn_id": tid,
                        "profile_violation": violation,
                        "violation_type": vt if (violation and vt in VIOLATION_TYPES) else (None if not violation else "unspecified"),
                        "contradiction": bool(j.get("contradiction")),
                        "reason": str(j.get("reason", ""))[:300],
                    }
            missing = [t for t in learner_ids if t not in by_id]
            if missing:
                raise ValueError(f"judge skipped learner turns {missing}")
            return {
                "turns": [by_id[t] for t in learner_ids],
                "continuity": _clip(raw.get("continuity")),
                "relevance": _clip(raw.get("relevance")),
                "comment": str(raw.get("comment", ""))[:500],
                "model": resp.model,
            }
        except (ValueError, AttributeError) as exc:
            last_error = str(exc)
            messages = messages + [Message("model", resp.text), Message("user", f"Invalid output ({exc}). Return the complete JSON object with one entry per learner turn {learner_ids}.")]
    return {"turns": [], "continuity": None, "relevance": None, "comment": "", "error": last_error}
