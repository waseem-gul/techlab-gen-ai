"""State tracker: asks the LLM to propose a state update, validates it, repairs once, and applies only valid items."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from . import prompts
from .data import Profile, ReferencePack, Topic
from .llm import BaseLLM, Message
from .state import LearnerState, ValidationContext, apply_update, validate_update
from .textmatch import parse_json_loose


class StateTracker:
    def __init__(self, llm: BaseLLM, pack: ReferencePack, topic: Topic, profile: Profile, max_repairs: int = 1):
        self.llm, self.pack, self.topic, self.profile = llm, pack, topic, profile
        self.max_repairs = max_repairs

    def update(self, state: LearnerState, turns: List[Dict[str, Any]], teacher_turn: Dict[str, Any],
               learner_turn: Dict[str, Any]) -> Tuple[LearnerState, Dict[str, Any]]:
        ctx = ValidationContext(
            pack=self.pack, profile=self.profile,
            turns={t["turn_id"]: (t["role"], t["text"]) for t in turns},
            teacher_turn_id=teacher_turn["turn_id"], learner_turn_id=learner_turn["turn_id"],
        )
        user = prompts.state_tracker_user(self.pack, self.topic, self.profile, state, teacher_turn, learner_turn)
        messages = [Message("user", user)]
        meta = {
            "teacher_turn_id": teacher_turn["turn_id"], "teacher_text": teacher_turn["text"],
            "learner_turn_id": learner_turn["turn_id"], "learner_text": learner_turn["text"],
            "concepts": [{"id": c.id, "name": c.name, "terms": list(c.terms)} for c in self.pack.concepts.values()],
        }
        record: Dict[str, Any] = {"after_turn": learner_turn["turn_id"], "attempts": [], "repaired": False}
        accepted: Dict[str, List[Dict[str, Any]]] = {}
        rejected: List[Dict[str, Any]] = []

        for attempt in range(self.max_repairs + 1):
            resp = self.llm.generate(prompts.STATE_TRACKER_SYSTEM, messages, purpose="state_tracker",
                                     temperature=self.llm.settings.tool_temperature, json_mode=True, meta=meta)
            attempt_rec: Dict[str, Any] = {"raw": resp.text, "latency_ms": resp.latency_ms,
                                           "prompt_tokens": resp.prompt_tokens, "output_tokens": resp.billed_output_tokens}
            try:
                proposal = parse_json_loose(resp.text)
            except ValueError as exc:
                attempt_rec["parse_error"] = str(exc)
                record["attempts"].append(attempt_rec)
                accepted, rejected = {}, [{"field": "<root>", "item": resp.text[:200], "reason": f"invalid JSON: {exc}"}]
                messages = messages + [Message("model", resp.text), Message("user", prompts.state_repair_user(str(exc)))]
                record["repaired"] = True
                continue

            new_accepted, new_rejected = validate_update(proposal, state, ctx)
            if attempt > 0:
                # keep the union: items accepted earlier stay accepted unless now duplicated
                for key, items in accepted.items():
                    for it in items:
                        if it not in new_accepted.get(key, []):
                            new_accepted.setdefault(key, []).append(it)
            accepted, rejected = new_accepted, new_rejected
            attempt_rec["rejected"] = new_rejected
            record["attempts"].append(attempt_rec)
            fixable = [r for r in rejected if r["reason"] not in ("duplicate", "confusion already open")]
            if not fixable or attempt == self.max_repairs:
                break
            record["repaired"] = True
            messages = messages + [Message("model", resp.text), Message("user", prompts.state_repair_user("validation", fixable))]

        new_state = apply_update(state, accepted or {}, rejected, after_turn=learner_turn["turn_id"])
        record["accepted"] = accepted
        record["rejected"] = rejected
        return new_state, record
