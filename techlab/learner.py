"""Virtual learner: generates the simulated student's reply.

Condition "baseline": persona prompt + reference notes + conversation history.
Condition "techlab":  the same inputs + the validated explicit learner state.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from . import prompts
from .data import Profile, ReferencePack, Topic
from .llm import BaseLLM, LLMResponse, Message
from .state import LearnerState
from .textmatch import terms_mentioned

CONDITIONS = ("baseline", "techlab")
_LABEL = re.compile(r"^\s*(?:\*\*)?(?:learner|student|[A-Z][a-z]+)\s*(?:\(turn \d+\))?\s*:(?:\*\*)?\s*", re.IGNORECASE)


def clean_reply(text: str, profile_name: str) -> str:
    text = text.strip().strip('"').strip()
    if re.match(rf"^\s*(?:\*\*)?({re.escape(profile_name)}|learner|student)\b", text, re.IGNORECASE):
        text = _LABEL.sub("", text, count=1)
    return text.strip()


class LearnerSimulator:
    def __init__(self, llm: BaseLLM, pack: ReferencePack, topic: Topic, profile: Profile, condition: str):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        self.llm, self.pack, self.topic, self.profile, self.condition = llm, pack, topic, profile, condition
        self.base_system = prompts.learner_system_prompt(pack, topic, profile)

    def system_prompt(self, state: Optional[LearnerState]) -> str:
        if self.condition == "techlab" and state is not None:
            return self.base_system + prompts.learner_state_block(self.pack, self.topic, self.profile, state)
        return self.base_system

    def respond(self, turns: List[Dict[str, Any]], state: Optional[LearnerState]) -> LLMResponse:
        messages = [Message("user" if t["role"] == "teacher" else "model", t["text"]) for t in turns]
        teacher_text = turns[-1]["text"]
        known = set(state.known_ids) if state is not None else set(self.profile.prior_knowledge)
        unknown_concepts = [c for cid, c in self.pack.concepts.items() if cid not in known]
        meta = {
            "teacher_text": teacher_text,
            "profile_name": self.profile.name,
            "unknown_terms_in_turn": terms_mentioned(teacher_text, unknown_concepts) if self.condition == "techlab" else [],
        }
        resp = self.llm.generate(self.system_prompt(state), messages, purpose="learner",
                                 temperature=self.llm.settings.learner_temperature, meta=meta)
        resp.text = clean_reply(resp.text, self.profile.name)
        return resp
