"""A rehearsal session: PREPARE -> REHEARSE -> TRACK -> REFLECT."""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from .data import ReferencePack, load_pack
from .feedback import FeedbackAuditor, FeedbackGenerator
from .learner import LearnerSimulator
from .llm import BaseLLM
from .state import LearnerState
from .tracker import StateTracker


class RehearsalSession:
    def __init__(self, llm: BaseLLM, topic_id: str, profile_id: str, condition: str = "techlab",
                 pack: Optional[ReferencePack] = None, session_id: Optional[str] = None,
                 meta: Optional[Dict[str, Any]] = None):
        self.pack = pack or load_pack()
        self.llm = llm
        self.topic = self.pack.topics[topic_id]
        self.profile = self.pack.profiles[profile_id]
        self.condition = condition
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.meta = dict(meta or {})
        self.created_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.learner = LearnerSimulator(llm, self.pack, self.topic, self.profile, condition)
        self.tracker = StateTracker(llm, self.pack, self.topic, self.profile) if condition == "techlab" else None
        self.state: Optional[LearnerState] = LearnerState.initial(self.profile) if condition == "techlab" else None
        self.turns: List[Dict[str, Any]] = []
        self.state_log: List[Dict[str, Any]] = []
        self.feedback: Optional[Dict[str, Any]] = None
        self.audit: Optional[Dict[str, Any]] = None

    # -- rehearsal ---------------------------------------------------------------------------
    def step(self, teacher_text: str) -> Dict[str, Any]:
        teacher_text = (teacher_text or "").strip()
        if not teacher_text:
            raise ValueError("teacher input is empty")
        teacher_turn = {"turn_id": len(self.turns) + 1, "role": "teacher", "text": teacher_text}
        self.turns.append(teacher_turn)

        resp = self.learner.respond(self.turns, self.state)
        learner_turn = {
            "turn_id": len(self.turns) + 1, "role": "learner", "text": resp.text,
            "latency_ms": round(resp.latency_ms, 1), "prompt_tokens": resp.prompt_tokens,
            "output_tokens": resp.billed_output_tokens,
        }
        self.turns.append(learner_turn)

        if self.tracker is not None and self.state is not None:
            start = time.perf_counter()
            self.state, record = self.tracker.update(self.state, self.turns, teacher_turn, learner_turn)
            record["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            record["state_after"] = self.state.snapshot()
            self.state_log.append(record)
            learner_turn["state_latency_ms"] = record["latency_ms"]
        return learner_turn

    # -- reflection --------------------------------------------------------------------------
    def generate_feedback(self) -> Dict[str, Any]:
        if not self.turns:
            raise ValueError("no turns to give feedback on")
        gen = FeedbackGenerator(self.llm, self.pack, self.topic, self.profile)
        techlab = self.condition == "techlab"
        self.feedback = gen.generate(self.turns, state=self.state if techlab else None, validate=techlab)
        return self.feedback

    def audit_feedback(self) -> Dict[str, Any]:
        if self.feedback is None:
            self.generate_feedback()
        self.audit = FeedbackAuditor(self.llm).audit(self.feedback, self.turns)
        return self.audit

    # -- serialisation -----------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "topic_id": self.topic.id,
            "profile_id": self.profile.id,
            "condition": self.condition,
            "model": self.llm.settings.model if self.llm.name != "mock" else "mock",
            "provider": self.llm.name,
            "learner_temperature": self.llm.settings.learner_temperature,
            "meta": self.meta,
            "turns": self.turns,
            "state_log": self.state_log,
            "final_state": self.state.snapshot() if self.state else None,
            "feedback": self.feedback,
            "audit": self.audit,
        }
