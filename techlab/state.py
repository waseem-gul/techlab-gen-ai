"""Explicit learner state and the validator that guards every state update.

The state records what the learner knew beforehand, which concepts the teacher has explained
(with the turn id and a verbatim evidence quote), which misconceptions are still held or have been
corrected, and which confusions are open. A proposed update is accepted item-by-item only if it
uses allowed fields, refers to known ids, cites a real turn of the right speaker, and quotes that
turn. Anything else is rejected and logged, never saved ("do not save unsupported state").
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .data import Profile, ReferencePack
from .textmatch import evidence_matches

ALLOWED_FIELDS = ("explained", "misconceptions_corrected", "confusions_added", "confusions_resolved")
MAX_SUMMARY_CHARS = 200


@dataclass
class LearnerState:
    prior_known: List[str]
    misconceptions_held: List[str]
    explanations: List[Dict[str, Any]] = field(default_factory=list)  # {concept_id, turn_id, evidence, summary}
    misconceptions_corrected: List[Dict[str, Any]] = field(default_factory=list)  # {misconception_id, turn_id, evidence}
    confusions: List[Dict[str, Any]] = field(default_factory=list)  # open: {concept_id, turn_id, evidence, note}
    resolved_confusions: List[Dict[str, Any]] = field(default_factory=list)
    update_log: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def initial(cls, profile: Profile) -> "LearnerState":
        return cls(prior_known=list(profile.prior_knowledge), misconceptions_held=[m.id for m in profile.misconceptions])

    @property
    def explained_ids(self) -> List[str]:
        seen: List[str] = []
        for e in self.explanations:
            if e["concept_id"] not in seen:
                seen.append(e["concept_id"])
        return seen

    @property
    def known_ids(self) -> List[str]:
        return list(dict.fromkeys(self.prior_known + self.explained_ids))

    @property
    def open_confusion_ids(self) -> List[str]:
        return [c["concept_id"] for c in self.confusions]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LearnerState":
        return cls(**copy.deepcopy(d))

    def snapshot(self) -> Dict[str, Any]:
        d = self.to_dict()
        d.pop("update_log", None)
        return d


@dataclass
class ValidationContext:
    pack: ReferencePack
    profile: Profile
    turns: Dict[int, Tuple[str, str]]  # turn_id -> (role, text)
    teacher_turn_id: int
    learner_turn_id: Optional[int]


def _reject(rejected: List[Dict[str, Any]], field_name: str, item: Any, reason: str) -> None:
    rejected.append({"field": field_name, "item": item, "reason": reason})


def _check_turn(ctx: ValidationContext, turn_id: Any, role: str) -> Optional[str]:
    if not isinstance(turn_id, int) or isinstance(turn_id, bool):
        try:
            turn_id = int(turn_id)
        except (TypeError, ValueError):
            return "turn_id is not an integer"
    if turn_id not in ctx.turns:
        return f"turn {turn_id} does not exist"
    if ctx.turns[turn_id][0] != role:
        return f"turn {turn_id} is not a {role} turn"
    latest = ctx.learner_turn_id or ctx.teacher_turn_id
    if turn_id > latest:
        return f"turn {turn_id} is in the future"
    return None


def validate_update(update: Any, state: LearnerState, ctx: ValidationContext) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Return (accepted_update, rejected_items). Never mutates `state`."""
    accepted: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALLOWED_FIELDS}
    rejected: List[Dict[str, Any]] = []
    if not isinstance(update, dict):
        _reject(rejected, "<root>", update, "update is not a JSON object")
        return accepted, rejected

    for key in update:
        if key not in ALLOWED_FIELDS:
            _reject(rejected, key, update[key], "field not allowed")

    def items(name: str) -> List[Any]:
        value = update.get(name, [])
        if value is None:
            return []
        if not isinstance(value, list):
            _reject(rejected, name, value, "field must be a list")
            return []
        return value

    def as_int(x: Any) -> Any:
        try:
            return int(x)
        except (TypeError, ValueError):
            return x

    # -- explained: teacher explained a concept in a teacher turn -------------------------------
    for it in items("explained"):
        if not isinstance(it, dict):
            _reject(rejected, "explained", it, "item is not an object"); continue
        cid, tid, ev = it.get("concept_id"), as_int(it.get("turn_id")), str(it.get("evidence") or "")
        if cid not in ctx.pack.concepts:
            _reject(rejected, "explained", it, f"unknown concept_id '{cid}'"); continue
        err = _check_turn(ctx, tid, "teacher")
        if err:
            _reject(rejected, "explained", it, err); continue
        if not evidence_matches(ev, ctx.turns[tid][1]):
            _reject(rejected, "explained", it, "evidence is not a quote from the cited teacher turn"); continue
        if any(e["concept_id"] == cid and e["turn_id"] == tid for e in state.explanations + accepted["explained"]):
            _reject(rejected, "explained", it, "duplicate"); continue
        summary = str(it.get("summary") or "").strip()[:MAX_SUMMARY_CHARS]
        accepted["explained"].append({"concept_id": cid, "turn_id": tid, "evidence": ev, "summary": summary})

    # -- misconceptions_corrected -------------------------------------------------------------
    for it in items("misconceptions_corrected"):
        if not isinstance(it, dict):
            _reject(rejected, "misconceptions_corrected", it, "item is not an object"); continue
        mid, tid, ev = it.get("misconception_id"), as_int(it.get("turn_id")), str(it.get("evidence") or "")
        if ctx.profile.misconception(mid) is None:
            _reject(rejected, "misconceptions_corrected", it, f"misconception '{mid}' is not in this profile"); continue
        if mid not in state.misconceptions_held or any(m["misconception_id"] == mid for m in accepted["misconceptions_corrected"]):
            _reject(rejected, "misconceptions_corrected", it, "misconception is not currently held"); continue
        err = _check_turn(ctx, tid, "teacher")
        if err:
            _reject(rejected, "misconceptions_corrected", it, err); continue
        if not evidence_matches(ev, ctx.turns[tid][1]):
            _reject(rejected, "misconceptions_corrected", it, "evidence is not a quote from the cited teacher turn"); continue
        accepted["misconceptions_corrected"].append({"misconception_id": mid, "turn_id": tid, "evidence": ev})

    # -- confusions_added: the learner expressed confusion in a learner turn --------------------
    for it in items("confusions_added"):
        if not isinstance(it, dict):
            _reject(rejected, "confusions_added", it, "item is not an object"); continue
        cid, tid, ev = it.get("concept_id"), as_int(it.get("turn_id")), str(it.get("evidence") or "")
        if cid not in ctx.pack.concepts:
            _reject(rejected, "confusions_added", it, f"unknown concept_id '{cid}'"); continue
        err = _check_turn(ctx, tid, "learner")
        if err:
            _reject(rejected, "confusions_added", it, err); continue
        if not evidence_matches(ev, ctx.turns[tid][1]):
            _reject(rejected, "confusions_added", it, "evidence is not a quote from the cited learner turn"); continue
        if cid in state.open_confusion_ids or any(c["concept_id"] == cid for c in accepted["confusions_added"]):
            _reject(rejected, "confusions_added", it, "confusion already open"); continue
        note = str(it.get("note") or "").strip()[:MAX_SUMMARY_CHARS]
        accepted["confusions_added"].append({"concept_id": cid, "turn_id": tid, "evidence": ev, "note": note})

    # -- confusions_resolved ------------------------------------------------------------------
    for it in items("confusions_resolved"):
        if not isinstance(it, dict):
            _reject(rejected, "confusions_resolved", it, "item is not an object"); continue
        cid, tid, ev = it.get("concept_id"), as_int(it.get("turn_id")), str(it.get("evidence") or "")
        if cid not in state.open_confusion_ids:
            _reject(rejected, "confusions_resolved", it, "no open confusion for this concept"); continue
        if tid not in ctx.turns:
            _reject(rejected, "confusions_resolved", it, f"turn {tid} does not exist"); continue
        if not evidence_matches(ev, ctx.turns[tid][1]):
            _reject(rejected, "confusions_resolved", it, "evidence is not a quote from the cited turn"); continue
        accepted["confusions_resolved"].append({"concept_id": cid, "turn_id": tid, "evidence": ev})

    return accepted, rejected


def apply_update(state: LearnerState, accepted: Dict[str, List[Dict[str, Any]]], rejected: List[Dict[str, Any]], after_turn: int) -> LearnerState:
    new = LearnerState.from_dict(state.to_dict())
    for e in accepted.get("explained", []):
        if not any(x["concept_id"] == e["concept_id"] and x["turn_id"] == e["turn_id"] for x in new.explanations):
            new.explanations.append(e)
    for m in accepted.get("misconceptions_corrected", []):
        if m["misconception_id"] in new.misconceptions_held:
            new.misconceptions_held.remove(m["misconception_id"])
            new.misconceptions_corrected.append(m)
    for c in accepted.get("confusions_added", []):
        if c["concept_id"] not in new.open_confusion_ids:
            new.confusions.append(c)
    for r in accepted.get("confusions_resolved", []):
        new.confusions = [c for c in new.confusions if c["concept_id"] != r["concept_id"]]
        new.resolved_confusions.append(r)
    new.update_log.append({
        "after_turn": after_turn,
        "accepted": {k: len(v) for k, v in accepted.items()},
        "rejected": rejected,
    })
    return new
