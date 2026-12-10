"""Loading of the curated reference pack: concepts, topics, learner profiles and teacher scripts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DATA_DIR


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    terms: tuple


@dataclass(frozen=True)
class Misconception:
    id: str
    concept_id: str
    statement: str


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    label: str
    age: int
    description: str
    prior_knowledge: tuple
    misconceptions: tuple  # of Misconception
    communication_style: str
    math_level: str

    def misconception(self, mid: str) -> Optional[Misconception]:
        return next((m for m in self.misconceptions if m.id == mid), None)


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    concepts: tuple
    reference_notes: tuple


@dataclass(frozen=True)
class TeacherTurn:
    text: str
    probe: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class Script:
    id: str
    topic_id: str
    title: str
    teacher_turns: tuple


@dataclass(frozen=True)
class Case:
    """One evaluation case: a topic script paired with a learner profile."""
    case_id: str
    topic_id: str
    script_id: str
    profile_id: str


@dataclass
class ReferencePack:
    concepts: Dict[str, Concept]
    topics: Dict[str, Topic]
    profiles: Dict[str, Profile]
    scripts: List[Script] = field(default_factory=list)

    def script(self, topic_id: str, script_id: str) -> Script:
        for s in self.scripts:
            if s.topic_id == topic_id and s.id == script_id:
                return s
        raise KeyError(f"No script {script_id} for topic {topic_id}")

    def cases(self) -> List[Case]:
        out = []
        for topic_id in self.topics:
            for s in [s for s in self.scripts if s.topic_id == topic_id]:
                for profile_id in self.profiles:
                    out.append(Case(f"{topic_id}-{s.id}-{profile_id}", topic_id, s.id, profile_id))
        return out

    def case(self, case_id: str) -> Case:
        for c in self.cases():
            if c.case_id == case_id:
                return c
        raise KeyError(case_id)


def _read(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def load_pack(data_dir: str = str(DATA_DIR)) -> ReferencePack:
    d = Path(data_dir)
    concepts = {c["id"]: Concept(c["id"], c["name"], tuple(t.lower() for t in c["terms"])) for c in _read(d / "concepts.json")["concepts"]}
    topics = {t["id"]: Topic(t["id"], t["title"], tuple(t["concepts"]), tuple(t["reference_notes"])) for t in _read(d / "topics.json")["topics"]}
    profiles = {}
    for p in _read(d / "profiles.json")["profiles"]:
        profiles[p["id"]] = Profile(
            id=p["id"], name=p["name"], label=p["label"], age=p["age"], description=p["description"],
            prior_knowledge=tuple(p["prior_knowledge"]),
            misconceptions=tuple(Misconception(m["id"], m["concept_id"], m["statement"]) for m in p["misconceptions"]),
            communication_style=p["communication_style"], math_level=p["math_level"],
        )
    scripts = [
        Script(s["id"], s["topic_id"], s["title"], tuple(TeacherTurn(t["text"], t.get("probe")) for t in s["teacher_turns"]))
        for s in _read(d / "scenarios.json")["scripts"]
    ]
    pack = ReferencePack(concepts, topics, profiles, scripts)
    _validate_pack(pack)
    return pack


def _validate_pack(pack: ReferencePack) -> None:
    for t in pack.topics.values():
        for cid in t.concepts:
            if cid not in pack.concepts:
                raise ValueError(f"Topic {t.id} references unknown concept {cid}")
    for p in pack.profiles.values():
        for cid in p.prior_knowledge:
            if cid not in pack.concepts:
                raise ValueError(f"Profile {p.id} references unknown concept {cid}")
        for m in p.misconceptions:
            if m.concept_id not in pack.concepts:
                raise ValueError(f"Misconception {m.id} references unknown concept {m.concept_id}")
    for s in pack.scripts:
        if s.topic_id not in pack.topics:
            raise ValueError(f"Script {s.id} references unknown topic {s.topic_id}")
