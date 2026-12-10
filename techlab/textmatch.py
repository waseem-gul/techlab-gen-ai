"""Small text utilities: normalisation, evidence-quote matching, concept-term detection and loose JSON parsing."""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Iterable, List, Set

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s/=+\-^²×.]")


def normalize(text: str) -> str:
    text = (text or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def evidence_matches(evidence: str, source: str, threshold: float = 0.85) -> bool:
    """True if `evidence` is (nearly) a verbatim excerpt of `source`.

    Exact normalised substring match first; otherwise the longest common block must cover at
    least `threshold` of the evidence (tolerates small punctuation/wording slips by the model).
    """
    ev, src = normalize(evidence), normalize(source)
    if len(ev) < 3:
        return False
    if ev in src:
        return True
    match = SequenceMatcher(None, ev, src, autojunk=False).find_longest_match(0, len(ev), 0, len(src))
    return match.size / len(ev) >= threshold


def contains_term(text: str, term: str) -> bool:
    t = normalize(term)
    if not t:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", normalize(text)) is not None


def concepts_mentioned(text: str, concepts: Iterable[Any]) -> Set[str]:
    """Return ids of concepts (objects with .id and .terms) whose surface terms appear in text."""
    found = set()
    for c in concepts:
        if any(contains_term(text, term) for term in c.terms):
            found.add(c.id)
    return found


def terms_mentioned(text: str, concepts: Iterable[Any]) -> List[str]:
    out = []
    for c in concepts:
        for term in c.terms:
            if contains_term(text, term):
                out.append(term)
                break
    return out


def parse_json_loose(text: str) -> Any:
    """Parse JSON from a model response, tolerating code fences and leading/trailing prose."""
    if text is None:
        raise ValueError("no text")
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("response did not contain a JSON object")
