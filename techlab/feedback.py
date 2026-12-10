"""Evidence-linked teaching feedback and its audit.

* `FeedbackGenerator` asks for claims that cite transcript turn ids plus a verbatim evidence quote.
  With `validate=True` (TechLab) every claim is checked against the transcript, invalid claims are
  sent back once for repair, and claims that still fail are dropped before the trainee sees them.
* `FeedbackAuditor` is the automatic RQ2 check: shown only the cited turns, does it support the claim?
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from . import prompts
from .data import Profile, ReferencePack, Topic
from .llm import BaseLLM, Message
from .state import LearnerState
from .textmatch import evidence_matches, parse_json_loose

VERDICT_SCORE = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}


def _as_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    out = []
    for v in value:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def check_claim(claim: Dict[str, Any], turns_by_id: Dict[int, Dict[str, Any]]) -> Optional[str]:
    """Return a problem description, or None if the claim cites existing turns and quotes one of them."""
    if not isinstance(claim, dict) or not str(claim.get("claim", "")).strip():
        return "claim text missing"
    ids = _as_int_list(claim.get("turn_ids"))
    if not ids:
        return "no turn_ids cited"
    missing = [i for i in ids if i not in turns_by_id]
    if missing:
        return f"cited turn(s) {missing} do not exist"
    evidence = str(claim.get("evidence") or "")
    if not any(evidence_matches(evidence, turns_by_id[i]["text"]) for i in ids):
        return "evidence is not a verbatim quote from any cited turn"
    return None


def normalize_feedback(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    claims = []
    for c in raw.get("claims") or []:
        if isinstance(c, dict):
            claims.append({
                "type": c.get("type") if c.get("type") in ("strength", "improvement") else "improvement",
                "claim": str(c.get("claim", "")).strip(),
                "turn_ids": _as_int_list(c.get("turn_ids")),
                "evidence": str(c.get("evidence") or "").strip(),
            })
    na = raw.get("next_action") if isinstance(raw.get("next_action"), dict) else {}
    return {"claims": claims, "next_action": {"suggestion": str(na.get("suggestion", "")).strip(), "turn_ids": _as_int_list(na.get("turn_ids"))}}


class FeedbackGenerator:
    def __init__(self, llm: BaseLLM, pack: ReferencePack, topic: Topic, profile: Profile):
        self.llm, self.pack, self.topic, self.profile = llm, pack, topic, profile

    def generate(self, turns: Sequence[Dict[str, Any]], state: Optional[LearnerState] = None, validate: bool = False,
                 max_repairs: int = 1) -> Dict[str, Any]:
        turns_by_id = {t["turn_id"]: t for t in turns}
        user = prompts.feedback_user(self.pack, self.topic, self.profile, turns, state)
        messages = [Message("user", user)]
        meta = {"teacher_turns": [t for t in turns if t["role"] == "teacher"]}
        log: Dict[str, Any] = {"validated": validate, "attempts": 0, "repaired": False, "dropped": []}
        feedback = {"claims": [], "next_action": {"suggestion": "", "turn_ids": []}}

        for attempt in range(max_repairs + 1):
            log["attempts"] += 1
            resp = self.llm.generate(prompts.FEEDBACK_SYSTEM, messages, purpose="feedback",
                                     temperature=self.llm.settings.tool_temperature, json_mode=True, meta=meta)
            try:
                feedback = normalize_feedback(parse_json_loose(resp.text))
            except ValueError as exc:
                if not validate or attempt == max_repairs:
                    log["parse_error"] = str(exc)
                    break
                log["repaired"] = True
                messages = messages + [Message("model", resp.text), Message("user", f"That was not valid JSON ({exc}). Return only the JSON object.")]
                continue
            if not validate:
                break
            problems = [{"index": i, "claim": c["claim"], "turn_ids": c["turn_ids"], "evidence": c["evidence"], "problem": p}
                        for i, c in enumerate(feedback["claims"]) if (p := check_claim(c, turns_by_id))]
            if not problems or attempt == max_repairs:
                break
            log["repaired"] = True
            messages = messages + [Message("model", resp.text), Message("user", prompts.feedback_repair_user(problems))]

        if validate:
            kept = []
            for c in feedback["claims"]:
                problem = check_claim(c, turns_by_id)
                if problem:
                    log["dropped"].append({**c, "problem": problem})
                else:
                    kept.append(c)
            feedback["claims"] = kept
            feedback["next_action"]["turn_ids"] = [i for i in feedback["next_action"]["turn_ids"] if i in turns_by_id]
        feedback["validation"] = log
        return feedback


class FeedbackAuditor:
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def audit(self, feedback: Dict[str, Any], turns: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        turns_by_id = {t["turn_id"]: t for t in turns}
        claims = feedback.get("claims", [])
        to_judge, verdicts = [], [None] * len(claims)
        for i, c in enumerate(claims):
            cited = [{"turn_id": t, "speaker": turns_by_id[t]["role"], "text": turns_by_id[t]["text"]} for t in c.get("turn_ids", []) if t in turns_by_id]
            if not cited:
                verdicts[i] = {"index": i, "verdict": "unsupported", "reason": "no valid turn cited (rule-based)"}
            else:
                to_judge.append({"index": i, "claim": c["claim"], "cited_turns": cited})
        if to_judge:
            resp = self.llm.generate(prompts.AUDIT_SYSTEM, [Message("user", prompts.audit_user(to_judge))], purpose="feedback_audit",
                                     temperature=0.0, json_mode=True, model=self.llm.settings.judge_model, meta={"n_claims": len(claims)})
            try:
                parsed = parse_json_loose(resp.text).get("verdicts", [])
            except (ValueError, AttributeError):
                parsed = []
            for v in parsed:
                try:
                    idx = int(v.get("index"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if 0 <= idx < len(claims) and verdicts[idx] is None and v.get("verdict") in VERDICT_SCORE:
                    verdicts[idx] = {"index": idx, "verdict": v["verdict"], "reason": str(v.get("reason", ""))}
        for i, v in enumerate(verdicts):
            if v is None:
                verdicts[i] = {"index": i, "verdict": "unsupported", "reason": "auditor returned no verdict"}
        n = len(claims)
        return {
            "verdicts": verdicts,
            "n_claims": n,
            "supported": sum(v["verdict"] == "supported" for v in verdicts),
            "partially_supported": sum(v["verdict"] == "partially_supported" for v in verdicts),
            "unsupported": sum(v["verdict"] == "unsupported" for v in verdicts),
            "support_rate": (sum(v["verdict"] == "supported" for v in verdicts) / n) if n else None,
        }
