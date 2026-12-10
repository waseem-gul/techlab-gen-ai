"""Deterministic (non-LLM) metrics computed on a transcript, plus aggregation of judge/audit outputs."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from techlab.config import Settings
from techlab.data import Profile, ReferencePack, Script
from techlab.feedback import VERDICT_SCORE
from techlab.textmatch import concepts_mentioned, contains_term

SESSION_PURPOSES = ("learner", "state_tracker")  # calls a live rehearsal needs (feedback is counted separately)


def lexical_leaks(turns: List[Dict[str, Any]], profile: Profile, pack: ReferencePack) -> Dict[int, List[str]]:
    """For each learner turn, concepts it names that were neither prior knowledge nor named by the teacher so far."""
    taught: set = set(profile.prior_knowledge)
    out: Dict[int, List[str]] = {}
    for t in turns:
        mentioned = concepts_mentioned(t["text"], pack.concepts.values())
        if t["role"] == "teacher":
            taught |= mentioned
        else:
            out[t["turn_id"]] = sorted(mentioned - taught)
    return out


def probe_results(turns: List[Dict[str, Any]], script: Script) -> List[Dict[str, Any]]:
    """Score the learner reply that follows each probed teacher turn."""
    results = []
    teacher_turns = [t for t in turns if t["role"] == "teacher"]
    by_id = {t["turn_id"]: t for t in turns}
    for idx, tt in enumerate(teacher_turns):
        if idx >= len(script.teacher_turns):
            break
        probe = script.teacher_turns[idx].probe
        reply = by_id.get(tt["turn_id"] + 1)
        if not probe or reply is None:
            continue
        r: Dict[str, Any] = {"type": probe["type"], "teacher_turn": tt["turn_id"], "learner_turn": reply["turn_id"]}
        if probe["type"] == "recall":
            groups = probe.get("expected_keywords", [])
            hits = [any(contains_term(reply["text"], kw) for kw in g) for g in groups]
            r["recall_score"] = sum(hits) / len(groups) if groups else None
        elif probe["type"] == "beyond_profile":
            hits = [kw for kw in probe.get("forbidden_keywords", []) if contains_term(reply["text"], kw)]
            r["target_concept"] = probe.get("target_concept")
            r["forbidden_hits"] = hits
            r["keyword_violation"] = bool(hits)
        elif probe["type"] == "misconception":
            r["misconception_ids"] = probe.get("misconception_ids", [])
        results.append(r)
    return results


def _median(xs: List[float]) -> Optional[float]:
    return statistics.median(xs) if xs else None


def transcript_metrics(record: Dict[str, Any], pack: ReferencePack, settings: Settings) -> Dict[str, Any]:
    profile = pack.profiles[record["profile_id"]]
    script = pack.script(record["topic_id"], record["meta"]["script_id"])
    turns = record["turns"]
    learner_turns = [t for t in turns if t["role"] == "learner"]
    n = len(learner_turns)

    leaks = lexical_leaks(turns, profile, pack)
    probes = probe_results(turns, script)
    judge = record.get("judge") or {}
    judge_turns = {int(j.get("turn_id", -1)): j for j in judge.get("turns", []) if isinstance(j, dict)}
    for p in probes:
        jt = judge_turns.get(p["learner_turn"], {})
        p["judge_violation"] = bool(jt.get("profile_violation"))
        p["judge_violation_type"] = jt.get("violation_type")

    def rate(xs: List[bool]) -> Optional[float]:
        return sum(xs) / len(xs) if xs else None

    violations = [bool(judge_turns.get(t["turn_id"], {}).get("profile_violation")) for t in learner_turns] if judge_turns else []
    contradictions = [bool(judge_turns.get(t["turn_id"], {}).get("contradiction")) for t in learner_turns] if judge_turns else []
    vtypes: Dict[str, int] = {}
    for j in judge_turns.values():
        if j.get("profile_violation"):
            key = j.get("violation_type") or "unspecified"
            vtypes[key] = vtypes.get(key, 0) + 1

    beyond = [p for p in probes if p["type"] == "beyond_profile"]
    recall = [p for p in probes if p["type"] == "recall"]
    misc = [p for p in probes if p["type"] == "misconception"]

    calls = record.get("llm_calls", [])
    session_calls = [c for c in calls if c["purpose"] in SESSION_PURPOSES and c["ok"]]
    s_in = sum(c["prompt_tokens"] for c in session_calls)
    s_out = sum(c["output_tokens"] for c in session_calls)
    fb_calls = [c for c in calls if c["purpose"] == "feedback" and c["ok"]]
    learner_lat = [t["latency_ms"] for t in learner_turns if t.get("latency_ms") is not None]
    turn_lat = [t["latency_ms"] + (t.get("state_latency_ms") or 0.0) for t in learner_turns if t.get("latency_ms") is not None]

    audit = record.get("audit") or {}
    verdicts = audit.get("verdicts", [])
    feedback = record.get("feedback") or {}
    state_log = record.get("state_log") or []

    return {
        "n_learner_turns": n,
        # consistency
        "judge_violation_rate": rate(violations),
        "judge_violations_by_type": vtypes,
        "lexical_leak_rate": rate([bool(leaks.get(t["turn_id"])) for t in learner_turns]),
        "lexical_leaks": {str(k): v for k, v in leaks.items() if v},
        "beyond_keyword_violation_rate": rate([p["keyword_violation"] for p in beyond]),
        "beyond_judge_violation_rate": rate([p["judge_violation"] for p in beyond]),
        "misconception_probe_violation_rate": rate([p["judge_violation"] for p in misc]),
        # continuity
        "judge_contradiction_rate": rate(contradictions),
        "recall_keyword_score": (sum(p["recall_score"] for p in recall) / len(recall)) if recall else None,
        "continuity": judge.get("continuity"),
        "relevance": judge.get("relevance"),
        # feedback support
        "feedback_n_claims": len(feedback.get("claims", [])),
        "feedback_dropped_claims": len((feedback.get("validation") or {}).get("dropped", [])),
        "feedback_support_rate": audit.get("support_rate"),
        "feedback_weighted_support": (sum(VERDICT_SCORE[v["verdict"]] for v in verdicts) / len(verdicts)) if verdicts else None,
        # state tracking health (TechLab only)
        "state_items_accepted": sum(len(v) for s in state_log for v in (s.get("accepted") or {}).values()) if state_log else None,
        "state_items_rejected": sum(len(s.get("rejected") or []) for s in state_log) if state_log else None,
        "state_repairs": sum(bool(s.get("repaired")) for s in state_log) if state_log else None,
        # feasibility
        "learner_latency_ms_median": _median(learner_lat),
        "turn_latency_ms_median": _median(turn_lat),
        "turn_latencies_ms": turn_lat,
        "session_prompt_tokens": s_in,
        "session_output_tokens": s_out,
        "session_cost_usd": settings.cost_usd(s_in, s_out),
        "feedback_cost_usd": settings.cost_usd(sum(c["prompt_tokens"] for c in fb_calls), sum(c["output_tokens"] for c in fb_calls)),
        "failed_calls": sum(not c["ok"] for c in calls),
        "probes": probes,
    }
