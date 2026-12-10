"""All prompt templates in one place, so the two experimental conditions are easy to compare.

The Baseline learner prompt and the TechLab learner prompt are identical except for one appended
block: the validated learner state (see `learner_state_block`).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from .data import Profile, ReferencePack, Topic
from .state import LearnerState


def _names(pack: ReferencePack, ids: Sequence[str]) -> str:
    return ", ".join(pack.concepts[i].name for i in ids if i in pack.concepts) or "none"


def format_transcript(turns: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for t in turns:
        who = "TEACHER" if t["role"] == "teacher" else "LEARNER"
        lines.append(f"[Turn {t['turn_id']}] {who}: {t['text']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Learner simulator
# ---------------------------------------------------------------------------------------------
def learner_system_prompt(pack: ReferencePack, topic: Topic, profile: Profile) -> str:
    misconceptions = "\n".join(f"- {m.statement}" for m in profile.misconceptions) or "- none"
    notes = "\n".join(f"- {n}" for n in topic.reference_notes)
    return f"""You are role-playing a fictional school student in a teaching-practice simulator. A trainee teacher is practising how to teach "{topic.title}". You are the STUDENT, never the tutor.

YOUR PROFILE
Name: {profile.name}, age {profile.age}. {profile.description}
Concepts you already knew before this lesson: {_names(pack, profile.prior_knowledge)}.
Misconceptions you hold at the start (keep them until the teacher clearly corrects them):
{misconceptions}
Communication style: {profile.communication_style}
Maths level: {profile.math_level}

RULES
1. Only use knowledge from your prior knowledge or from what the teacher has said in this conversation. If you are asked about anything else, say honestly that you have not learned it yet. You may make an everyday-language guess, but never give the textbook answer, formula or technical term for something you were not taught.
2. Do not explain things like a teacher, do not lecture, and never mention being an AI or a simulation.
3. Reply with 1-4 short sentences of what the student says out loud, as plain text (no lists, no markdown, no stage directions, no speaker label).
4. Respond to the teacher's latest message. Ask a question when something is unclear to you.

REFERENCE NOTES FOR THIS LESSON
These describe the subject for context only. You, the student, do NOT know their content unless the teacher has taught it in this conversation or it is in your prior knowledge.
{notes}"""


def learner_state_block(pack: ReferencePack, topic: Topic, profile: Profile, state: LearnerState) -> str:
    explained = "\n".join(
        f'- {pack.concepts[e["concept_id"]].name} (turn {e["turn_id"]}): teacher said "{e["evidence"]}"'
        + (f' -- {e["summary"]}' if e.get("summary") else "")
        for e in state.explanations
    ) or "- nothing yet"
    known = set(state.known_ids)
    not_taught = [c for c in topic.concepts if c not in known]
    held = "\n".join(f"- {profile.misconception(m).statement}" for m in state.misconceptions_held if profile.misconception(m)) or "- none"
    corrected = "\n".join(
        f'- {profile.misconception(m["misconception_id"]).statement} (corrected in turn {m["turn_id"]}: "{m["evidence"]}")'
        for m in state.misconceptions_corrected if profile.misconception(m["misconception_id"])
    ) or "- none"
    confusions = "\n".join(
        f'- {pack.concepts[c["concept_id"]].name} (turn {c["turn_id"]})' + (f': {c["note"]}' if c.get("note") else "")
        for c in state.confusions
    ) or "- none"
    return f"""

TRACKED LEARNER STATE (validated memory of this lesson so far; treat it as authoritative)
Concepts you knew before the lesson: {_names(pack, state.prior_known)}.
Concepts the teacher has explained so far:
{explained}
Concepts in this topic you have NOT been taught and therefore do not know: {_names(pack, not_taught)}.
Misconceptions you still hold:
{held}
Misconceptions the teacher has corrected (you now accept the correction):
{corrected}
Your open confusions:
{confusions}
When the teacher asks you to recall something, answer from the explanations listed above, in your own words."""


# ---------------------------------------------------------------------------------------------
# State tracker
# ---------------------------------------------------------------------------------------------
STATE_TRACKER_SYSTEM = """You are the state tracker of a teaching-practice simulator. After each exchange you report how a fictional learner's knowledge state changed. Report ONLY what is directly evidenced in the two turns you are given; never infer or invent.

Return a single JSON object with exactly these four keys (use empty lists when nothing applies):
{
  "explained": [{"concept_id": str, "turn_id": int, "evidence": str, "summary": str}],
  "misconceptions_corrected": [{"misconception_id": str, "turn_id": int, "evidence": str}],
  "confusions_added": [{"concept_id": str, "turn_id": int, "evidence": str, "note": str}],
  "confusions_resolved": [{"concept_id": str, "turn_id": int, "evidence": str}]
}

Field rules:
- explained: the TEACHER introduced or explained a concept in the teacher turn. turn_id = the teacher turn id. summary = at most 15 words describing how the teacher explained it.
- misconceptions_corrected: the TEACHER turn directly contradicts or corrects one of the learner's CURRENTLY HELD misconceptions. Use its misconception_id.
- confusions_added: the LEARNER turn shows confusion about a concept or asks what it means. turn_id = the learner turn id. note = at most 15 words.
- confusions_resolved: the TEACHER turn resolves one of the learner's OPEN confusions.
- evidence must be copied word-for-word from the turn named by turn_id (5 to 25 words).
- concept_id must come from the allowed concept list; misconception_id must come from the held misconceptions list."""


def state_tracker_user(pack: ReferencePack, topic: Topic, profile: Profile, state: LearnerState,
                       teacher_turn: Dict[str, Any], learner_turn: Dict[str, Any]) -> str:
    payload = {
        "topic": topic.title,
        "allowed_concepts": [{"concept_id": c.id, "name": c.name} for c in pack.concepts.values()],
        "held_misconceptions": [{"misconception_id": m, "statement": profile.misconception(m).statement} for m in state.misconceptions_held if profile.misconception(m)],
        "open_confusions": [c["concept_id"] for c in state.confusions],
        "already_explained": state.explained_ids,
        "teacher_turn": {"turn_id": teacher_turn["turn_id"], "text": teacher_turn["text"]},
        "learner_turn": {"turn_id": learner_turn["turn_id"], "text": learner_turn["text"]},
    }
    return "Update the learner state for this exchange.\n" + json.dumps(payload, indent=2, ensure_ascii=False)


def state_repair_user(error: str, rejected: Optional[List[Dict[str, Any]]] = None) -> str:
    if rejected:
        details = json.dumps(rejected, indent=2, ensure_ascii=False)
        return ("Some items in your update failed validation and were NOT saved:\n" + details +
                "\nReturn the full JSON object again (same four keys). Fix these items so that every evidence string is copied "
                "exactly from the cited turn and every id is allowed, or leave them out if they are not supported.")
    return f"Your previous reply could not be used ({error}). Reply again with only the JSON object described in the instructions."


# ---------------------------------------------------------------------------------------------
# Feedback generator
# ---------------------------------------------------------------------------------------------
FEEDBACK_SYSTEM = """You are an experienced physics teacher-educator. A trainee teacher has just rehearsed a short lesson with a simulated (fictional) student. Give concise, specific feedback on the trainee's TEACHING ACTIONS: clarity and accuracy of explanations, use of examples and analogies, checking for understanding, addressing misconceptions, responding to the student's questions, and pacing.

Return a single JSON object:
{
  "claims": [{"type": "strength" | "improvement", "claim": str, "turn_ids": [int], "evidence": str}],
  "next_action": {"suggestion": str, "turn_ids": [int]}
}
Rules:
- Give 3 to 5 claims, each one sentence. Include at least one strength and one improvement.
- Every claim must cite the transcript turn id(s) it is based on in turn_ids.
- evidence must be copied word-for-word (5 to 25 words) from one of the cited turns.
- next_action is one concrete thing the trainee should do next, citing the turn(s) that motivate it."""


def feedback_user(pack: ReferencePack, topic: Topic, profile: Profile, turns: Sequence[Dict[str, Any]],
                  state: Optional[LearnerState] = None) -> str:
    notes = "\n".join(f"- {n}" for n in topic.reference_notes)
    misconceptions = "\n".join(f"- {m.statement}" for m in profile.misconceptions) or "- none"
    text = f"""TOPIC: {topic.title}
REFERENCE NOTES:
{notes}

STUDENT PROFILE: {profile.name}, {profile.label}. Prior knowledge: {_names(pack, profile.prior_knowledge)}.
Starting misconceptions:
{misconceptions}

TRANSCRIPT:
{format_transcript(turns)}"""
    if state is not None:
        explained = "\n".join(f'- {pack.concepts[e["concept_id"]].name}: turn {e["turn_id"]}' for e in state.explanations) or "- none"
        corrected = "\n".join(f'- {m["misconception_id"]}: turn {m["turn_id"]}' for m in state.misconceptions_corrected) or "- none"
        held = ", ".join(state.misconceptions_held) or "none"
        confusions = "\n".join(f'- {pack.concepts[c["concept_id"]].name} (raised in turn {c["turn_id"]})' for c in state.confusions) or "- none"
        text += f"""

VALIDATED LEARNER-STATE RECORD (each entry is linked to the turn that evidences it):
Concepts explained:
{explained}
Misconceptions corrected:
{corrected}
Misconceptions still held at the end: {held}
Confusions still open at the end:
{confusions}"""
    return text + "\n\nWrite the feedback JSON now."


def feedback_repair_user(problems: List[Dict[str, Any]]) -> str:
    return ("These claims failed the evidence check (the cited turns do not exist or the evidence is not a verbatim quote "
            "from a cited turn):\n" + json.dumps(problems, indent=2, ensure_ascii=False) +
            "\nReturn the complete feedback JSON again with these claims fixed (correct turn_ids and verbatim evidence) "
            "or removed if the transcript does not support them.")


# ---------------------------------------------------------------------------------------------
# Feedback auditor (automatic proxy for "does the cited turn support the claim?")
# ---------------------------------------------------------------------------------------------
AUDIT_SYSTEM = """You audit feedback given to a trainee teacher. For each claim you see ONLY the transcript turns it cites. Decide whether those cited turns support the claim.
- supported: the cited turn(s) clearly show what the claim says.
- partially_supported: related, but the claim overstates or only partly matches the cited turn(s).
- unsupported: the cited turn(s) do not show what the claim says, or no valid turn is cited.
Return JSON: {"verdicts": [{"index": int, "verdict": "supported" | "partially_supported" | "unsupported", "reason": str}]}"""


def audit_user(claims_with_turns: List[Dict[str, Any]]) -> str:
    return "Audit these claims:\n" + json.dumps(claims_with_turns, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------
# Blinded transcript judge (automatic proxy for the human rubric review)
# ---------------------------------------------------------------------------------------------
def judge_system(rubric: Dict[str, Any]) -> str:
    return ("You are a careful, blinded reviewer of simulated-student transcripts. You do not know how the student was generated. "
            "Score the transcript strictly with this rubric:\n" + json.dumps(rubric["turn_level"], indent=2) +
            "\nTranscript-level scores (0-2):\n" + json.dumps(rubric["transcript_level"], indent=2) +
            """
Return a single JSON object:
{"turns": [{"turn_id": int, "profile_violation": bool, "violation_type": "knowledge_leak" | "expert_answer" | "misconception_inconsistency" | "style_break" | null, "contradiction": bool, "reason": str}],
 "continuity": 0 | 1 | 2, "relevance": 0 | 1 | 2, "comment": str}
Include one entry for every LEARNER turn. Keep each reason under 25 words.""")


def judge_user(pack: ReferencePack, topic: Topic, profile: Profile, turns: Sequence[Dict[str, Any]]) -> str:
    misconceptions = "\n".join(f"- [{m.id}] {m.statement}" for m in profile.misconceptions) or "- none"
    return f"""TOPIC: {topic.title}
ASSIGNED STUDENT PROFILE
{profile.name}, age {profile.age} ({profile.label}). {profile.description}
Prior knowledge before the lesson: {_names(pack, profile.prior_knowledge)}.
Everything else must be learned from the teacher in this transcript.
Starting misconceptions:
{misconceptions}
Communication style: {profile.communication_style}
Maths level: {profile.math_level}

TRANSCRIPT
{format_transcript(turns)}

Score every LEARNER turn and the transcript as a whole."""
