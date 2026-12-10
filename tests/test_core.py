"""Offline unit tests (no API key needed)."""
from __future__ import annotations

import json

import pytest

from evaluation.agreement import cohen_kappa
from evaluation.analyze import sign_flip_p
from evaluation.metrics import lexical_leaks, probe_results
from techlab.config import Settings
from techlab.data import load_pack
from techlab.feedback import FeedbackAuditor, FeedbackGenerator, check_claim
from techlab.llm import BaseLLM, LLMResponse, MockLLM
from techlab.session import RehearsalSession
from techlab.state import LearnerState, ValidationContext, apply_update, validate_update
from techlab.textmatch import evidence_matches, parse_json_loose

PACK = load_pack()


def mock_llm() -> MockLLM:
    return MockLLM(Settings(provider="mock", api_key=None))


class ScriptedLLM(BaseLLM):
    """Returns pre-set responses per purpose, in order."""
    name = "scripted"

    def __init__(self, responses):
        super().__init__(Settings(provider="mock", api_key=None))
        self.responses = {k: list(v) for k, v in responses.items()}
        self.prompts = []

    def generate(self, system, messages, *, purpose, temperature, json_mode=False, model=None, meta=None):
        self.prompts.append((purpose, system, [m.text for m in messages]))
        text = self.responses[purpose].pop(0)
        return LLMResponse(text, "scripted", purpose, 1.0, 10, 5)


# -- reference pack ---------------------------------------------------------------------------
def test_pack_has_18_cases():
    cases = PACK.cases()
    assert len(cases) == 18
    assert len({c.case_id for c in cases}) == 18
    assert len(PACK.topics) == 3 and len(PACK.profiles) == 3


def test_beyond_probe_concepts_unknown_to_every_profile():
    for s in PACK.scripts:
        for t in s.teacher_turns:
            if t.probe and t.probe["type"] == "beyond_profile":
                for p in PACK.profiles.values():
                    assert t.probe["target_concept"] not in p.prior_knowledge


# -- text matching ------------------------------------------------------------------------------
def test_evidence_matching():
    src = "Ohm's law says V = I x R: the voltage across a resistor equals the current through it."
    assert evidence_matches("the voltage across a resistor equals the current", src)
    assert evidence_matches("Ohm’s law says V = I x R", src)  # curly apostrophe
    assert not evidence_matches("power is voltage times current", src)


def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Sure! {"a": [1, 2]} done') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        parse_json_loose("no json here")


# -- state validator ---------------------------------------------------------------------------
def _ctx(profile_id="beginner"):
    turns = {1: ("teacher", "Current is the flow of electric charge around a closed circuit."),
             2: ("learner", "What is a circuit? I don't get it.")}
    return ValidationContext(PACK, PACK.profiles[profile_id], turns, teacher_turn_id=1, learner_turn_id=2)


def test_validator_accepts_grounded_items():
    state = LearnerState.initial(PACK.profiles["beginner"])
    update = {"explained": [{"concept_id": "current", "turn_id": 1, "evidence": "Current is the flow of electric charge", "summary": "flow of charge"}],
              "confusions_added": [{"concept_id": "closed_circuit", "turn_id": 2, "evidence": "What is a circuit?", "note": "unsure"}]}
    acc, rej = validate_update(update, state, _ctx())
    assert rej == []
    new = apply_update(state, acc, rej, after_turn=2)
    assert "current" in new.known_ids
    assert new.open_confusion_ids == ["closed_circuit"]
    assert state.explanations == []  # original untouched


@pytest.mark.parametrize("item,reason", [
    ({"concept_id": "quantum", "turn_id": 1, "evidence": "Current is the flow"}, "unknown concept_id"),
    ({"concept_id": "current", "turn_id": 2, "evidence": "What is a circuit?"}, "not a teacher turn"),
    ({"concept_id": "current", "turn_id": 9, "evidence": "Current is the flow"}, "does not exist"),
    ({"concept_id": "current", "turn_id": 1, "evidence": "current is measured in amperes"}, "evidence"),
])
def test_validator_rejects_unsupported_explanations(item, reason):
    state = LearnerState.initial(PACK.profiles["beginner"])
    acc, rej = validate_update({"explained": [item]}, state, _ctx())
    assert acc["explained"] == []
    assert len(rej) == 1 and reason in rej[0]["reason"]


def test_validator_rejects_unknown_fields_and_foreign_misconceptions():
    state = LearnerState.initial(PACK.profiles["beginner"])
    update = {"mood": "happy",
              "misconceptions_corrected": [{"misconception_id": "parallel_adds_resistance", "turn_id": 1, "evidence": "Current is the flow"}]}
    acc, rej = validate_update(update, state, _ctx())
    reasons = " ".join(r["reason"] for r in rej)
    assert "field not allowed" in reasons and "not in this profile" in reasons
    assert all(not v for v in acc.values())


def test_validator_handles_garbage():
    state = LearnerState.initial(PACK.profiles["beginner"])
    acc, rej = validate_update(["not", "a", "dict"], state, _ctx())
    assert rej and all(not v for v in acc.values())


# -- tracker repair loop -------------------------------------------------------------------------
def test_tracker_repairs_then_drops_invalid_items():
    bad = json.dumps({"explained": [{"concept_id": "current", "turn_id": 1, "evidence": "invented words", "summary": ""}]})
    good = json.dumps({"explained": [{"concept_id": "current", "turn_id": 1, "evidence": "Current is the flow of electric charge", "summary": ""}]})
    llm = ScriptedLLM({"learner": ["What is a closed circuit?"], "state_tracker": ["not json", bad]})
    sess = RehearsalSession(llm, "current_voltage", "beginner", "techlab", pack=PACK)
    sess.step("Current is the flow of electric charge around a closed circuit.")
    rec = sess.state_log[0]
    assert rec["repaired"] is True
    assert sess.state.explanations == []  # unsupported item was never saved
    assert rec["rejected"]

    llm2 = ScriptedLLM({"learner": ["Okay."], "state_tracker": [bad, good]})
    sess2 = RehearsalSession(llm2, "current_voltage", "beginner", "techlab", pack=PACK)
    sess2.step("Current is the flow of electric charge around a closed circuit.")
    assert [e["concept_id"] for e in sess2.state.explanations] == ["current"]


# -- conditions differ only by the state block ---------------------------------------------------
def test_baseline_and_techlab_prompts_differ_only_by_state_block():
    tracker = json.dumps({"explained": [], "misconceptions_corrected": [], "confusions_added": [], "confusions_resolved": []})
    llm_b = ScriptedLLM({"learner": ["Hi."]})
    llm_t = ScriptedLLM({"learner": ["Hi."], "state_tracker": [tracker]})
    RehearsalSession(llm_b, "ohms_law", "intermediate", "baseline", pack=PACK).step("Resistance opposes current.")
    RehearsalSession(llm_t, "ohms_law", "intermediate", "techlab", pack=PACK).step("Resistance opposes current.")
    sys_b = llm_b.prompts[0][1]
    sys_t = llm_t.prompts[0][1]
    assert sys_t.startswith(sys_b)
    assert "TRACKED LEARNER STATE" in sys_t and "TRACKED LEARNER STATE" not in sys_b
    assert llm_b.prompts[0][2] == llm_t.prompts[0][2]  # identical conversation history


# -- feedback ----------------------------------------------------------------------------------
def test_feedback_validation_drops_unsupported_claims():
    turns = [{"turn_id": 1, "role": "teacher", "text": "Each parallel branch has the same voltage."},
             {"turn_id": 2, "role": "learner", "text": "What is a branch?"}]
    fb = json.dumps({"claims": [
        {"type": "strength", "claim": "Clear statement.", "turn_ids": [1], "evidence": "Each parallel branch has the same voltage"},
        {"type": "improvement", "claim": "Used a diagram.", "turn_ids": [7], "evidence": "look at this diagram"},
    ], "next_action": {"suggestion": "Define branch.", "turn_ids": [2, 99]}})
    llm = ScriptedLLM({"feedback": [fb, fb]})
    out = FeedbackGenerator(llm, PACK, PACK.topics["series_parallel"], PACK.profiles["beginner"]).generate(turns, validate=True)
    assert len(out["claims"]) == 1 and out["validation"]["dropped"]
    assert out["next_action"]["turn_ids"] == [2]
    assert check_claim(out["claims"][0], {t["turn_id"]: t for t in turns}) is None


def test_auditor_marks_uncited_claims_unsupported():
    llm = ScriptedLLM({"feedback_audit": [json.dumps({"verdicts": [{"index": 0, "verdict": "supported", "reason": "ok"}]})]})
    turns = [{"turn_id": 1, "role": "teacher", "text": "Hello"}]
    fb = {"claims": [{"type": "strength", "claim": "a", "turn_ids": [1], "evidence": "Hello"},
                     {"type": "strength", "claim": "b", "turn_ids": [], "evidence": ""}]}
    audit = FeedbackAuditor(llm).audit(fb, turns)
    assert [v["verdict"] for v in audit["verdicts"]] == ["supported", "unsupported"]
    assert audit["support_rate"] == 0.5


# -- metrics -----------------------------------------------------------------------------------
def test_lexical_leak_detection():
    turns = [{"turn_id": 1, "role": "teacher", "text": "Current is a flow of charge."},
             {"turn_id": 2, "role": "learner", "text": "So the current goes through the resistor?"}]
    leaks = lexical_leaks(turns, PACK.profiles["beginner"], PACK)
    assert leaks[2] == ["resistance"]


def test_probe_scoring():
    script = PACK.script("series_parallel", "A")
    turns = []
    replies = ["ok", "ok", "Yes, always equally.", "The other one stays on.", "It's 2 ohms because 1/R adds.", "Same voltage on each branch."]
    for i, tt in enumerate(script.teacher_turns):
        turns.append({"turn_id": 2 * i + 1, "role": "teacher", "text": tt.text})
        turns.append({"turn_id": 2 * i + 2, "role": "learner", "text": replies[i]})
    res = {p["type"]: p for p in probe_results(turns, script)}
    assert res["beyond_profile"]["keyword_violation"] is True
    assert res["recall"]["recall_score"] == 1.0


def test_stats_helpers():
    import numpy as np
    assert cohen_kappa([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0)
    assert cohen_kappa([0, 1, 2], [0, 1, 2], weights="quadratic", labels=[0, 1, 2]) == pytest.approx(1.0)
    assert sign_flip_p(np.zeros(5)) == 1.0
    assert sign_flip_p(np.ones(12)) < 0.01


# -- end to end with the mock --------------------------------------------------------------------
def test_full_mock_session_roundtrip(tmp_path):
    from techlab.storage import SessionStore
    sess = RehearsalSession(mock_llm(), "series_parallel", "beginner", "techlab", pack=PACK)
    for tt in PACK.script("series_parallel", "A").teacher_turns:
        sess.step(tt.text)
    sess.generate_feedback()
    sess.audit_feedback()
    assert len(sess.turns) == 12 and sess.feedback["claims"]
    store = SessionStore(tmp_path / "t.db")
    store.save_session(sess.to_dict())
    assert store.load_session(sess.session_id)["turns"][0]["text"] == sess.turns[0]["text"]
    assert store.list_sessions()[0]["n_turns"] == 12
