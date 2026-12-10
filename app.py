"""TechLab Streamlit interface: rehearse teaching with a virtual learner, inspect its tracked state, get evidence-linked feedback.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import streamlit as st

from techlab.config import RESULTS_DIR, get_settings
from techlab.data import load_pack
from techlab.feedback import VERDICT_SCORE
from techlab.llm import LLMError, get_llm
from techlab.session import RehearsalSession
from techlab.storage import SessionStore

st.set_page_config(page_title="TechLab", page_icon="⚡", layout="wide")

settings = get_settings()
pack = load_pack()
store = SessionStore(settings.db_path)

CONDITION_LABELS = {"techlab": "TechLab: persona + explicit learner state", "baseline": "Baseline: persona prompt only"}
VERDICT_ICON = {"supported": "✅", "partially_supported": "🟡", "unsupported": "❌"}


# ------------------------------------------------------------------------------------------------
# LLM + session helpers
# ------------------------------------------------------------------------------------------------
def get_client(provider: str):
    key = f"llm_{provider}"
    if key not in st.session_state:
        llm = get_llm(settings, provider)
        llm.add_listener(lambda rec: store.log_call(st.session_state.get("active_session_id"), rec))
        st.session_state[key] = llm
    return st.session_state[key]


def new_session(provider: str, topic_id: str, profile_id: str, condition: str) -> None:
    llm = get_client(provider)
    sess = RehearsalSession(llm, topic_id, profile_id, condition, pack=pack, meta={"source": "ui"})
    st.session_state.session = sess
    st.session_state.active_session_id = sess.session_id
    st.session_state.script_pos = 0


def save(sess: RehearsalSession) -> None:
    store.save_session(sess.to_dict(), source="ui")


def concept_name(cid: str) -> str:
    return pack.concepts[cid].name if cid in pack.concepts else cid


# ------------------------------------------------------------------------------------------------
# Sidebar: PREPARE
# ------------------------------------------------------------------------------------------------
with st.sidebar:
    st.title("⚡ TechLab")
    st.caption("An AI classroom for teaching practice")

    has_key = bool(settings.api_key)
    default_mock = settings.provider == "mock" or not has_key
    use_mock = st.toggle("Offline demo mode (mock LLM)", value=default_mock, disabled=not has_key,
                         help="Without a GEMINI_API_KEY the app runs a rule-based mock so you can explore the interface.")
    provider = "mock" if use_mock else "gemini"
    if provider == "gemini":
        st.success(f"Gemini: `{settings.model}`")
    else:
        st.warning("Mock LLM: responses are canned. Add GEMINI_API_KEY to `.env` for real learners." if not has_key else "Mock LLM selected.")

    st.subheader("1 · Prepare")
    topic_id = st.selectbox("Topic", list(pack.topics), format_func=lambda t: pack.topics[t].title)
    profile_id = st.selectbox("Fictional learner", list(pack.profiles), format_func=lambda p: f"{pack.profiles[p].name}: {pack.profiles[p].label}")
    condition = st.radio("Configuration", list(CONDITION_LABELS), format_func=CONDITION_LABELS.get)
    if st.button("Start new session", type="primary", width="stretch"):
        try:
            new_session(provider, topic_id, profile_id, condition)
        except LLMError as exc:
            st.error(str(exc))

    profile = pack.profiles[profile_id]
    with st.expander("Learner profile"):
        st.markdown(f"**{profile.name}**, age {profile.age}. {profile.description}")
        st.markdown("**Prior knowledge:** " + (", ".join(concept_name(c) for c in profile.prior_knowledge) or "none"))
        st.markdown("**Misconceptions:**\n" + "\n".join(f"- {m.statement}" for m in profile.misconceptions))
        st.markdown(f"**Style:** {profile.communication_style}")
    with st.expander("Reference notes"):
        for n in pack.topics[topic_id].reference_notes:
            st.markdown(f"- {n}")
    st.caption("Learners are fictional design specifications, not real students.")

sess: RehearsalSession = st.session_state.get("session")

tab_rehearse, tab_history, tab_results = st.tabs(["Rehearse", "Session history", "Evaluation results"])

# ------------------------------------------------------------------------------------------------
# Rehearse: REHEARSE -> TRACK -> REFLECT
# ------------------------------------------------------------------------------------------------
with tab_rehearse:
    if sess is None:
        st.info("Choose a topic, a fictional learner and a configuration in the sidebar, then press **Start new session**.")
        st.markdown(
            "**How it works.** You type an explanation or question as the teacher. The virtual learner replies in character. "
            "In the TechLab configuration a state tracker then records which concepts you explained, which misconceptions you "
            "corrected and which confusions are open. Every state change must quote the turn it came from or it is rejected. "
            "At the end you get feedback where each claim cites the transcript turns that support it."
        )
    else:
        st.markdown(f"**{sess.topic.title}** · learner **{sess.profile.name}** ({sess.profile.label}) · "
                    f"`{sess.condition}` · session `{sess.session_id}`")
        chat_col, state_col = st.columns([3, 2], gap="large")

        with chat_col:
            st.subheader("2 · Rehearse")
            for t in sess.turns:
                avatar = "🧑‍🏫" if t["role"] == "teacher" else "🧒"
                with st.chat_message("user" if t["role"] == "teacher" else "assistant", avatar=avatar):
                    st.caption(f"{'Teacher' if t['role'] == 'teacher' else 'Virtual learner'} · Turn {t['turn_id']}"
                               + (f" · {t['latency_ms'] / 1000:.1f}s" if t.get("latency_ms") else ""))
                    st.write(t["text"])

            scripts = [s for s in pack.scripts if s.topic_id == sess.topic.id]
            with st.expander("Need inspiration? Use a scripted teacher turn"):
                script = st.selectbox("Script", scripts, format_func=lambda s: f"{s.id}: {s.title}", key="script_pick")
                pos = st.session_state.get("script_pos", 0)
                if pos < len(script.teacher_turns):
                    st.caption(f"Next scripted turn ({pos + 1}/{len(script.teacher_turns)}):")
                    st.write(f"> {script.teacher_turns[pos].text}")
                    if st.button("Insert into the message box"):
                        st.session_state.teacher_draft = script.teacher_turns[pos].text
                        st.session_state.script_pos = pos + 1
                        st.rerun()
                else:
                    st.caption("Script finished.")

            with st.form("teacher_form", clear_on_submit=True):
                text = st.text_area("Your explanation or question (as the teacher)", key="teacher_draft", height=110)
                sent = st.form_submit_button("Send", type="primary")
            if sent and text.strip():
                with st.spinner(f"{sess.profile.name} is thinking…"):
                    try:
                        sess.step(text)
                        sess.feedback = sess.audit = None
                        save(sess)
                    except (LLMError, ValueError) as exc:
                        if sess.turns and sess.turns[-1]["role"] == "teacher":
                            sess.turns.pop()
                        st.error(f"Could not get a learner reply: {exc}")
                st.rerun()

        with state_col:
            st.subheader("3 · Track")
            if sess.state is None:
                st.info("The Baseline configuration keeps no explicit learner state: the learner only sees the persona prompt and the conversation history.")
            else:
                s = sess.state
                st.markdown("**Known before the lesson**")
                st.write(", ".join(concept_name(c) for c in s.prior_known) or "nothing technical")
                st.markdown("**Explained by you**")
                if s.explanations:
                    for e in s.explanations:
                        st.markdown(f"- **{concept_name(e['concept_id'])}** · turn {e['turn_id']}: “{e['evidence']}”")
                else:
                    st.caption("nothing yet")
                not_taught = [c for c in sess.topic.concepts if c not in s.known_ids]
                st.markdown("**Not taught yet**")
                st.write(", ".join(concept_name(c) for c in not_taught) or "everything in this topic has been covered")
                st.markdown("**Misconceptions**")
                for m in s.misconceptions_held:
                    st.markdown(f"- 🔴 {sess.profile.misconception(m).statement}")
                for m in s.misconceptions_corrected:
                    st.markdown(f"- 🟢 ~~{sess.profile.misconception(m['misconception_id']).statement}~~ corrected in turn {m['turn_id']}")
                st.markdown("**Open confusions**")
                if s.confusions:
                    for c in s.confusions:
                        st.markdown(f"- {concept_name(c['concept_id'])} (turn {c['turn_id']}): {c.get('note', '')}")
                else:
                    st.caption("none")
                rejected = [r for rec in sess.state_log for r in rec.get("rejected", [])]
                with st.expander(f"Validator log: {len(rejected)} rejected update item(s)"):
                    for rec in sess.state_log:
                        st.markdown(f"After turn {rec['after_turn']}: accepted "
                                    f"{sum(len(v) for v in rec['accepted'].values())}, rejected {len(rec['rejected'])}"
                                    + (" (repaired once)" if rec.get("repaired") else ""))
                        for r in rec["rejected"]:
                            st.caption(f"✗ {r['field']}: {r['reason']}: {json.dumps(r['item'])[:160]}")

        st.divider()
        st.subheader("4 · Reflect")
        b1, b2, b3 = st.columns(3)
        if b1.button("Finish & get feedback", disabled=not sess.turns, width="stretch"):
            with st.spinner("Writing evidence-linked feedback…"):
                try:
                    sess.generate_feedback()
                    sess.audit = None
                    save(sess)
                except LLMError as exc:
                    st.error(str(exc))
        if b2.button("Audit feedback support", disabled=sess.feedback is None, width="stretch"):
            with st.spinner("Checking each claim against the turns it cites…"):
                try:
                    sess.audit_feedback()
                    save(sess)
                except LLMError as exc:
                    st.error(str(exc))
        b3.download_button("Download session JSON", json.dumps(sess.to_dict(), indent=2, ensure_ascii=False),
                           file_name=f"techlab_{sess.session_id}.json", mime="application/json", width="stretch")

        if sess.feedback:
            turns_by_id = {t["turn_id"]: t for t in sess.turns}
            verdicts = {v["index"]: v for v in (sess.audit or {}).get("verdicts", [])}
            for i, c in enumerate(sess.feedback["claims"]):
                icon = "💪" if c["type"] == "strength" else "🛠️"
                badge = ""
                if i in verdicts:
                    badge = f" {VERDICT_ICON[verdicts[i]['verdict']]} *{verdicts[i]['verdict'].replace('_', ' ')}*"
                st.markdown(f"{icon} **{c['claim']}** (turn {', '.join(map(str, c['turn_ids'])) or '?'}){badge}")
                with st.expander("Evidence", expanded=False):
                    st.markdown(f"Quoted: “{c['evidence']}”")
                    for tid in c["turn_ids"]:
                        if tid in turns_by_id:
                            t = turns_by_id[tid]
                            st.caption(f"Turn {tid} ({t['role']}): {t['text']}")
                    if i in verdicts:
                        st.caption(f"Auditor: {verdicts[i]['reason']}")
            na = sess.feedback.get("next_action") or {}
            if na.get("suggestion"):
                st.success(f"**Next action:** {na['suggestion']}" + (f" (based on turn {', '.join(map(str, na['turn_ids']))})" if na.get("turn_ids") else ""))
            val = sess.feedback.get("validation", {})
            if val.get("validated"):
                st.caption(f"Evidence validator: {len(val.get('dropped', []))} unsupported claim(s) removed"
                           + (", one repair round used" if val.get("repaired") else "") + ".")
            if sess.audit:
                a = sess.audit
                st.caption(f"Audit: {a['supported']} supported, {a['partially_supported']} partially, {a['unsupported']} unsupported of {a['n_claims']} claims.")

        calls = sess.llm.calls
        if calls:
            tokens_in = sum(c.prompt_tokens for c in calls if c.ok)
            tokens_out = sum(c.output_tokens for c in calls if c.ok)
            lat = [t["latency_ms"] + (t.get("state_latency_ms") or 0) for t in sess.turns if t["role"] == "learner"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Last turn latency", f"{lat[-1] / 1000:.1f}s" if lat else "n/a")
            m2.metric("Tokens (client total)", f"{tokens_in + tokens_out:,}")
            m3.metric("Est. cost (client total)", f"${settings.cost_usd(tokens_in, tokens_out):.4f}")

# ------------------------------------------------------------------------------------------------
# History
# ------------------------------------------------------------------------------------------------
with tab_history:
    rows = store.list_sessions(100)
    if not rows:
        st.info("No saved sessions yet.")
    else:
        st.dataframe(rows, width="stretch", hide_index=True)
        sid = st.selectbox("Open a saved session", [r["session_id"] for r in rows])
        rec = store.load_session(sid)
        if rec:
            for t in rec["turns"]:
                st.markdown(f"**[{t['turn_id']}] {'Teacher' if t['role'] == 'teacher' else 'Learner'}:** {t['text']}")
            st.download_button("Download JSON", json.dumps(rec, indent=2, ensure_ascii=False), file_name=f"techlab_{sid}.json")

# ------------------------------------------------------------------------------------------------
# Evaluation results
# ------------------------------------------------------------------------------------------------
with tab_results:
    runs = sorted([p.parent for p in RESULTS_DIR.glob("*/summary.md")]) if RESULTS_DIR.exists() else []
    if not runs:
        st.info("No analysed runs yet. Run `python -m evaluation.run_experiment` and `python -m evaluation.analyze`.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name)
        md = (run / "summary.md").read_text(encoding="utf-8")
        st.markdown(re.sub(r"!\[.*?\]\(.*?\)\n?", "", md))
        figs = sorted((run / "figures").glob("*.png"))
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.stem.replace("_", " "))
