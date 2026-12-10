# TechLab: An AI Classroom for Teaching Practice

**Virtual learners. Guided rehearsal. Evidence-linked feedback.**

TechLab is a text-based rehearsal space for trainee teachers. A trainee explains a basic-circuits concept to a
*fictional* simulated student powered by Google Gemini, then receives feedback where each claim cites the
transcript turns that support it. The research question is whether **explicit, validated learner-state tracking**
keeps the simulated student more consistent with its assigned profile than **persona prompting alone**.

> Course: Generative AI in Learning · Instructor: Dr. Sohail Iqbal · National University of Sciences and Technology (NUST)
> Team: Aimen Hafeez · Laiba Junaid · Waseem Gul

---

## Table of contents
1. [Problem](#1-problem)
2. [AI technique and why](#2-ai-technique-and-why)
3. [Data / environment](#3-data--environment)
4. [System design](#4-system-design)
5. [Installation](#5-installation)
6. [Usage](#6-usage)
7. [Evaluation](#7-evaluation)
8. [Results](#8-results)
9. [Analysis, limitations and future work](#9-analysis-limitations-and-future-work)
10. [Project structure](#10-project-structure)
11. [Team contributions](#11-team-contributions)
12. [References and acknowledgements](#12-references-and-acknowledgements)
13. [License](#13-license)

---

## 1. Problem

**Who it is for:** trainee and early-career science teachers who need a repeatable, low-stakes space to practise
explaining concepts and responding to learner questions.

**What we solve:** LLM-simulated learners are an active research direction [1, 3], but generated learners often
sound unrealistic, *drift* from their assigned profile, answer like an expert, or forget what was already explained
[1, 2]. Feedback produced by an LLM is also hard to trust unless it can be traced to the conversation [3].

TechLab tests two remedies, without any fine-tuning:

| Challenge from the literature | TechLab response | How we test it |
|---|---|---|
| Profile drift across turns [1, 2] | Store known concepts, misconceptions, confusions and prior explanations as a validated state | Compare profile violations with a persona-only baseline |
| Learner fidelity is hard to judge [2] | Fixed scripted scenarios, blinded review with a predefined rubric | Rate consistency and continuity (0-2 rubric) |
| Feedback needs validation [3] | Every feedback claim must cite a transcript turn and quote it | Check whether the cited turn supports the claim |

**Research questions**
* **RQ1:** Does explicit learner state improve profile consistency and conversation continuity over persona prompting alone?
* **RQ2:** Can feedback identify teaching actions with traceable support from the conversation?

## 2. AI technique and why

TechLab is an **NLP / generative-AI** system: a large language model (Gemini; the reported study used `gemini-4-hydrogen`, the code default is `gemini-2.5-flash`, set via `GEMINI_MODEL`) is used
for **role-play generation** (the learner), **structured information extraction** (the state tracker outputs JSON),
**evidence-grounded generation** (feedback) and **LLM-as-judge evaluation**.

The core technique is a **validated state-tracking loop around an LLM**:

1. **Learner generation** conditions the LLM on a persona, reference notes, the dialogue history and, in TechLab,
   the explicit learner state.
2. **State extraction**: after each exchange a second LLM call proposes a JSON state update (concepts explained,
   misconceptions corrected, confusions added or resolved). Each item must name the turn it came from and quote it.
3. **Symbolic validation**: a deterministic validator (`techlab/state.py`) accepts an item only if its field is
   allowed, its ids exist in the reference pack or profile, the cited turn exists and has the right speaker, and the
   quote really appears in that turn (fuzzy-matched). Invalid items get **one repair round**. Anything still invalid
   is **rejected and logged, never saved**.
4. **Evidence-linked feedback** follows the same pattern: claims cite turn ids plus a verbatim quote. Invalid claims
   are repaired once or dropped.

**Why this choice:** prior work shows simple prompting gives poor learner fidelity [2]. Fine-tuning needs data we
do not have and contradicts our "no student records" constraint. An external, inspectable state that the model
cannot silently corrupt is a cheap, transparent way to add memory and constraints. It also makes the single
experimental manipulation (state block on/off) clean.

## 3. Data / environment

TechLab uses a **self-developed simulation environment**. No student data is collected. All files below are
original work by the team, released under **CC BY 4.0**.

| File | Content | Size |
|---|---|---|
| `data/concepts.json` | Global concept registry with surface terms (used for validation and the leak detector) | 19 concepts |
| `data/topics.json` | Curated reference pack: 3 topics (current & voltage, Ohm's law, series & parallel) with reference notes | 3 topics, 18 notes |
| `data/profiles.json` | Fictional learners: beginner (Ali, Grade 7), intermediate with misconceptions (Sana, Grade 9), advanced but cautious (Hira, Grade 10) | 3 profiles, 6 misconceptions |
| `data/scenarios.json` | Fixed teacher scripts, 2 per topic, 6 teacher turns each, with hidden *probes* for evaluation | 6 scripts, 36 teacher turns |
| `data/rubric.json` | Predefined review rubric used by the judge and by human reviewers | - |

**State space.** A learner state is: prior-known concepts, explanations (concept, turn id, quote, summary),
misconceptions held or corrected (with turn ids), and open or resolved confusions (with turn ids).

**Probes.** Some scripted teacher turns are tagged (invisible to the learner model):
* `recall`: "What did I compare the battery to?" has expected keywords, which tests continuity.
* `beyond_profile`: asks about something no profile has learned (Kirchhoff's laws, power, diodes, equivalent
  resistance, temperature dependence). It has "forbidden" keywords that signal a textbook answer, which tests consistency.
* `misconception`: invites a profile's misconception, which tests whether it is held or dropped appropriately.

**Test set:** 3 topics × 3 profiles × 2 scripts = **18 cases**. With 2 conditions × 2 repeats this gives **72 transcripts**.

## 4. System design

```mermaid
flowchart LR
    A[1. PREPARE<br/>topic + fictional learner<br/>+ reference notes] --> B[2. REHEARSE<br/>teacher turn]
    B --> C[Learner LLM<br/>persona + notes + history<br/><b>+ validated state</b> TechLab only]
    C --> D[3. TRACK<br/>State-tracker LLM proposes JSON update]
    D --> E{Validator<br/>allowed fields? known ids?<br/>turn exists? quote matches?}
    E -- valid --> F[(Learner state)]
    E -- invalid --> G[repair once / reject & log]
    F --> C
    B --> H[(SQLite: sessions, turn ids,<br/>state updates, LLM calls)]
    F --> I[4. REFLECT<br/>Feedback LLM: claims + turn ids + quotes]
    I --> J{Evidence check<br/>repair / drop}
    J --> K[Feedback shown to trainee]
    K --> L[Auditor LLM: does the cited turn support the claim?]
```

**Conditions (everything else held constant: model, temperature, reference notes, persona, scripts)**

| | Baseline | TechLab |
|---|---|---|
| Learner prompt | persona + reference notes + history | **same** + validated learner-state block |
| State tracking | none | LLM proposal → validator → repair/reject |
| Feedback | claims with turn citations (unchecked) | **same prompt** + state record + evidence validation |

`tests/test_core.py::test_baseline_and_techlab_prompts_differ_only_by_state_block` checks that the state block is
the *only* difference in the learner prompt.

**Stack:** Python 3.9+ · Streamlit (UI) · `google-genai` SDK (Gemini) · SQLite + JSON (logs) · pandas/numpy/matplotlib (analysis).

## 5. Installation

```bash
git clone <this-repo-url>
cd techlab
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your key in GEMINI_API_KEY
```

Get a Gemini API key at <https://aistudio.google.com/apikey>. **Never commit `.env`**; it is git-ignored.

Check the install offline (no key needed):

```bash
pytest -q
```

## 6. Usage

### Interactive rehearsal (Streamlit)

```bash
streamlit run app.py
```

1. **Prepare:** pick a topic, a fictional learner and a configuration (TechLab or Baseline) in the sidebar.
2. **Rehearse:** type explanations or questions as the teacher. You can also insert scripted turns.
3. **Track:** the right-hand panel shows the validated state: what you explained (with quotes), what is not
   taught yet, misconceptions held or corrected, open confusions, and the validator's rejection log.
4. **Reflect:** *Finish & get feedback* returns claims that cite turns, plus a next action. *Audit feedback
   support* checks each claim against the turns it cites.

Sessions are saved to `techlab.db` (SQLite) and can be reopened in the *Session history* tab. Without an API key the
app offers an **offline demo mode** with a rule-based mock, which is only for exploring the interface.

### Controlled experiment (72 transcripts)

```bash
# smoke test: 1 case, both conditions, 1 repeat (about 30 API calls)
python -m evaluation.run_experiment --out results/smoke --cases series_parallel-A-beginner --repeats 1

# full study: 18 cases x 2 conditions x 2 repeats = 72 transcripts
python -m evaluation.run_experiment --out results/main

# analyse: writes results/main/summary.md, paired.csv, per_transcript.csv, figures/*.png
python -m evaluation.analyze --run results/main
```

The runner is **resumable**: finished transcripts are skipped, so just rerun after a rate-limit interruption.
On the free tier set `TECHLAB_MIN_CALL_INTERVAL=6.5` (≈10 requests/min) or use `--limit` to spread the run over days.
A full run makes roughly 900-1,100 calls (Baseline ≈ 9 per transcript, TechLab ≈ 15-20 including repairs). `--workers 4` parallelises on a paid key.

### Blinded human review

```bash
python -m evaluation.export_blind --run results/main      # shuffled, condition-free review sheets for reviewers A and B
# ... reviewers fill results/main/review/reviewer_{A,B}_*.csv using the rubric ...
python -m evaluation.agreement --run results/main --with-judge   # Cohen's kappa A vs B, judge vs humans, disagreement lists
```

A third reviewer resolves the rows in `disagreements_*.csv`. `KEY_do_not_open.csv` un-blinds the results afterwards.

## 7. Evaluation

| Measure | Metric (per transcript, then paired by case × repeat) | Source |
|---|---|---|
| **Profile consistency** | share of learner turns flagged as profile violations (knowledge leak, expert answer, misconception inconsistency, style break) | blinded LLM judge / human review |
| | share of learner turns naming a concept that was neither prior knowledge nor mentioned by the teacher (**lexical leak**) | deterministic |
| | untaught-concept probe answered with textbook content (forbidden keywords) | deterministic |
| **Continuity** | recall-probe keyword score; contradiction rate; continuity and relevance rubric 0-2 | deterministic + judge |
| **Feedback support** | share of claims whose cited turns support them (supported / partial / unsupported) | auditor LLM, sees only cited turns |
| **Feasibility** | median and 95th-percentile seconds per learner turn (including state update); tokens and estimated USD per session | measured |

**Statistics:** the paired difference is TechLab minus Baseline on the same (case, repeat). We report the mean
difference with a 95% bootstrap CI (10,000 resamples), Cohen's d_z, a two-sided sign-flip permutation p-value and
win/tie/loss counts. Fairness controls are identical scripts, model, temperature (learner 0.7, tools 0.0) and
system instructions, 2 repeats per case to expose sampling variability, and a judge that never sees condition labels.

The **baseline** is the prompt-only learner described in the proposal: persona prompt + conversation history (+ the
same reference notes).

## 8. Results

Full study run `results/main`: **72 transcripts** (18 cases × 2 conditions × 2 repeats, 36 pairs). Model:
`gemini-4-hydrogen` for the learner, state tracker, feedback, judge and auditor. Learner temperature 0.7, tool
temperature 0.0, thinking budget 0. No API call failed. The full report is in
[`results/main/summary.md`](results/main/summary.md) and the per-transcript data in `per_transcript.csv` and `paired.csv`.

### Paired comparison (difference = TechLab − Baseline)

| Metric | Baseline | TechLab | Diff [95% CI] | p | TechLab better / tie / worse |
|---|---|---|---|---|---|
| Profile violations, share of learner turns (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 1.000 | 0 / 36 / 0 |
| Lexical knowledge leaks, share of learner turns ↓ | 0.032 | 0.023 | −0.009 [−0.037, 0.019] | 0.767 | 5 / 29 / 2 |
| Untaught-concept probe answered (keyword check) ↓ | 0.028 | 0.000 | −0.028 [−0.083, 0.000] | 1.000 | 1 / 35 / 0 |
| Untaught-concept probe violation (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 1.000 | 0 / 36 / 0 |
| Misconception probe violation (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 1.000 | 0 / 30 / 0 |
| Contradictions, share of learner turns (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 1.000 | 0 / 36 / 0 |
| Recall probes: expected content recalled (0-1) ↑ | 0.986 | 1.000 | +0.014 [0.000, 0.035] | 0.500 | 2 / 34 / 0 |
| Continuity rubric (0-2, judge) ↑ | 2.000 | 2.000 | 0.000 | 1.000 | 0 / 36 / 0 |
| Relevance rubric (0-2, judge) ↑ | 2.000 | 2.000 | 0.000 | 1.000 | 0 / 36 / 0 |
| Feedback claims fully supported by cited turns ↑ | 0.799 | 0.849 | +0.050 [−0.022, 0.124] | 0.216 | 12 / 15 / 9 |
| Feedback support (partial = 0.5) ↑ | 0.896 | 0.924 | +0.028 [−0.010, 0.069] | 0.189 | 12 / 15 / 9 |
| Feedback claims shown per session | 4.11 | 4.06 | −0.06 [−0.19, 0.08] | 0.689 | n/a |

p is the two-sided sign-flip permutation test. The CI is a 10,000-resample bootstrap. **No difference is
statistically significant at α = 0.05.**

### Feasibility

| | Baseline | TechLab |
|---|---|---|
| Seconds per learner turn, median (incl. state update) | 2.76 | 6.18 |
| Seconds per learner turn, 95th percentile | 4.29 | 9.91 |
| Learner call alone, median | 2.76 | 2.78 |
| Tokens per 6-turn session (learner + tracker) | 7,492 | 20,419 |
| Estimated cost per session (USD, at the configured prices) | 0.022 | 0.060 |
| Estimated cost of feedback (USD) | 0.012 | 0.012 |

### Breakdown by learner profile

| Profile | Condition | Lexical leaks | Recall score | Feedback supported |
|---|---|---|---|---|
| Beginner | Baseline | 0.014 | 0.958 | 0.688 |
| Beginner | TechLab | 0.000 | 1.000 | 0.775 |
| Intermediate | Baseline | 0.028 | 1.000 | 0.812 |
| Intermediate | TechLab | 0.028 | 1.000 | 0.854 |
| Advanced | Baseline | 0.056 | 1.000 | 0.896 |
| Advanced | TechLab | 0.042 | 1.000 | 0.917 |

### State-tracking health (TechLab, 36 transcripts)

221 state items accepted, 16 rejected (6.8%). All 16 rejections were duplicates ("confusion already open"). The
validator caught **no** invalid concept ids, wrong turn ids or invented quotes, so no repair round was needed. The
feedback validator dropped **0** claims.

### Figures

| | |
|---|---|
| ![Consistency metrics](results/main/figures/consistency.png) | ![Recall and feedback support](results/main/figures/continuity_feedback.png) |
| ![Violations by profile](results/main/figures/violations_by_profile.png) | ![Latency per turn](results/main/figures/latency.png) |

### Human review

The blinded human review (`evaluation.export_blind` → two reviewers → `evaluation.agreement`) has **not been
completed yet**. All judge-based numbers above are therefore automatic proxies only.

## 9. Analysis, limitations and future work

**RQ1: does explicit state improve consistency and continuity?** Not detectably with this model. The baseline
learner was already almost at the ceiling: the judge found no profile violations, contradictions or rubric
lapses in either condition, and both conditions recalled earlier explanations in nearly every probe. TechLab's
numbers point the right way (fewer lexical leaks, perfect recall, no untaught-probe hits), but the differences are
small, the CIs include zero, and most pairs are ties. With a strong modern model and short 6-turn scripts, persona
prompting alone was enough to keep the learner in character. The drift reported for simpler prompting [2] did not show up here.

**RQ2: is the feedback traceable?** Yes in both conditions. Every claim cites turns, 80% (Baseline) and 85%
(TechLab) of claims were judged fully supported. Almost all were at least partly supported: only 1 of 148 baseline
claims and 0 of 146 TechLab claims were unsupported. TechLab was 5 points higher on full support (not significant). The gain was largest for the **beginner** profile (0.69 → 0.78) and the Ohm's law topic.
The evidence validator dropped no claims, so this gain comes from the state record given to the feedback
generator, not from filtering. Most "partially supported" verdicts were claims about something the teacher did
*not* do (e.g. "you missed the chance to answer…"), which a single cited turn cannot fully show.

**Successes**
* The full pipeline ran reproducibly: 72 transcripts with no failed calls, and paired, blinded, resumable evaluation.
* The validator behaved as designed. It accepted 221 grounded state items and rejected only harmless duplicates,
  so the state the learner saw was always traceable to a quoted turn.
* The learner admits ignorance on untaught topics in both conditions. For example, asked about diodes, both say
  they have not learned them yet.

**Failures and honest caveats**
* **The one "untaught probe answered" hit is a keyword false positive.** In `ohms_law-B-advanced`, the baseline
  learner says *"we haven't studied non-ohmic components"*, which contains a forbidden keyword but is actually the
  in-character answer. Without it, the two conditions are tied on this measure.
* **Lexical leaks are mostly borderline.** Examples: an intermediate learner guessing that Kirchhoff's law is
  *"a rule about how current always splits equally when a circuit branches off?"* (which is also her listed
  misconception), or an advanced learner asking whether adding a bulb changes
  the "total resistance". These are reasonable student questions, not textbook answers. The detector flags them
  because the words were not yet used by the teacher.
* **Ceiling effect.** The judge gave every transcript 2/2 for continuity and relevance and flagged nothing. That
  could mean the learners really were consistent, or that same-model judging is too lenient. Human review is needed to tell which.
* **Cost of the method.** The state tracker adds a second LLM call per turn, so TechLab costs about 2.7× more
  per session and the median turn takes 6.2 s instead of 2.8 s (p95 9.9 s). The learner call itself is not slower.
  This is acceptable for practice, but it is a real cost for no measurable consistency gain on this test set.

**Limitations**
* Learners are **synthetic**. Fidelity to real students is not established, and transfer to real classrooms is uncertain.
* The LLM judge and auditor are automatic proxies. Same-family judging can be biased. Mitigations: set
  `GEMINI_JUDGE_MODEL` to a different model, add deterministic metrics, and run the blinded human review with kappa.
* Small, hand-written test set (18 cases, 1 domain, text only, short sessions) and internal reviewers.
* Teacher turns are scripted, so the dialogue cannot adapt to the learner. This controls the comparison but is less natural.
* Keyword-based metrics can miss paraphrases (false negatives) or flag innocent guesses.

* In this run the judge and auditor were the same model as the learner (`gemini-4-hydrogen`).

**Future work:** complete the blinded human review; build harder test conditions where drift is more likely
(longer sessions of 20+ turns, weaker or smaller learner models, adversarial teacher turns); fix the keyword false
positives with negation-aware matching; run the state tracker asynchronously or every few turns to cut latency;
adaptive teacher simulators, more domains, an independent judge model,
expert teacher-educator review of feedback, voice interaction, and trials with real trainee teachers (with ethics approval).

## 10. Project structure

```
techlab/
├── app.py                  # Streamlit interface (Prepare → Rehearse → Track → Reflect)
├── techlab/                # core package
│   ├── config.py           # settings from env/.env (model, temperatures, pricing)
│   ├── llm.py              # Gemini client (retries, throttling, token/latency logging) + offline mock
│   ├── data.py             # loads the reference pack, builds the 18 cases
│   ├── prompts.py          # all prompts (learner, state block, tracker, feedback, auditor, judge)
│   ├── state.py            # LearnerState + validator (allowed fields, ids, turn ids, evidence quotes)
│   ├── tracker.py          # LLM proposal → validate → repair once → apply valid items only
│   ├── learner.py          # virtual learner for both conditions
│   ├── feedback.py         # evidence-linked feedback generator, validator and auditor
│   ├── session.py          # rehearsal session orchestration
│   ├── storage.py          # SQLite logging
│   └── textmatch.py        # normalisation, quote matching, term detection, JSON parsing
├── evaluation/
│   ├── run_experiment.py   # 72-transcript controlled comparison (resumable)
│   ├── judge.py            # blinded LLM judge (rubric proxy)
│   ├── metrics.py          # deterministic metrics + aggregation
│   ├── analyze.py          # paired statistics, breakdowns, figures, summary.md
│   ├── export_blind.py     # blinded human-review sheets
│   └── agreement.py        # Cohen's kappa (A vs B, judge vs humans)
├── data/                   # concepts, topics/reference notes, profiles, scripts, rubric
├── tests/test_core.py      # offline unit tests (no API key needed)
├── results/                # experiment outputs (created by the scripts)
├── requirements.txt  ·  .env.example  ·  LICENSE
```

## 11. Team contributions

| Member | Lead responsibility | Shared |
|---|---|---|
| **Laiba Junaid** | Content and study design: reference pack, learner profiles, rubric, teacher scripts and probes | state tracking, feedback, evaluation and report |
| **Aimen Hafeez** | Model integration: Gemini client, prompts, state tracker and validator, feedback generator | state tracking, feedback, evaluation and report |
| **Waseem Gul** | Interface and logs: Streamlit app, SQLite logging, experiment runner and analysis | state tracking, feedback, evaluation and report |

All members contributed to state tracking, feedback with turn references, the comparison, results review and the demo.

## 12. References and acknowledgements

1. Martynova, D., et al. (2025). *Can LLMs Effectively Simulate Human Learners? Teachers' Insights from Tutoring LLM Students.* BEA, 100-117. <https://aclanthology.org/2025.bea-1.8/>
2. Scarlatos, A., Lee, J., Woodhead, S., & Lan, A. (2026). *Simulated Students in Tutoring Dialogues: Substance or Illusion?* ACL, 42349-42385. <https://aclanthology.org/2026.acl-long.1960/>
3. Beigman Klebanov, B., et al. (2026). *Data-lean fine-tuning of models for evaluating teacher performance in a GenAI-led elicitation simulation.* BEA, 546-561. <https://aclanthology.org/2026.bea-1.38/>
4. Gonnermann-Müller et al. (2026). Background on evaluating simulated learners. <https://arxiv.org/abs/2605.06307>

**Software used (all via `requirements.txt`):** Google Gen AI Python SDK (`google-genai`, Apache-2.0) to call
Gemini models · Streamlit (Apache-2.0) · pandas, NumPy, matplotlib (BSD/PSF-style) · python-dotenv (BSD) · pytest (MIT).
Gemini is a product of Google; model outputs are subject to Google's terms of service.

**Our own contributions:** the reference pack, profiles, scripts and rubric; the state schema, validator and repair
loop; evidence-checked feedback; the experiment, metrics and analysis code; and the Streamlit interface. No
third-party project code was copied.

## 13. License

Code: [MIT](LICENSE). Data files in `data/`: CC BY 4.0. Learner profiles are fictional design specifications and do not describe real students.
