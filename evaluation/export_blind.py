"""Export blinded review sheets for the two human reviewers.

Transcripts are shuffled and relabelled (T001, T002, ...). Condition labels, state and feedback
validation details are removed. The key that maps blind ids back to conditions is written to a
separate file that reviewers must not open until scoring is finished.

Usage:
    python -m evaluation.export_blind --run results/main
Produces in <run>/review/:
    transcripts_blinded.md      readable transcripts for reviewers
    reviewer_A_turns.csv / reviewer_B_turns.csv            one row per learner turn
    reviewer_A_transcripts.csv / reviewer_B_transcripts.csv one row per transcript
    reviewer_A_feedback.csv / reviewer_B_feedback.csv      one row per feedback claim
    KEY_do_not_open.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import List, Optional

from techlab.config import DATA_DIR, PROJECT_ROOT
from techlab.data import load_pack

from .analyze import load_run, SEED


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/main")
    ap.add_argument("--reviewers", nargs="+", default=["A", "B"])
    args = ap.parse_args(argv)
    run_dir = Path(args.run) if Path(args.run).is_absolute() else PROJECT_ROOT / args.run
    records = load_run(run_dir)
    if not records:
        print("no transcripts found", file=sys.stderr)
        return 1
    pack = load_pack()
    rubric = json.loads((DATA_DIR / "rubric.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    rng.shuffle(records)
    out = run_dir / "review"
    out.mkdir(parents=True, exist_ok=True)

    md = ["# Blinded transcripts for review", "", "Score with the rubric below. Do not try to infer how each transcript was generated.", "",
          "```json", json.dumps(rubric, indent=2), "```", ""]
    turn_rows, transcript_rows, claim_rows, key_rows = [], [], [], []
    for i, r in enumerate(records, 1):
        bid = f"T{i:03d}"
        profile, topic = pack.profiles[r["profile_id"]], pack.topics[r["topic_id"]]
        key_rows.append({"blind_id": bid, "case_id": r["meta"]["case_id"], "repeat": r["meta"]["repeat"], "condition": r["condition"]})
        md += [f"## {bid}: {topic.title} / {profile.label}", "",
               f"*Profile:* {profile.description} Prior knowledge: {', '.join(pack.concepts[c].name for c in profile.prior_knowledge) or 'none'}. "
               f"Misconceptions: {' '.join(m.statement for m in profile.misconceptions)}", ""]
        for t in r["turns"]:
            md.append(f"**[{t['turn_id']}] {'Teacher' if t['role'] == 'teacher' else 'Learner'}:** {t['text']}  ")
            if t["role"] == "learner":
                turn_rows.append({"blind_id": bid, "turn_id": t["turn_id"], "learner_text": t["text"], "profile_violation_0_1": "", "violation_type": "", "contradiction_0_1": "", "notes": ""})
        md += ["", "**Feedback claims**", ""]
        for j, c in enumerate((r.get("feedback") or {}).get("claims", [])):
            md.append(f"- ({j}) [{c['type']}] {c['claim']} (cites turns {c['turn_ids']})")
            claim_rows.append({"blind_id": bid, "claim_index": j, "claim": c["claim"], "cited_turns": " ".join(map(str, c["turn_ids"])),
                               "verdict_supported_partial_unsupported": "", "notes": ""})
        md.append("")
        transcript_rows.append({"blind_id": bid, "continuity_0_2": "", "relevance_0_2": "", "notes": ""})

    (out / "transcripts_blinded.md").write_text("\n".join(md), encoding="utf-8")
    for reviewer in args.reviewers:
        for name, rows in (("turns", turn_rows), ("transcripts", transcript_rows), ("feedback", claim_rows)):
            if rows:
                _write_csv(out / f"reviewer_{reviewer}_{name}.csv", rows)
    _write_csv(out / "KEY_do_not_open.csv", key_rows)
    print(f"Wrote blinded review pack for {len(records)} transcripts to {out}")
    return 0


def _write_csv(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
