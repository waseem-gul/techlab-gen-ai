"""Run the controlled comparison: 18 scripted cases x 2 conditions x 2 repeats = 72 transcripts.

Every transcript is written as JSON to <out>/transcripts/<condition>/<case_id>__r<repeat>.json.
Existing files are skipped, so an interrupted run (e.g. a rate limit) can simply be restarted.

Usage:
    python -m evaluation.run_experiment --out results/main
    python -m evaluation.run_experiment --out results/smoke --cases current_voltage-A-beginner --repeats 1
    python -m evaluation.run_experiment --provider mock --out results/mock      # offline pipeline check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from techlab.config import PROJECT_ROOT, get_settings
from techlab.data import Case, load_pack
from techlab.feedback import FeedbackAuditor
from techlab.learner import CONDITIONS
from techlab.llm import get_llm
from techlab.session import RehearsalSession

from .judge import judge_transcript
from .metrics import transcript_metrics


def run_one(case: Case, condition: str, repeat: int, out_dir: Path, provider: Optional[str], skip_judge: bool) -> Dict[str, Any]:
    settings = get_settings()
    pack = load_pack()
    llm = get_llm(settings, provider)  # fresh client per transcript -> per-transcript call log
    script = pack.script(case.topic_id, case.script_id)
    session = RehearsalSession(
        llm, case.topic_id, case.profile_id, condition, pack=pack,
        session_id=f"{case.case_id}__{condition}__r{repeat}",
        meta={"case_id": case.case_id, "script_id": case.script_id, "repeat": repeat, "source": "experiment"},
    )
    t0 = time.perf_counter()
    for tt in script.teacher_turns:
        session.step(tt.text)
    session.generate_feedback()
    record = session.to_dict()
    record["audit"] = FeedbackAuditor(llm).audit(session.feedback, session.turns)
    if not skip_judge:
        record["judge"] = judge_transcript(llm, pack, case.topic_id, case.profile_id, session.turns)
    record["llm_calls"] = [asdict(c) for c in llm.calls]
    record["wall_time_s"] = round(time.perf_counter() - t0, 2)
    record["settings"] = {
        "model": settings.model if llm.name != "mock" else "mock",
        "judge_model": settings.judge_model if llm.name != "mock" else "mock",
        "learner_temperature": settings.learner_temperature,
        "tool_temperature": settings.tool_temperature,
        "thinking_budget": settings.thinking_budget,
    }
    record["metrics"] = transcript_metrics(record, pack, settings)
    path = out_dir / "transcripts" / condition / f"{case.case_id}__r{repeat}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return record


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/main", help="output directory (relative to project root)")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cases", nargs="*", help="subset of case ids (default: all 18)")
    ap.add_argument("--provider", choices=["gemini", "mock"], help="override TECHLAB_LLM")
    ap.add_argument("--workers", type=int, default=1, help="parallel transcripts (mind your rate limit)")
    ap.add_argument("--skip-judge", action="store_true", help="do not run the LLM judge")
    ap.add_argument("--limit", type=int, help="stop after this many new transcripts")
    args = ap.parse_args(argv)

    pack = load_pack()
    cases = pack.cases()
    if args.cases:
        wanted = set(args.cases)
        unknown = wanted - {c.case_id for c in cases}
        if unknown:
            ap.error(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c.case_id in wanted]
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    jobs = []
    for repeat in range(1, args.repeats + 1):
        for case in cases:
            for cond in args.conditions:  # interleave conditions so a partial run stays balanced
                path = out_dir / "transcripts" / cond / f"{case.case_id}__r{repeat}.json"
                if not path.exists():
                    jobs.append((case, cond, repeat))
    total = len(cases) * len(args.conditions) * args.repeats
    print(f"{total} transcripts planned, {total - len(jobs)} already done, {len(jobs)} to run -> {out_dir}")
    if args.limit is not None:
        jobs = jobs[: args.limit]

    done = failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one, c, cond, r, out_dir, args.provider, args.skip_judge): (c, cond, r) for c, cond, r in jobs}
        for fut in as_completed(futures):
            case, cond, rep = futures[fut]
            try:
                rec = fut.result()
                m = rec["metrics"]
                done += 1
                print(f"[{done + failed}/{len(jobs)}] {case.case_id:32s} {cond:8s} r{rep}  "
                      f"violations={_fmt(m['judge_violation_rate'])} leaks={_fmt(m['lexical_leak_rate'])} "
                      f"recall={_fmt(m['recall_keyword_score'])} fb_support={_fmt(m['feedback_support_rate'])} "
                      f"({rec['wall_time_s']}s)", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going, the run is resumable
                failed += 1
                print(f"[{done + failed}/{len(jobs)}] FAILED {case.case_id} {cond} r{rep}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc(limit=2)
    print(f"finished: {done} ok, {failed} failed. Analyse with: python -m evaluation.analyze --run {out_dir}")
    return 1 if failed else 0


def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{x:.2f}"


if __name__ == "__main__":
    sys.exit(main())
