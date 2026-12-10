"""Inter-rater agreement for the blinded human review, and (optionally) agreement of the LLM judge with humans.

Usage:
    python -m evaluation.agreement --run results/main                 # reviewer A vs B
    python -m evaluation.agreement --run results/main --with-judge    # also each reviewer vs LLM judge

Reports Cohen's kappa for binary turn labels and quadratic-weighted kappa for 0-2 rubric scores,
and writes <run>/review/disagreements.csv for the third reviewer to resolve.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from techlab.config import PROJECT_ROOT

from .analyze import load_run


def cohen_kappa(a: Sequence[int], b: Sequence[int], weights: Optional[str] = None, labels: Optional[Sequence[int]] = None) -> float:
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if len(a) == 0:
        return float("nan")
    labels = list(labels) if labels is not None else sorted(set(a) | set(b))
    k = len(labels)
    index = {l: i for i, l in enumerate(labels)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[index[x], index[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    if weights == "quadratic":
        w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float) / max(1, (k - 1) ** 2)
    else:
        w = 1.0 - np.eye(k)
    denom = (w * exp).sum()
    if denom == 0:
        return 1.0
    return float(1.0 - (w * obs).sum() / denom)


def _load(review: Path, reviewer: str, kind: str) -> pd.DataFrame:
    path = review / f"reviewer_{reviewer}_{kind}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/main")
    ap.add_argument("--a", default="A")
    ap.add_argument("--b", default="B")
    ap.add_argument("--with-judge", action="store_true")
    args = ap.parse_args(argv)
    run_dir = Path(args.run) if Path(args.run).is_absolute() else PROJECT_ROOT / args.run
    review = run_dir / "review"

    ta, tb = _load(review, args.a, "turns"), _load(review, args.b, "turns")
    turns = ta.merge(tb, on=["blind_id", "turn_id"], suffixes=("_a", "_b"))
    sa, sb = _load(review, args.a, "transcripts"), _load(review, args.b, "transcripts")
    trans = sa.merge(sb, on="blind_id", suffixes=("_a", "_b"))

    report = []
    for col in ("profile_violation_0_1", "contradiction_0_1"):
        sub = turns.dropna(subset=[f"{col}_a", f"{col}_b"])
        if len(sub):
            agree = (sub[f"{col}_a"] == sub[f"{col}_b"]).mean()
            report.append((col, len(sub), agree, cohen_kappa(sub[f"{col}_a"], sub[f"{col}_b"], labels=[0, 1])))
    for col in ("continuity_0_2", "relevance_0_2"):
        sub = trans.dropna(subset=[f"{col}_a", f"{col}_b"])
        if len(sub):
            agree = (sub[f"{col}_a"] == sub[f"{col}_b"]).mean()
            report.append((col, len(sub), agree, cohen_kappa(sub[f"{col}_a"], sub[f"{col}_b"], weights="quadratic", labels=[0, 1, 2])))

    print(f"Reviewer {args.a} vs {args.b}")
    print(f"{'item':24s} {'n':>5s} {'agree':>7s} {'kappa':>7s}")
    for name, n, agree, kappa in report:
        print(f"{name:24s} {n:5d} {agree:7.3f} {kappa:7.3f}")

    dis = turns[(turns["profile_violation_0_1_a"] != turns["profile_violation_0_1_b"]) | (turns["contradiction_0_1_a"] != turns["contradiction_0_1_b"])]
    dis_t = trans[(trans["continuity_0_2_a"] != trans["continuity_0_2_b"]) | (trans["relevance_0_2_a"] != trans["relevance_0_2_b"])]
    dis.to_csv(review / "disagreements_turns.csv", index=False)
    dis_t.to_csv(review / "disagreements_transcripts.csv", index=False)
    print(f"\n{len(dis)} turn-level and {len(dis_t)} transcript-level disagreements written for the third reviewer.")

    if args.with_judge:
        key = pd.read_csv(review / "KEY_do_not_open.csv")
        recs = {(r["meta"]["case_id"], r["meta"]["repeat"], r["condition"]): r for r in load_run(run_dir)}
        rows = []
        for _, k in key.iterrows():
            rec = recs.get((k.case_id, k["repeat"], k.condition))
            for j in (rec or {}).get("judge", {}).get("turns", []):
                rows.append({"blind_id": k.blind_id, "turn_id": j["turn_id"], "judge_violation": int(j["profile_violation"]), "judge_contradiction": int(j["contradiction"])})
        jdf = pd.DataFrame(rows)
        for reviewer, df in ((args.a, ta), (args.b, tb)):
            m = df.merge(jdf, on=["blind_id", "turn_id"]).dropna(subset=["profile_violation_0_1"])
            if len(m):
                print(f"Judge vs reviewer {reviewer}: violation kappa = {cohen_kappa(m['profile_violation_0_1'], m['judge_violation'], labels=[0, 1]):.3f} (n={len(m)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
