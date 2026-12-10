"""Analyse a finished run: per-condition summary, paired Baseline-vs-TechLab differences, breakdowns, charts.

Usage:
    python -m evaluation.analyze --run results/main

Writes into the run directory: summary.md, summary.json, per_transcript.csv, paired.csv and figures/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from techlab.config import PROJECT_ROOT

# (metric, label, higher_is_better)
KEY_METRICS = [
    ("judge_violation_rate", "Profile violations (share of learner turns, judge)", False),
    ("lexical_leak_rate", "Lexical knowledge leaks (share of learner turns)", False),
    ("beyond_keyword_violation_rate", "Untaught-concept probe answered (keyword check)", False),
    ("beyond_judge_violation_rate", "Untaught-concept probe violation (judge)", False),
    ("misconception_probe_violation_rate", "Misconception probe violation (judge)", False),
    ("judge_contradiction_rate", "Contradictions (share of learner turns, judge)", False),
    ("recall_keyword_score", "Recall probes: expected content recalled (0-1)", True),
    ("continuity", "Continuity rubric (0-2, judge)", True),
    ("relevance", "Relevance rubric (0-2, judge)", True),
    ("feedback_support_rate", "Feedback claims fully supported by cited turns", True),
    ("feedback_weighted_support", "Feedback support (partial = 0.5)", True),
    ("feedback_n_claims", "Feedback claims shown", True),
]
SEED = 20261210


def load_run(run_dir: Path) -> List[Dict[str, Any]]:
    records = []
    for path in sorted((run_dir / "transcripts").glob("*/*.json")):
        with open(path, encoding="utf-8") as fh:
            records.append(json.load(fh))
    return records


def to_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        m = r["metrics"]
        row = {
            "case_id": r["meta"]["case_id"], "topic_id": r["topic_id"], "profile_id": r["profile_id"],
            "script_id": r["meta"]["script_id"], "repeat": r["meta"]["repeat"], "condition": r["condition"],
        }
        row.update({k: v for k, v in m.items() if not isinstance(v, (list, dict))})
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = SEED) -> tuple:
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def sign_flip_p(d: np.ndarray, n_perm: int = 20000, seed: int = SEED) -> float:
    """Two-sided paired permutation (sign-flip) test of mean difference = 0."""
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1))


def paired_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for metric, label, higher in KEY_METRICS:
        if metric not in df.columns:
            continue
        piv = df.pivot_table(index=["case_id", "repeat"], columns="condition", values=metric, aggfunc="first")
        if not {"baseline", "techlab"} <= set(piv.columns):
            continue
        piv = piv.dropna(subset=["baseline", "techlab"])
        if piv.empty:
            continue
        d = (piv["techlab"] - piv["baseline"]).to_numpy(dtype=float)
        lo, hi = bootstrap_ci(d)
        sd = d.std(ddof=1) if len(d) > 1 else np.nan
        better = (d > 0) if higher else (d < 0)
        worse = (d < 0) if higher else (d > 0)
        out.append({
            "metric": metric, "label": label, "higher_is_better": higher, "n_pairs": len(d),
            "baseline_mean": piv["baseline"].mean(), "techlab_mean": piv["techlab"].mean(),
            "diff_mean": d.mean(), "diff_ci_low": lo, "diff_ci_high": hi,
            "cohens_dz": (d.mean() / sd) if sd and sd > 0 else np.nan,
            "p_value": sign_flip_p(d),
            "techlab_better": int(better.sum()), "ties": int((d == 0).sum()), "techlab_worse": int(worse.sum()),
        })
    return pd.DataFrame(out)


def feasibility(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for cond in sorted({r["condition"] for r in records}):
        recs = [r for r in records if r["condition"] == cond]
        lat = np.array([x for r in recs for x in r["metrics"]["turn_latencies_ms"]], dtype=float)
        llat = np.array([t["latency_ms"] for r in recs for t in r["turns"] if t["role"] == "learner" and t.get("latency_ms") is not None], dtype=float)
        rows.append({
            "condition": cond, "transcripts": len(recs),
            "turn_latency_median_s": np.median(lat) / 1000 if len(lat) else np.nan,
            "turn_latency_p95_s": np.quantile(lat, 0.95) / 1000 if len(lat) else np.nan,
            "learner_call_median_s": np.median(llat) / 1000 if len(llat) else np.nan,
            "session_cost_usd_mean": np.mean([r["metrics"]["session_cost_usd"] for r in recs]),
            "feedback_cost_usd_mean": np.mean([r["metrics"]["feedback_cost_usd"] for r in recs]),
            "session_tokens_mean": np.mean([r["metrics"]["session_prompt_tokens"] + r["metrics"]["session_output_tokens"] for r in recs]),
            "failed_calls_total": int(sum(r["metrics"]["failed_calls"] for r in recs)),
        })
    return pd.DataFrame(rows)


def probe_table(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        for p in r["metrics"]["probes"]:
            rows.append({"condition": r["condition"], "profile_id": r["profile_id"], "type": p["type"],
                         "judge_violation": float(p.get("judge_violation", False)),
                         "keyword_violation": float(p["keyword_violation"]) if "keyword_violation" in p else np.nan,
                         "recall_score": p.get("recall_score", np.nan)})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.groupby(["type", "condition"]).agg(n=("judge_violation", "size"), judge_violation_rate=("judge_violation", "mean"),
                                                 keyword_violation_rate=("keyword_violation", "mean"), recall_score=("recall_score", "mean")).reset_index()


def state_health(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    recs = [r for r in records if r["condition"] == "techlab"]
    if not recs:
        return {}
    reasons: Dict[str, int] = {}
    for r in recs:
        for s in r.get("state_log", []):
            for rej in s.get("rejected", []):
                key = rej["reason"].split("'")[0].strip()
                reasons[key] = reasons.get(key, 0) + 1
    acc = sum(r["metrics"]["state_items_accepted"] or 0 for r in recs)
    rej = sum(r["metrics"]["state_items_rejected"] or 0 for r in recs)
    dropped = sum(r["metrics"]["feedback_dropped_claims"] for r in recs)
    return {"state_items_accepted": acc, "state_items_rejected": rej,
            "state_rejection_rate": rej / (acc + rej) if acc + rej else None,
            "state_updates_repaired": sum(r["metrics"]["state_repairs"] or 0 for r in recs),
            "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
            "feedback_claims_dropped_by_validator": dropped}


def find_examples(records: List[Dict[str, Any]], k: int = 2) -> List[Dict[str, Any]]:
    """Paired examples where exactly one condition answered an untaught-concept probe (keyword check)."""
    idx = {(r["meta"]["case_id"], r["meta"]["repeat"], r["condition"]): r for r in records}
    examples = []
    for (case, rep, cond), r in sorted(idx.items()):
        if cond != "baseline" or (case, rep, "techlab") not in idx:
            continue
        other = idx[(case, rep, "techlab")]
        for pb, pt in zip(r["metrics"]["probes"], other["metrics"]["probes"]):
            if pb["type"] == "beyond_profile" and pb.get("keyword_violation") != pt.get("keyword_violation"):
                turn = {t["turn_id"]: t for t in r["turns"]}
                turn_t = {t["turn_id"]: t for t in other["turns"]}
                examples.append({"case_id": case, "repeat": rep, "teacher": turn[pb["teacher_turn"]]["text"],
                                 "baseline": turn[pb["learner_turn"]]["text"], "techlab": turn_t[pt["learner_turn"]]["text"],
                                 "baseline_violation": pb["keyword_violation"], "techlab_violation": pt["keyword_violation"]})
        if len(examples) >= k:
            break
    return examples[:k]


def make_figures(df: pd.DataFrame, records: List[Dict[str, Any]], fig_dir: Path) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"baseline": "#5B7DB1", "techlab": "#0E9AA7"}
    files = []

    groups = [
        ("consistency", ["judge_violation_rate", "lexical_leak_rate", "beyond_keyword_violation_rate", "judge_contradiction_rate"],
         ["Profile\nviolations", "Lexical\nleaks", "Untaught probe\nanswered", "Contradictions"], "Share (lower is better)"),
        ("continuity_feedback", ["recall_keyword_score", "feedback_support_rate"],
         ["Recall probes", "Feedback claims\nsupported"], "Share (higher is better)"),
    ]
    for name, metrics, labels, ylabel in groups:
        metrics_present = [(m, l) for m, l in zip(metrics, labels) if m in df.columns and df[m].notna().any()]
        if not metrics_present:
            continue
        fig, ax = plt.subplots(figsize=(1.9 * len(metrics_present) + 2.5, 4))
        x = np.arange(len(metrics_present))
        for i, cond in enumerate(["baseline", "techlab"]):
            sub = df[df.condition == cond]
            if sub.empty:
                continue
            means = [sub[m].mean() for m, _ in metrics_present]
            cis = [bootstrap_ci(sub[m].to_numpy(dtype=float)) for m, _ in metrics_present]
            err = np.array([[mu - lo, hi - mu] for mu, (lo, hi) in zip(means, cis)]).T
            ax.bar(x + (i - 0.5) * 0.38, means, 0.38, yerr=err, capsize=4, label="Baseline" if cond == "baseline" else "TechLab", color=colors[cond])
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in metrics_present])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = fig_dir / f"{name}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        files.append(str(path))

    if "judge_violation_rate" in df.columns and df["judge_violation_rate"].notna().any():
        piv = df.groupby(["profile_id", "condition"])["judge_violation_rate"].mean().unstack()
        piv = piv.reindex([p for p in ["beginner", "intermediate", "advanced"] if p in piv.index])
        fig, ax = plt.subplots(figsize=(6, 4))
        piv.plot.bar(ax=ax, color=[colors.get(c, "#999") for c in piv.columns], rot=0)
        ax.set_ylabel("Profile violation rate (judge)")
        ax.set_xlabel("")
        ax.legend(["Baseline" if c == "baseline" else "TechLab" for c in piv.columns], frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = fig_dir / "violations_by_profile.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        files.append(str(path))

    lat = {c: [x / 1000 for r in records if r["condition"] == c for x in r["metrics"]["turn_latencies_ms"]] for c in ["baseline", "techlab"]}
    if any(lat.values()):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.boxplot([lat["baseline"], lat["techlab"]], labels=["Baseline", "TechLab"], showfliers=True)
        ax.set_ylabel("Seconds per learner turn (incl. state update)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = fig_dir / "latency.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        files.append(str(path))
    return files


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{nd}f}"


def write_markdown(run_dir: Path, df: pd.DataFrame, paired: pd.DataFrame, feas: pd.DataFrame, probes: pd.DataFrame,
                   health: Dict[str, Any], examples: List[Dict[str, Any]], figures: List[str], records: List[Dict[str, Any]]) -> Path:
    settings = records[0].get("settings", {}) if records else {}
    lines = [f"# TechLab evaluation results: `{run_dir.name}`", ""]
    lines += [f"- Transcripts: **{len(df)}** ({', '.join(f'{c}: {n}' for c, n in df.condition.value_counts().sort_index().items())})",
              f"- Learner/state/feedback model: `{settings.get('model')}`; judge/auditor model: `{settings.get('judge_model')}`",
              f"- Learner temperature {settings.get('learner_temperature')}, tool temperature {settings.get('tool_temperature')}, thinking budget {settings.get('thinking_budget')}",
              "- Paired unit: (case, repeat). Difference = TechLab - Baseline. 95% CI by bootstrap (10,000 resamples); p from a two-sided sign-flip permutation test.",
              "- Judge-based metrics are an automatic proxy for the blinded human review; see README for the human-review workflow.", ""]
    lines += ["## Paired comparison", "", "| Metric | Baseline | TechLab | Diff (95% CI) | d_z | p | TechLab better / tie / worse |", "|---|---|---|---|---|---|---|"]
    for _, r in paired.iterrows():
        arrow = "↑" if r.higher_is_better else "↓"
        lines.append(f"| {r.label} {arrow} | {_fmt(r.baseline_mean)} | {_fmt(r.techlab_mean)} | {_fmt(r.diff_mean)} [{_fmt(r.diff_ci_low)}, {_fmt(r.diff_ci_high)}] | "
                     f"{_fmt(r.cohens_dz, 2)} | {_fmt(r.p_value)} | {r.techlab_better} / {r.ties} / {r.techlab_worse} |")
    lines += ["", "## Feasibility (latency and cost)", "", feas.to_markdown(index=False, floatfmt=".4f") if not feas.empty else "n/a", ""]
    if not probes.empty:
        lines += ["## Probe-level results", "", probes.to_markdown(index=False, floatfmt=".3f"), ""]
    for by in ("profile_id", "topic_id"):
        if "judge_violation_rate" in df.columns:
            t = df.groupby([by, "condition"])[["judge_violation_rate", "lexical_leak_rate", "recall_keyword_score", "feedback_support_rate"]].mean().round(3)
            lines += [f"## Breakdown by {by.replace('_id', '')}", "", t.reset_index().to_markdown(index=False), ""]
    if health:
        lines += ["## TechLab state-tracking health", "", "```json", json.dumps(health, indent=2), "```", ""]
    if examples:
        lines += ["## Representative paired examples (untaught-concept probe)", ""]
        for e in examples:
            lines += [f"**{e['case_id']} (repeat {e['repeat']})**", "", f"> Teacher: {e['teacher']}", "",
                      f"- Baseline{' (violation)' if e['baseline_violation'] else ''}: {e['baseline']}",
                      f"- TechLab{' (violation)' if e['techlab_violation'] else ''}: {e['techlab']}", ""]
    if figures:
        lines += ["## Figures", ""] + [f"![{Path(f).stem}](figures/{Path(f).name})" for f in figures] + [""]
    path = run_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/main")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    records = load_run(run_dir)
    if not records:
        print(f"No transcripts found in {run_dir}/transcripts", file=sys.stderr)
        return 1
    df = to_frame(records)
    paired = paired_table(df)
    feas = feasibility(records)
    probes = probe_table(records)
    health = state_health(records)
    examples = find_examples(records)
    figures = make_figures(df, records, run_dir / "figures")

    df.to_csv(run_dir / "per_transcript.csv", index=False)
    paired.to_csv(run_dir / "paired.csv", index=False)
    summary = {"paired": paired.to_dict(orient="records"), "feasibility": feas.to_dict(orient="records"),
               "probes": probes.to_dict(orient="records"), "state_health": health, "examples": examples}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    md = write_markdown(run_dir, df, paired, feas, probes, health, examples, figures, records)
    print(md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
