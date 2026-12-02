"""
Generate and format the comprehensive 3-seed 10M Scaling Table with Decision Rules.
Task 16 Step U3.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/smello/ezmo/projects/arabic-lm")

# 5M 3-Seed Checkpoints (b2)
BPE_5M = [
    ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s101/eval_b2.json",
    ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s102/eval_b2.json",
    ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s103/eval_b2.json",
]
RP_5M = [
    ROOT / "results/checkpoints/b2/rp_flat_v2_s101/eval_b2.json",
    ROOT / "results/checkpoints/b2/rp_flat_v2_s102/eval_b2.json",
    ROOT / "results/checkpoints/b2/rp_flat_v2_s103/eval_b2.json",
]

# 10M Checkpoints: s101 (q4), s102 (v4), s103 (u3)
BPE_10M_PATHS = [
    ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/eval_b2.json",
    ROOT / "results/checkpoints/v4/bpe8k_flat_v2_10m_s102/eval_b2.json",
    ROOT / "results/checkpoints/u3/bpe8k_flat_v2_10m_s103/eval_b2.json",
]
BPE_10M_SUMMARIES = [
    ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/summary.json",
    ROOT / "results/checkpoints/v4/bpe8k_flat_v2_10m_s102/summary.json",
    ROOT / "results/checkpoints/u3/bpe8k_flat_v2_10m_s103/summary.json",
]

RP_10M_PATHS = [
    ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/eval_b2.json",
    ROOT / "results/checkpoints/v4/rp_flat_v2_10m_s102/eval_b2.json",
    ROOT / "results/checkpoints/u3/rp_flat_v2_10m_s103/eval_b2.json",
]
RP_10M_SUMMARIES = [
    ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/summary.json",
    ROOT / "results/checkpoints/v4/rp_flat_v2_10m_s102/summary.json",
    ROOT / "results/checkpoints/u3/rp_flat_v2_10m_s103/summary.json",
]


def load_json(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def mean(lst: List[float]) -> float:
    return sum(lst) / len(lst) if lst else 0.0


def std(lst: List[float]) -> float:
    if len(lst) < 2:
        return 0.0
    m = mean(lst)
    return math.sqrt(sum((x - m) ** 2 for x in lst) / (len(lst) - 1))


def extract_metric(d: Dict[str, Any], key: str) -> float:
    if not d:
        return 0.0
    if key == "bpc":
        return d.get("dev_bpc", 0.0)
    elif key == "bpw":
        return d.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
    elif key == "mp":
        return d.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
    elif key == "sp":
        return d.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0)
    elif key == "g1":
        return d.get("struct_pairs", {}).get("g1_al_gate", {}).get("accuracy_pct", 0.0)
    elif key == "g2":
        return d.get("struct_pairs", {}).get("g2_gender_agreement", {}).get("accuracy_pct", 0.0)
    elif key == "g3":
        return d.get("struct_pairs", {}).get("g3_jar_verb", {}).get("accuracy_pct", 0.0)
    return 0.0


def compute_metrics() -> Dict[str, Any]:
    bpe_5m_runs = [load_json(p) for p in BPE_5M]
    rp_5m_runs = [load_json(p) for p in RP_5M]

    bpe_10m_runs = [load_json(p) for p in BPE_10M_PATHS]
    rp_10m_runs = [load_json(p) for p in RP_10M_PATHS]

    keys = ["bpc", "bpw", "mp", "sp", "g1", "g2", "g3"]
    res = {}

    for k in keys:
        bpe_5_vals = [extract_metric(r, k) for r in bpe_5m_runs]
        rp_5_vals = [extract_metric(r, k) for r in rp_5m_runs]
        gap_5_vals = [rp - bpe for rp, bpe in zip(rp_5_vals, bpe_5_vals)]

        bpe_10_vals = [extract_metric(r, k) for r in bpe_10m_runs if r]
        rp_10_vals = [extract_metric(r, k) for r in rp_10m_runs if r]
        gap_10_vals = [rp - bpe for rp, bpe in zip(rp_10_vals, bpe_10_vals)]

        res[k] = {
            "5m": {
                "bpe": {"mean": mean(bpe_5_vals), "sd": std(bpe_5_vals), "vals": bpe_5_vals},
                "rp": {"mean": mean(rp_5_vals), "sd": std(rp_5_vals), "vals": rp_5_vals},
                "gap": {"mean": mean(gap_5_vals), "sd": std(gap_5_vals), "vals": gap_5_vals},
            },
            "10m": {
                "bpe": {"mean": mean(bpe_10_vals), "sd": std(bpe_10_vals), "vals": bpe_10_vals, "range": [min(bpe_10_vals), max(bpe_10_vals)] if bpe_10_vals else [0, 0]},
                "rp": {"mean": mean(rp_10_vals), "sd": std(rp_10_vals), "vals": rp_10_vals, "range": [min(rp_10_vals), max(rp_10_vals)] if rp_10_vals else [0, 0]},
                "gap": {"mean": mean(gap_10_vals), "sd": std(gap_10_vals), "vals": gap_10_vals, "range": [min(gap_10_vals), max(gap_10_vals)] if gap_10_vals else [0, 0]},
            },
        }

    return res


def format_table() -> str:
    data = compute_metrics()
    metrics = [
        ("Dev BPC (bits/char)", "bpc", "{:.4f}", "{:+.4f}"),
        ("Unseen BPW (Grp i)", "bpw", "{:.4f}", "{:+.4f}"),
        ("Minimal Pairs v2 (a+b)", "mp", "{:.2f}%", "{:+.2f}%"),
        ("Structure Pairs (Overall)", "sp", "{:.2f}%", "{:+.2f}%"),
        ("- g1 (ال Gate)", "g1", "{:.2f}%", "{:+.2f}%"),
        ("- g2 (Gender Agreement)", "g2", "{:.2f}%", "{:+.2f}%"),
        ("- g3 (جر + Verb)", "g3", "{:.2f}%", "{:+.2f}%"),
    ]

    lines = []
    lines.append("| Metric | 5M 3-Seed Mean (BPE / RP / Gap) | 10M s101 Gap | 10M s102 Gap | 10M s103 Gap | 10M 3-Seed Mean ± sd (BPE / RP / Gap) | 10M Gap Range | Decision Rule 10M (RP vs BPE) | Gap Change (5M -> 10M) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for label, k, fmt_v, fmt_g in metrics:
        d5 = data[k]["5m"]
        d10 = data[k]["10m"]

        col_5m = f"{fmt_v.format(d5['bpe']['mean'])} / {fmt_v.format(d5['rp']['mean'])} / **{fmt_g.format(d5['gap']['mean'])}**"

        gaps_10 = d10["gap"]["vals"]
        col_101 = fmt_g.format(gaps_10[0]) if len(gaps_10) > 0 else "*Pending*"
        col_102 = fmt_g.format(gaps_10[1]) if len(gaps_10) > 1 else "*Pending*"
        col_103 = fmt_g.format(gaps_10[2]) if len(gaps_10) > 2 else "*Pending*"

        if len(gaps_10) == 3:
            col_10m_mean = (
                f"{fmt_v.format(d10['bpe']['mean'])} ± {d10['bpe']['sd']:.4f} / "
                f"{fmt_v.format(d10['rp']['mean'])} ± {d10['rp']['sd']:.4f} / "
                f"**{fmt_g.format(d10['gap']['mean'])} ± {d10['gap']['sd']:.4f}**"
            )
            col_range = f"[{fmt_g.format(d10['gap']['range'][0])}, {fmt_g.format(d10['gap']['range'][1])}]"

            # Decision Rule 1: RP vs BPE at 10M
            # Difference > 2 * max(sd_BPE, sd_RP) and unanimous sign
            max_sd = max(d10["bpe"]["sd"], d10["rp"]["sd"])
            diff = abs(d10["rp"]["mean"] - d10["bpe"]["mean"])
            same_sign = all(g > 0 for g in gaps_10) or all(g < 0 for g in gaps_10)
            met_rule1 = (diff > 2 * max_sd) and same_sign

            status1 = "**MET** (RP wins)" if met_rule1 and (d10["gap"]["mean"] < 0 if k in ("bpc", "bpw") else d10["gap"]["mean"] > 0) else ("**MET** (BPE wins)" if met_rule1 else "NOT MET (Tie)")

            # Decision Rule 2: Gap change from 5M to 10M
            # |gap_10 - gap_5| > 2 * sqrt(sd_gap5^2 + sd_gap10^2)
            gap_diff = d10["gap"]["mean"] - d5["gap"]["mean"]
            se_diff = math.sqrt(d5["gap"]["sd"] ** 2 + d10["gap"]["sd"] ** 2)
            met_rule2 = abs(gap_diff) > 2 * se_diff
            status2 = f"**MET** ({fmt_g.format(gap_diff)})" if met_rule2 else f"NOT MET ({fmt_g.format(gap_diff)})"
        else:
            col_10m_mean = "*Pending*"
            col_range = "*Pending*"
            status1 = "*Pending*"
            status2 = "*Pending*"

        lines.append(f"| **{label}** | {col_5m} | {col_101} | {col_102} | {col_103} | {col_10m_mean} | {col_range} | {status1} | {status2} |")

    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table())
