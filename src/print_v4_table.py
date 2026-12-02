"""
Print Side-by-Side 5M Mean vs 10M Seed 101 vs 10M Seed 102 Table.
Task 15 Step V4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT = Path("/home/smello/ezmo/projects/arabic-lm")

# 5M 3-Seed Checkpoints
BPE_5M_S101 = ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s101/eval_b2.json"
BPE_5M_S102 = ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s102/eval_b2.json"
BPE_5M_S103 = ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s103/eval_b2.json"

RP_5M_S101 = ROOT / "results/checkpoints/b2/rp_flat_v2_s101/eval_b2.json"
RP_5M_S102 = ROOT / "results/checkpoints/b2/rp_flat_v2_s102/eval_b2.json"
RP_5M_S103 = ROOT / "results/checkpoints/b2/rp_flat_v2_s103/eval_b2.json"

# 10M Seed 101 Checkpoints
BPE_10M_S101 = ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/eval_b2.json"
BPE_10M_S101_SUM = ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/summary.json"
RP_10M_S101 = ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/eval_b2.json"
RP_10M_S101_SUM = ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/summary.json"

# 10M Seed 102 Checkpoints
BPE_10M_S102 = ROOT / "results/checkpoints/v4/bpe8k_flat_v2_10m_s102/eval_b2.json"
BPE_10M_S102_SUM = ROOT / "results/checkpoints/v4/bpe8k_flat_v2_10m_s102/summary.json"
RP_10M_S102 = ROOT / "results/checkpoints/v4/rp_flat_v2_10m_s102/eval_b2.json"
RP_10M_S102_SUM = ROOT / "results/checkpoints/v4/rp_flat_v2_10m_s102/summary.json"


def load_json(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def get_5m_means():
    bpe_runs = [load_json(BPE_5M_S101), load_json(BPE_5M_S102), load_json(BPE_5M_S103)]
    rp_runs = [load_json(RP_5M_S101), load_json(RP_5M_S102), load_json(RP_5M_S103)]

    def mean(lst):
        return sum(lst) / len(lst)

    bpe_bpc = mean([r["dev_bpc"] for r in bpe_runs])
    rp_bpc = mean([r["dev_bpc"] for r in rp_runs])

    bpe_bpw = mean([r["unseen_group_i"]["unseen_bpw"] for r in bpe_runs])
    rp_bpw = mean([r["unseen_group_i"]["unseen_bpw"] for r in rp_runs])

    bpe_mp = mean([r["rp_pairs_v2"]["overall_ab"]["accuracy_pct"] for r in bpe_runs])
    rp_mp = mean([r["rp_pairs_v2"]["overall_ab"]["accuracy_pct"] for r in rp_runs])

    bpe_sp = mean([r["struct_pairs"]["overall"]["accuracy_pct"] for r in bpe_runs])
    rp_sp = mean([r["struct_pairs"]["overall"]["accuracy_pct"] for r in rp_runs])

    bpe_g1 = mean([r["struct_pairs"]["g1_al_gate"]["accuracy_pct"] for r in bpe_runs])
    rp_g1 = mean([r["struct_pairs"]["g1_al_gate"]["accuracy_pct"] for r in rp_runs])

    bpe_g2 = mean([r["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"] for r in bpe_runs])
    rp_g2 = mean([r["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"] for r in rp_runs])

    bpe_g3 = mean([r["struct_pairs"]["g3_jar_verb"]["accuracy_pct"] for r in bpe_runs])
    rp_g3 = mean([r["struct_pairs"]["g3_jar_verb"]["accuracy_pct"] for r in rp_runs])

    return {
        "bpe": {
            "bpc": bpe_bpc,
            "bpw": bpe_bpw,
            "mp": bpe_mp,
            "sp": bpe_sp,
            "g1": bpe_g1,
            "g2": bpe_g2,
            "g3": bpe_g3,
        },
        "rp": {
            "bpc": rp_bpc,
            "bpw": rp_bpw,
            "mp": rp_mp,
            "sp": rp_sp,
            "g1": rp_g1,
            "g2": rp_g2,
            "g3": rp_g3,
        },
        "gap": {
            "bpc": rp_bpc - bpe_bpc,
            "bpw": rp_bpw - bpe_bpw,
            "mp": rp_mp - bpe_mp,
            "sp": rp_sp - bpe_sp,
            "g1": rp_g1 - bpe_g1,
            "g2": rp_g2 - bpe_g2,
            "g3": rp_g3 - bpe_g3,
        },
    }


def format_table() -> str:
    m5 = get_5m_means()

    bpe101 = load_json(BPE_10M_S101)
    rp101 = load_json(RP_10M_S101)
    bpe101_s = load_json(BPE_10M_S101_SUM)
    rp101_s = load_json(RP_10M_S101_SUM)

    bpe102 = load_json(BPE_10M_S102)
    rp102 = load_json(RP_10M_S102)
    bpe102_s = load_json(BPE_10M_S102_SUM)
    rp102_s = load_json(RP_10M_S102_SUM)

    has_102 = bool(bpe102 and rp102)

    rows = []
    # Header
    rows.append("| Metric | 5M 3-Seed Mean (BPE / RP / Gap) | 10M Seed 101 (BPE / RP / Gap) | 10M Seed 102 (BPE / RP / Gap) | 10M 2-Seed Mean (BPE / RP / Gap) |")
    rows.append("| :--- | :---: | :---: | :---: | :---: |")

    # Metrics
    metrics = [
        ("Dev BPC (bits/char)", "bpc", "{:.4f}", "{:+.4f}"),
        ("Unseen BPW (Grp i)", "bpw", "{:.4f}", "{:+.4f}"),
        ("Minimal Pairs v2 (a+b)", "mp", "{:.2f}%", "{:+.2f}%"),
        ("Structure Pairs (Overall)", "sp", "{:.2f}%", "{:+.2f}%"),
        ("- g1 (ال Gate)", "g1", "{:.2f}%", "{:+.2f}%"),
        ("- g2 (Gender Agreement)", "g2", "{:.2f}%", "{:+.2f}%"),
        ("- g3 (جر + Verb)", "g3", "{:.2f}%", "{:+.2f}%"),
    ]

    for label, key, fmt_val, fmt_gap in metrics:
        col_5m = f"{fmt_val.format(m5['bpe'][key])} / {fmt_val.format(m5['rp'][key])} / **{fmt_gap.format(m5['gap'][key])}**"

        # 10M s101
        if key == "bpc":
            v_bpe101 = bpe101.get("dev_bpc", 0.0)
            v_rp101 = rp101.get("dev_bpc", 0.0)
        elif key == "bpw":
            v_bpe101 = bpe101.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
            v_rp101 = rp101.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
        elif key == "mp":
            v_bpe101 = bpe101.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
            v_rp101 = rp101.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
        elif key == "sp":
            v_bpe101 = bpe101.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0)
            v_rp101 = rp101.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0)
        elif key in ("g1", "g2", "g3"):
            sub_map = {"g1": "g1_al_gate", "g2": "g2_gender_agreement", "g3": "g3_jar_verb"}
            v_bpe101 = bpe101.get("struct_pairs", {}).get(sub_map[key], {}).get("accuracy_pct", 0.0)
            v_rp101 = rp101.get("struct_pairs", {}).get(sub_map[key], {}).get("accuracy_pct", 0.0)

        g101 = v_rp101 - v_bpe101
        col_101 = f"{fmt_val.format(v_bpe101)} / {fmt_val.format(v_rp101)} / **{fmt_gap.format(g101)}**"

        if has_102:
            if key == "bpc":
                v_bpe102 = bpe102.get("dev_bpc", 0.0)
                v_rp102 = rp102.get("dev_bpc", 0.0)
            elif key == "bpw":
                v_bpe102 = bpe102.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
                v_rp102 = rp102.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
            elif key == "mp":
                v_bpe102 = bpe102.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
                v_rp102 = rp102.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
            elif key == "sp":
                v_bpe102 = bpe102.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0)
                v_rp102 = rp102.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0)
            elif key in ("g1", "g2", "g3"):
                sub_map = {"g1": "g1_al_gate", "g2": "g2_gender_agreement", "g3": "g3_jar_verb"}
                v_bpe102 = bpe102.get("struct_pairs", {}).get(sub_map[key], {}).get("accuracy_pct", 0.0)
                v_rp102 = rp102.get("struct_pairs", {}).get(sub_map[key], {}).get("accuracy_pct", 0.0)

            g102 = v_rp102 - v_bpe102
            col_102 = f"{fmt_val.format(v_bpe102)} / {fmt_val.format(v_rp102)} / **{fmt_gap.format(g102)}**"

            mean_bpe10 = (v_bpe101 + v_bpe102) / 2.0
            mean_rp10 = (v_rp101 + v_rp102) / 2.0
            g10_mean = mean_rp10 - mean_bpe10
            col_mean = f"{fmt_val.format(mean_bpe10)} / {fmt_val.format(mean_rp10)} / **{fmt_gap.format(g10_mean)}**"
        else:
            col_102 = "*Running (Pending)*"
            col_mean = "*Pending*"

        rows.append(f"| **{label}** | {col_5m} | {col_101} | {col_102} | {col_mean} |")

    # Words seen
    w5 = "5,000,000"
    w101 = f"{bpe101_s.get('words_seen', 10000000):,}"
    w102 = f"{bpe102_s.get('words_seen', 0):,}" if has_102 else "*Pending*"
    rows.append(f"| **Words Seen** | {w5} | {w101} | {w102} | {w101 if has_102 else '*Pending*'} |")

    # Training words/s
    tp5 = f"1078.8 / 450.3"
    tp101 = f"{bpe101_s.get('words_per_sec', 0.0):.1f} / {rp101_s.get('words_per_sec', 0.0):.1f}"
    tp102 = f"{bpe102_s.get('words_per_sec', 0.0):.1f} / {rp102_s.get('words_per_sec', 0.0):.1f}" if has_102 else "*Pending*"
    rows.append(f"| **Training Words/s** | {tp5} | {tp101} | {tp102} | — |")

    # Inference ms/1k
    lat5 = f"138.4 ms / 329.8 ms"
    lat101 = f"{bpe101.get('inference_latency', {}).get('ms_per_1000_words', 0.0):.2f} ms / {rp101.get('inference_latency', {}).get('ms_per_1000_words', 0.0):.2f} ms"
    lat102 = f"{bpe102.get('inference_latency', {}).get('ms_per_1000_words', 0.0):.2f} ms / {rp102.get('inference_latency', {}).get('ms_per_1000_words', 0.0):.2f} ms" if has_102 else "*Pending*"
    rows.append(f"| **Inference Latency** | {lat5} | {lat101} | {lat102} | — |")

    # Peak RAM
    ram101 = f"{bpe101_s.get('peak_ram_mb', 0.0):.1f} MB / {rp101_s.get('peak_ram_mb', 0.0):.1f} MB"
    ram102 = f"{bpe102_s.get('peak_ram_mb', 0.0):.1f} MB / {rp102_s.get('peak_ram_mb', 0.0):.1f} MB" if has_102 else "*Pending*"
    rows.append(f"| **Peak RAM** | < 2.9 GB | {ram101} | {ram102} | < 3,500 MB |")

    return "\n".join(rows)


if __name__ == "__main__":
    print(format_table())
