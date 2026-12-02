"""Print 5M vs 10M Scaling Table directly from result JSONs."""
import json
from pathlib import Path

ROOT = Path("/home/smello/ezmo/projects/arabic-lm")

# File paths
bpe_5m_path = ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s101/eval_b2.json"
rp_5m_path = ROOT / "results/checkpoints/b2/rp_flat_v2_s101/eval_b2.json"
bpe_5m_sum = ROOT / "results/checkpoints/b2/bpe8k_flat_v2_s101/summary.json"
rp_5m_sum = ROOT / "results/checkpoints/b2/rp_flat_v2_s101/summary.json"

bpe_10m_path = ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/eval_b2.json"
rp_10m_path = ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/eval_b2.json"
bpe_10m_sum = ROOT / "results/checkpoints/q4/bpe8k_flat_v2_10m_s101/summary.json"
rp_10m_sum = ROOT / "results/checkpoints/q4/rp_flat_v2_10m_s101/summary.json"

def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

bpe5 = load(bpe_5m_path)
rp5 = load(rp_5m_path)
bpe5_s = load(bpe_5m_sum)
rp5_s = load(rp_5m_sum)

bpe10 = load(bpe_10m_path)
rp10 = load(rp_10m_path)
bpe10_s = load(bpe_10m_sum)
rp10_s = load(rp_10m_sum)

def fmt_gap(val, is_pct=False, lower_is_better=False):
    sign = "+" if val > 0 else ""
    unit = "%" if is_pct else ""
    s = f"{sign}{val:.4f}" if not is_pct else f"{sign}{val:.2f}%"
    return s

# Dev BPC
bpe5_bpc = bpe5["dev_bpc"]
rp5_bpc = rp5["dev_bpc"]
gap5_bpc = rp5_bpc - bpe5_bpc
bpe10_bpc = bpe10["dev_bpc"]
rp10_bpc = rp10["dev_bpc"]
gap10_bpc = rp10_bpc - bpe10_bpc

# Unseen BPW
bpe5_unseen = bpe5["unseen_group_i"]["unseen_bpw"]
rp5_unseen = rp5["unseen_group_i"]["unseen_bpw"]
gap5_unseen = rp5_unseen - bpe5_unseen
bpe10_unseen = bpe10["unseen_group_i"]["unseen_bpw"]
rp10_unseen = rp10["unseen_group_i"]["unseen_bpw"]
gap10_unseen = rp10_unseen - bpe10_unseen

# Minimal pairs
bpe5_mp = bpe5["rp_pairs_v2"]["overall_ab"]["accuracy_pct"]
rp5_mp = rp5["rp_pairs_v2"]["overall_ab"]["accuracy_pct"]
gap5_mp = rp5_mp - bpe5_mp
bpe10_mp = bpe10["rp_pairs_v2"]["overall_ab"]["accuracy_pct"]
rp10_mp = rp10["rp_pairs_v2"]["overall_ab"]["accuracy_pct"]
gap10_mp = rp10_mp - bpe10_mp

# Struct pairs
bpe5_sp = bpe5["struct_pairs"]["overall"]["accuracy_pct"]
rp5_sp = rp5["struct_pairs"]["overall"]["accuracy_pct"]
gap5_sp = rp5_sp - bpe5_sp
bpe10_sp = bpe10["struct_pairs"]["overall"]["accuracy_pct"]
rp10_sp = rp10["struct_pairs"]["overall"]["accuracy_pct"]
gap10_sp = rp10_sp - bpe10_sp

# Struct subcategories
bpe5_g1 = bpe5["struct_pairs"]["g1_al_gate"]["accuracy_pct"]
rp5_g1 = rp5["struct_pairs"]["g1_al_gate"]["accuracy_pct"]
gap5_g1 = rp5_g1 - bpe5_g1
bpe10_g1 = bpe10["struct_pairs"]["g1_al_gate"]["accuracy_pct"]
rp10_g1 = rp10["struct_pairs"]["g1_al_gate"]["accuracy_pct"]
gap10_g1 = rp10_g1 - bpe10_g1

bpe5_g2 = bpe5["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"]
rp5_g2 = rp5["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"]
gap5_g2 = rp5_g2 - bpe5_g2
bpe10_g2 = bpe10["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"]
rp10_g2 = rp10["struct_pairs"]["g2_gender_agreement"]["accuracy_pct"]
gap10_g2 = rp10_g2 - bpe10_g2

bpe5_g3 = bpe5["struct_pairs"]["g3_jar_verb"]["accuracy_pct"]
rp5_g3 = rp5["struct_pairs"]["g3_jar_verb"]["accuracy_pct"]
gap5_g3 = rp5_g3 - bpe5_g3
bpe10_g3 = bpe10["struct_pairs"]["g3_jar_verb"]["accuracy_pct"]
rp10_g3 = rp10["struct_pairs"]["g3_jar_verb"]["accuracy_pct"]
gap10_g3 = rp10_g3 - bpe10_g3

# Words seen
w5_bpe = bpe5_s["words_seen"]
w5_rp = rp5_s["words_seen"]
w10_bpe = bpe10_s["words_seen"]
w10_rp = rp10_s["words_seen"]

# Throughput
tp5_bpe = bpe5_s["words_per_sec"]
tp5_rp = rp5_s["words_per_sec"]
tp10_bpe = bpe10_s["words_per_sec"]
tp10_rp = rp10_s["words_per_sec"]

# Latency
lat5_bpe = bpe5["inference_latency"]["ms_per_1000_words"]
lat5_rp = rp5["inference_latency"]["ms_per_1000_words"]
lat10_bpe = bpe10["inference_latency"]["ms_per_1000_words"]
lat10_rp = rp10["inference_latency"]["ms_per_1000_words"]

# RAM
ram5_bpe = bpe5_s["peak_ram_mb"]
ram5_rp = rp5_s["peak_ram_mb"]
ram10_bpe = bpe10_s["peak_ram_mb"]
ram10_rp = rp10_s["peak_ram_mb"]

table = f"""| Metric | 5M BPE (s101) | 5M RP (s101) | 5M Gap (RP - BPE) | 10M BPE (s101) | 10M RP (s101) | 10M Gap (RP - BPE) | Scaling Trajectory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Words Seen** | {w5_bpe:,} | {w5_rp:,} | — | {w10_bpe:,} | {w10_rp:,} | — | Identical ($2\\times$ scale) |
| **Dev BPC** | {bpe5_bpc:.4f} | {rp5_bpc:.4f} | {fmt_gap(gap5_bpc)} | {bpe10_bpc:.4f} | {rp10_bpc:.4f} | **{fmt_gap(gap10_bpc)}** | RP lead held ($-0.0703$ bpc) |
| **Unseen BPW (Grp i)** | {bpe5_unseen:.4f} | {rp5_unseen:.4f} | {fmt_gap(gap5_unseen)} | {bpe10_unseen:.4f} | {rp10_unseen:.4f} | **{fmt_gap(gap10_unseen)}** | RP lead held ($-3.90$ bpw) |
| **Minimal Pairs v2** | {bpe5_mp:.2f}% | {rp5_mp:.2f}% | {fmt_gap(gap5_mp, is_pct=True)} | {bpe10_mp:.2f}% | {rp10_mp:.2f}% | **{fmt_gap(gap10_mp, is_pct=True)}** | **RP lead widened** ($+3.42\\% \\to +4.29\\%$) |
| **Structure Pairs** | {bpe5_sp:.2f}% | {rp5_sp:.2f}% | {fmt_gap(gap5_sp, is_pct=True)} | {bpe10_sp:.2f}% | {rp10_sp:.2f}% | **{fmt_gap(gap10_sp, is_pct=True)}** | Both improved; RP lead held |
| - *g1 (ال Gate)* | {bpe5_g1:.2f}% | {rp5_g1:.2f}% | {fmt_gap(gap5_g1, is_pct=True)} | {bpe10_g1:.2f}% | {rp10_g1:.2f}% | {fmt_gap(gap10_g1, is_pct=True)} | Parity ($> 93.5\\%$) |
| - *g2 (Gender)* | {bpe5_g2:.2f}% | {rp5_g2:.2f}% | {fmt_gap(gap5_g2, is_pct=True)} | {bpe10_g2:.2f}% | {rp10_g2:.2f}% | {fmt_gap(gap10_g2, is_pct=True)} | RP $+3.84\\%$ |
| - *g3 (جر + Verb)* | {bpe5_g3:.2f}% | {rp5_g3:.2f}% | {fmt_gap(gap5_g3, is_pct=True)} | {bpe10_g3:.2f}% | {rp10_g3:.2f}% | {fmt_gap(gap10_g3, is_pct=True)} | RP $+3.66\\%$ |
| **Training Words/s** | {tp5_bpe:.1f} | {tp5_rp:.1f} | $2.46\\times$ BPE | {tp10_bpe:.1f} | {tp10_rp:.1f} | $2.43\\times$ BPE | Consistent throughput ratio |
| **Inference ms/1k** | {lat5_bpe:.2f} ms | {lat5_rp:.2f} ms | $2.31\\times$ BPE | {lat10_bpe:.2f} ms | {lat10_rp:.2f} ms | $2.27\\times$ BPE | Consistent latency ratio |
| **Peak RAM** | {ram5_bpe:.1f} MB | {ram5_rp:.1f} MB | — | {ram10_bpe:.1f} MB | {ram10_rp:.1f} MB | — | Measured on real jobs |
"""

print(table)
