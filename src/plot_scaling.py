"""Plot parameter scaling curves for Task 04 - T3: BPC and Unseen BPW vs Parameters."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    out_dir = Path("projects/arabic-lm/results/scaling")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data points
    # (label, non_emb_params, total_params, dev_bpc, unseen_bpw)
    bpe_data = [
        ("bpe8k_flat_05m", 443232, 1211232, 2.2551, 38.8804),
        ("bpe8k_flat_1m",  853120, 1877120, 2.1996, 38.2733),
        ("bpe8k_flat_2m", 2024200, 3624200, 2.1087, 42.4578),
        ("bpe8k_flat_4m", 3983904, 6287904, 2.0899, 41.3321),
    ]

    rp_data = [
        ("rp_pooled_05m", 443424, 1315200, 2.2997, 32.9799),
        ("rp_pooled_1m", 1066624, 2228992, 2.1882, 33.0760),
        ("rp_pooled_2m", 1973488, 3571744, 2.1217, 32.9041),
    ]

    bpe_non_m = [d[1] / 1e6 for d in bpe_data]
    bpe_bpc = [d[3] for d in bpe_data]
    bpe_bpw = [d[4] for d in bpe_data]

    rp_non_m = [d[1] / 1e6 for d in rp_data]
    rp_bpc = [d[3] for d in rp_data]
    rp_bpw = [d[4] for d in rp_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 1. Dev BPC vs Non-Embedding Parameters
    ax1.plot(bpe_non_m, bpe_bpc, marker="o", linewidth=2, color="#1f77b4", label="bpe8k_flat")
    ax1.plot(rp_non_m, rp_bpc, marker="s", linewidth=2, color="#ff7f0e", label="rp_pooled")
    for x, y in zip(bpe_non_m, bpe_bpc):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    for x, y in zip(rp_non_m, rp_bpc):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
    ax1.set_xlabel("Non-Embedding Parameters (Millions)", fontsize=11)
    ax1.set_ylabel("Dev Bits/Char (BPC)", fontsize=11)
    ax1.set_title("Validation BPC vs Model Size (5M words)", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=10)

    # 2. Unseen BPW vs Non-Embedding Parameters
    ax2.plot(bpe_non_m, bpe_bpw, marker="o", linewidth=2, color="#1f77b4", label="bpe8k_flat")
    ax2.plot(rp_non_m, rp_bpw, marker="s", linewidth=2, color="#ff7f0e", label="rp_pooled")
    for x, y in zip(bpe_non_m, bpe_bpw):
        ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    for x, y in zip(rp_non_m, rp_bpw):
        ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
    ax2.set_xlabel("Non-Embedding Parameters (Millions)", fontsize=11)
    ax2.set_ylabel("Unseen Words Bits/Word (BPW)", fontsize=11)
    ax2.set_title("Out-of-Vocabulary Generalization (5M words)", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plot_file = out_dir / "scaling_params.png"
    plt.savefig(plot_file, dpi=150)
    plt.close()
    print(f"Saved scaling plot to {plot_file}")

if __name__ == "__main__":
    main()
