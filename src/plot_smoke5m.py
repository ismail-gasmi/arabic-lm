"""Plot dev_bpc.png comparing 2M-word and 5M-word runs for Task 03 - T7."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    smoke2m_dir = Path("projects/arabic-lm/results/smoke")
    smoke5m_dir = Path("projects/arabic-lm/results/smoke5m")
    out_png = smoke5m_dir / "dev_bpc.png"
    
    arms = ["bpe8k_flat", "rp_pooled", "bpe8k_pooled"]
    colors = {
        "bpe8k_flat": "#1f77b4",
        "rp_pooled": "#d62728",
        "bpe8k_pooled": "#9467bd",
    }
    
    plt.figure(figsize=(11, 6.5))
    
    # 2M runs (dashed lines)
    for arm in arms:
        jsonl_path = smoke2m_dir / f"{arm}.jsonl"
        if not jsonl_path.exists():
            continue
        words_seen = []
        dev_bpc = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if "words_seen" in d and "dev_bpc" in d and d["dev_bpc"] is not None:
                    words_seen.append(d["words_seen"])
                    dev_bpc.append(d["dev_bpc"])
        if words_seen and dev_bpc:
            plt.plot(words_seen, dev_bpc, linestyle="--", alpha=0.6, label=f"{arm} (2M smoke)", color=colors.get(arm, "black"))
            
    # 5M runs (solid lines)
    for arm in arms:
        jsonl_path = smoke5m_dir / f"{arm}.jsonl"
        if not jsonl_path.exists():
            continue
        words_seen = []
        dev_bpc = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if "words_seen" in d and "dev_bpc" in d and d["dev_bpc"] is not None:
                    words_seen.append(d["words_seen"])
                    dev_bpc.append(d["dev_bpc"])
        if words_seen and dev_bpc:
            plt.plot(words_seen, dev_bpc, marker="o", linewidth=2.2, label=f"{arm} (5M extended)", color=colors.get(arm, "black"))
            
    plt.xlabel("Words Seen (Train)", fontsize=12)
    plt.ylabel("Dev Bits Per Character (BPC - Lower is better)", fontsize=12)
    plt.title("Task 03 - T7: Dev BPC vs Words Seen (2M Smoke vs 5M Extended)", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=150)
    plt.close()
    print(f"Saved plot to {out_png}")

if __name__ == "__main__":
    main()
