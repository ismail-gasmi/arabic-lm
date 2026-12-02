"""Plot dev_bpc.png across 5 smoke arms for Task 03 - T4."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    smoke_dir = Path("projects/arabic-lm/results/smoke")
    out_png = smoke_dir / "dev_bpc.png"
    arms = ["bpe8k_flat", "morphbpe8k_flat", "rp_flat", "rp_pooled", "bpe8k_pooled"]
    colors = {
        "bpe8k_flat": "#1f77b4",
        "morphbpe8k_flat": "#ff7f0e",
        "rp_flat": "#2ca02c",
        "rp_pooled": "#d62728",
        "bpe8k_pooled": "#9467bd",
    }
    
    plt.figure(figsize=(10, 6))
    
    for arm in arms:
        jsonl_path = smoke_dir / f"{arm}.jsonl"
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
            plt.plot(words_seen, dev_bpc, marker="o", label=arm, color=colors.get(arm, "black"), linewidth=2)
            
    plt.xlabel("Words Seen (Train)", fontsize=12)
    plt.ylabel("Dev Bits Per Character (BPC - Lower is better)", fontsize=12)
    plt.title("Task 03 - T4: Dev BPC vs Words Seen Across 5 Arms", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_png), dpi=150)
    plt.close()
    print(f"Saved plot to {out_png}")

if __name__ == "__main__":
    main()
