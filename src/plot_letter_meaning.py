"""Generate summary publication-quality plots for Arabic Letter Meaning Hypotheses (H1, H2, H3)."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def main():
    with open(RESULTS_DIR / "h1_letter_meaning.json", "r", encoding="utf-8") as f:
        h1_data = json.load(f)
    with open(RESULTS_DIR / "h2_h3_submorphemes.json", "r", encoding="utf-8") as f:
        h2_h3_data = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    # ----------------------------------------------------
    # Subplot 1: H1 Vector Similarity (خ vs OCP Null)
    # ----------------------------------------------------
    ax1 = axes[0, 0]
    kha_any = next(item for item in h1_data["w2v_embedding_tests"] if item["target"] == "خ" and item["position"] == "any")
    kha_c3 = next(item for item in h1_data["w2v_embedding_tests"] if item["target"] == "خ" and item["position"] == "C3")

    mu_null = kha_any["ocp_null_mean"]
    sigma_null = kha_any["ocp_null_std"]
    obs_any = kha_any["observed_sim"]
    obs_c3 = kha_c3["observed_sim"]

    x = np.linspace(mu_null - 4 * sigma_null, obs_c3 + 2 * sigma_null, 500)
    y = (1.0 / (sigma_null * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu_null) / sigma_null) ** 2)

    ax1.plot(x, y, color="#2b5c8f", lw=2, label="OCP Null (10k perms)")
    ax1.fill_between(x, y, color="#2b5c8f", alpha=0.15)
    ax1.axvline(obs_any, color="#d95f02", lw=2.5, ls="--", label=f"خ (any): {obs_any:.3f} (d=+3.56***)")
    ax1.axvline(obs_c3, color="#7570b3", lw=2.5, ls="-.", label=f"خ (C3): {obs_c3:.3f} (d=+4.33***)")
    ax1.set_title("H1: Semantic Clustering of 'خ' vs OCP Null", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mean Cosine Similarity (Word2Vec 100d)", fontsize=10)
    ax1.set_ylabel("Probability Density", fontsize=10)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # ----------------------------------------------------
    # Subplot 2: H1 Dictionary Tag Odds Ratio
    # ----------------------------------------------------
    ax2 = axes[0, 1]
    targets = ["خ\n(SOFT)", "ق\n(FORCE)", "Emphatics\n(ENCLOSED)", "ح\n(HEAT)"]
    or_values = []
    p_values = []
    for t_name, t_key in [("خ", "خ"), ("ق", "ق"), ("Emphatics", "EMPHATICS"), ("ح", "ح")]:
        entry = next(item for item in h1_data["tag_enrichment"] if item["target"] == t_key)
        or_values.append(entry["or_vs_cohort"])
        p_values.append(entry["p_cohort_holm"])

    colors = ["#2ca02c" if p < 0.05 else "#7f7f7f" for p in p_values]
    bars = ax2.bar(targets, or_values, color=colors, width=0.55, edgecolor="black", alpha=0.85)
    ax2.axhline(1.0, color="black", linestyle="--", lw=1.2, label="Baseline (OR = 1.0)")
    ax2.set_title("H1: Dictionary Tag Enrichment vs Cohort", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Odds Ratio (CAMeL Glosses)", fontsize=10)
    ax2.set_ylim(0, 2.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    for bar, p_val, or_val in zip(bars, p_values, or_values):
        height = bar.get_height()
        label = f"OR={or_val:.2f}\n" + (f"p={p_val:.3f}*" if p_val < 0.05 else f"p={p_val:.3f} (n.s.)")
        ax2.annotate(label,
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold" if p_val < 0.05 else "normal")
    ax2.legend(loc="upper right", fontsize=9)

    # ----------------------------------------------------
    # Subplot 3: H2 Permutation Families (Al-Ishtiqaq Al-Akbar)
    # ----------------------------------------------------
    ax3 = axes[1, 0]
    h2_w2v = h2_h3_data["h2_permutations_w2v"]
    mu_h2_null = h2_w2v["ocp_null_mean"]
    sigma_h2_null = h2_w2v["ocp_null_std"]
    obs_h2 = h2_w2v["observed_mean_sim"]

    x_h2 = np.linspace(mu_h2_null - 4 * sigma_h2_null, mu_h2_null + 4 * sigma_h2_null, 500)
    y_h2 = (1.0 / (sigma_h2_null * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_h2 - mu_h2_null) / sigma_h2_null) ** 2)

    ax3.plot(x_h2, y_h2, color="#2b5c8f", lw=2, label="OCP Null (10k perms)")
    ax3.fill_between(x_h2, y_h2, color="#2b5c8f", alpha=0.15)
    ax3.axvline(obs_h2, color="#d95f02", lw=2.5, ls="--",
                label=f"Observed: {obs_h2:.4f}\n(d=-0.29, p=0.76 n.s.)")
    ax3.axvline(h2_w2v["inplace_2of3_mean"], color="#1b9e77", lw=1.5, ls=":",
                label=f"In-place 2-of-3: {h2_w2v['inplace_2of3_mean']:.4f}")
    ax3.set_title("H2: Permutation Families vs OCP Null", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Mean Cosine Similarity across 448 Families", fontsize=10)
    ax3.set_ylabel("Probability Density", fontsize=10)
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(True, linestyle=":", alpha=0.6)

    # ----------------------------------------------------
    # Subplot 4: H3 Two-Letter Nuclei (Al-Thuna'iyyah)
    # ----------------------------------------------------
    ax4 = axes[1, 1]
    nuclei_types = ["Initial\n(C1-C2)", "Final\n(C2-C3)", "Discontinuous\n(C1-C3)"]
    obs_nuclei = [
        h2_h3_data["h3_nuclei_w2v"]["C1_C2"]["observed_mean_sim"],
        h2_h3_data["h3_nuclei_w2v"]["C2_C3"]["observed_mean_sim"],
        h2_h3_data["h3_nuclei_w2v"]["C1_C3"]["observed_mean_sim"],
    ]
    null_nuclei = [
        h2_h3_data["h3_nuclei_w2v"]["C1_C2"]["null_mean"],
        h2_h3_data["h3_nuclei_w2v"]["C2_C3"]["null_mean"],
        h2_h3_data["h3_nuclei_w2v"]["C1_C3"]["null_mean"],
    ]
    p_nuclei = [
        h2_h3_data["h3_nuclei_w2v"]["C1_C2"]["p_value"],
        h2_h3_data["h3_nuclei_w2v"]["C2_C3"]["p_value"],
        h2_h3_data["h3_nuclei_w2v"]["C1_C3"]["p_value"],
    ]

    x_indices = np.arange(len(nuclei_types))
    width = 0.32

    rects1 = ax4.bar(x_indices - width / 2, obs_nuclei, width, label="Observed Nuclei", color="#e7298a", alpha=0.85, edgecolor="black")
    rects2 = ax4.bar(x_indices + width / 2, null_nuclei, width, label="OCP Null", color="#7570b3", alpha=0.55, edgecolor="black")

    ax4.set_title("H3: Two-Letter Nuclei vs OCP Null", fontsize=12, fontweight="bold")
    ax4.set_xticks(x_indices)
    ax4.set_xticklabels(nuclei_types, fontsize=10)
    ax4.set_ylabel("Mean Cosine Similarity", fontsize=10)
    ax4.set_ylim(0, 0.22)
    ax4.grid(axis="y", linestyle=":", alpha=0.6)
    ax4.legend(loc="lower right", fontsize=9)

    for i, (r1, p_val) in enumerate(zip(rects1, p_nuclei)):
        ax4.annotate(f"p={p_val:.2f} (n.s.)",
                     xy=(r1.get_x() + width, r1.get_height()),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5)

    out_path = RESULTS_DIR / "letter_meaning_distributions.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved summary distribution plot to {out_path}")

if __name__ == "__main__":
    main()
