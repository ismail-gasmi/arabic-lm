"""2D Cluster Analysis and Projection of Learned Pattern Vectors (Task 04 - T6).

Inspects whether learned pattern representations cluster by semantic meaning:
- Agent forms (فاعل)
- Patient forms (مفعول)
- Place / Time nouns (مَفْعَل)
- Instrument nouns (مِفْعَال)
- Verbal Nouns / Masdar (تفعيل، إفعال، افتعال)
- Intensive / Attribute (فَعِيل)
- Comparative / Defect (أَفْعَل)
- Nisba (نسبة)

Computes 2D PCA projection and saves plot to projects/arabic-lm/results/t6/pattern_clusters.png.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.pooled import PooledLMConfig, WordPooledLM
from tok_rp import RootPatternTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def plot_pattern_clusters(
    models_dict: Dict[str, Tuple[WordPooledLM, Path]],
    features_path: Path,
    out_plot_path: Path,
):
    """Generate 2D PCA cluster plots for learned pattern representations across arms."""
    with open(features_path, "r", encoding="utf-8") as f:
        feat_data = json.load(f)

    meta = feat_data["metadata"]
    role_names = meta["role_names"]
    features_by_id = feat_data["features_by_id"]

    PAT_START_ID = 3760
    PAT_END_ID = 6540
    n_pats = PAT_END_ID - PAT_START_ID

    # Color palette and markers for roles
    ROLE_COLORS = {
        "AGENT": "#e41a1c",          # Red
        "PATIENT": "#377eb8",        # Blue
        "PLACE_TIME": "#4daf4a",     # Green
        "INSTRUMENT": "#984ea3",     # Purple
        "VERBAL_NOUN": "#ff7f00",    # Orange
        "INTENSIVE_ADJ": "#a65628",  # Brown
        "COMPARATIVE": "#f781bf",    # Pink
        "NISBA": "#999999",          # Gray
        "BASE_OTHER": "#cccccc",     # Light Gray
    }

    # Canonical patterns to label on the plot
    CANONICAL_PATS = {
        "[P:1ا23]": "فاعل (Agent)",
        "[P:م12و3]": "مفعول (Patient)",
        "[P:م123]": "مَفْعَل (Place/Time)",
        "[P:م12ا3]": "مِفْعَال (Instrument)",
        "[P:ت12ي3]": "تَفْعِيل (VN Form II)",
        "[P:إ12ا3]": "إِفْعَال (VN Form IV)",
        "[P:أ123]": "أَفْعَل (Comp/Defect)",
        "[P:12ي3]": "فَعِيل (Intensive)",
        "[P:123ي]": "فَعْلِيّ (Nisba)",
        "[P:است123]": "اِسْتَفْعَل (Form X)",
        "[P:1ت23]": "اِفْتَعَل (Form VIII)",
    }

    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (arm_name, (model, tok_path)) in zip(axes, models_dict.items()):
        tok = RootPatternTokenizer.load(tok_path)
        id_to_tok = tok.id_to_token

        with torch.no_grad():
            if model.pattern_mode in ("features", "operator"):
                pat_vecs = model.get_pattern_embeddings().cpu().numpy()
            else:
                pat_vecs = model.tok_embeddings.weight[PAT_START_ID:PAT_END_ID].cpu().numpy()

        # Compute 2D PCA projection
        mean_vec = pat_vecs.mean(axis=0)
        centered = pat_vecs - mean_vec
        # SVD for PCA
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ vt[:2].T  # (n_pats, 2)

        # Plot points grouped by semantic role
        for r_name in [
            "BASE_OTHER", "NISBA", "VERBAL_NOUN", "INTENSIVE_ADJ",
            "COMPARATIVE", "PLACE_TIME", "INSTRUMENT", "PATIENT", "AGENT"
        ]:
            indices = [
                i for i in range(n_pats)
                if role_names[features_by_id[str(PAT_START_ID + i)][1]] == r_name
            ]
            if not indices:
                continue

            alpha = 0.25 if r_name in ("BASE_OTHER", "NISBA") else 0.75
            size = 12 if r_name in ("BASE_OTHER", "NISBA") else 32
            ax.scatter(
                coords[indices, 0],
                coords[indices, 1],
                color=ROLE_COLORS.get(r_name, "#333333"),
                label=r_name,
                alpha=alpha,
                s=size,
                edgecolors="none" if r_name in ("BASE_OTHER", "NISBA") else "black",
                linewidths=0.5,
            )

        # Annotate canonical patterns
        for tok_str, annot_label in CANONICAL_PATS.items():
            if tok_str in tok.token_to_id:
                tid = tok.token_to_id[tok_str]
                if PAT_START_ID <= tid < PAT_END_ID:
                    idx = tid - PAT_START_ID
                    x, y = coords[idx, 0], coords[idx, 1]
                    ax.scatter([x], [y], color="black", s=70, marker="x", zorder=5)
                    ax.annotate(
                        annot_label,
                        (x, y),
                        fontsize=9,
                        fontweight="bold",
                        xytext=(5, 5),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="#555"),
                        zorder=6,
                    )

        ax.set_title(f"{arm_name} (2D PCA of Patterns)", fontsize=12, fontweight="bold")
        ax.set_xlabel("PCA Component 1", fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("PCA Component 2", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)

    # Put legend outside on the right
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.12, 0.5), title="Semantic Role")
    plt.tight_layout()

    out_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot_path, dpi=200, bbox_inches="tight")
    logging.info("Saved pattern clusters plot to %s", out_plot_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot 2D Pattern Clusters.")
    parser.add_argument("--features-path", type=Path, default=Path("projects/arabic-lm/data/pattern_features.json"))
    parser.add_argument("--out-plot", type=Path, default=Path("projects/arabic-lm/results/t6/pattern_clusters.png"))
    parser.add_argument("--checkpoints", nargs="+", required=True, help="List of arm_name:config_path:ckpt_path:tok_path")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    models_dict = {}

    for item in args.checkpoints:
        arm_name, cfg_p, ckpt_p, tok_p = item.split(":")
        with open(cfg_p, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        tok = RootPatternTokenizer.load(Path(tok_p))
        vocab_size = len(tok.token_to_id)

        p_cfg = PooledLMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
            n_local_layers=cfg.get("n_local_layers", 1),
            dropout=cfg.get("dropout", 0.0),
            pattern_mode=cfg.get("pattern_mode", "free"),
            pattern_features_path=cfg.get("pattern_features_path", "projects/arabic-lm/data/pattern_features.json"),
            operator_rank=cfg.get("operator_rank", 8),
            residual_scale=cfg.get("residual_scale", 0.1),
        )

        model = WordPooledLM(p_cfg).to(device)
        ckpt = torch.load(ckpt_p, map_location=device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        models_dict[arm_name] = (model, Path(tok_p))

    plot_pattern_clusters(models_dict, args.features_path, args.out_plot)


if __name__ == "__main__":
    main()
