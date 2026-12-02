"""
Task 10 Step E5: Cost Model — What Does Each Way of Cutting the Text Cost?

Evaluates 7 structural setups on UD Arabic-PADT dev (909 sentences) and on the
first 200,000 words of dev_wiki (CAMeL features):
  (a) flat BPE tokens (bpe8k)
  (b) flat words
  (c) fixed 2-word chunks
  (d) fixed 3-word chunks
  (e) Task 09 segments (with words outside as single units)
  (f) clauses from E4
  (g) segments inside clauses (three levels)

Computes:
  - units per 100 words, and unit length (mean, 95th percentile)
  - attention-cost proxy per sentence = Σ over units (unit length²) + (number of units)²,
    relative to flat word-level cost N² and to flat BPE cost T²
  - links kept inside a unit (PADT only): share of all link-class links with both ends in one unit
  - decisions correct (PADT only, from E2): best case and role accuracy available at that unit
  - Pareto analysis and plot: results/structure_search/cost_vs_links.png
"""

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tokenizers import Tokenizer
from transforms import remove_marks
from structure.analyze import analyze_words, tokenize_sentence
from structure.clauses import ClauseSplitter
from structure.eval_s3_ud import UPOS_MAP, get_surface_tokens_alignment, parse_ud_conllu
from structure.segmenter import StructureSegmenter
from structure.ud_roles import (
    LINK_CLASSES,
    extract_ud_links,
    get_task09_segments,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_e5_cost_model")

E2_RESULTS_PATH = PROJECT_DIR / "results" / "structure_search" / "e2_decision_layers.json"
BPE_PATH = PROJECT_DIR / "data" / "tokenizers" / "bpe_8000.json"
OUT_JSON_PATH = PROJECT_DIR / "results" / "structure_search" / "e5_cost_model.json"
OUT_PLOT_PATH = PROJECT_DIR / "results" / "structure_search" / "cost_vs_links.png"


def load_e2_accuracies() -> Dict[str, Dict[str, Any]]:
    """Load precomputed best case and role accuracies from Step E2."""
    if not E2_RESULTS_PATH.exists():
        logger.warning(f"E2 results file not found at {E2_RESULTS_PATH}. Returning fallback values.")
        return {}

    with open(E2_RESULTS_PATH, "r", encoding="utf-8") as f:
        e2_data = json.load(f)

    # Map setup name to E2 feature set
    # (a) BPE: baseline / not available at subword level
    # (b) flat words: W1
    # (c) fixed 2-word chunks: W2
    # (d) fixed 3-word chunks: W3
    # (e) Task 09 segments: SEG
    # (f) clauses from E4: CL
    # (g) segments inside clauses: CL
    mapping = {
        "a_flat_bpe": None,
        "b_flat_words": "W1",
        "c_fixed_2word": "W2",
        "d_fixed_3word": "W3",
        "e_task09_segments": "SEG",
        "f_e4_clauses": "CL",
        "g_segments_in_clauses": "CL",
    }

    acc_map = {}
    results_dict = e2_data.get("results", {})
    res_g = results_dict.get("Setting_G", {})
    res_c = results_dict.get("Setting_C", {})

    for setup_key, feat_name in mapping.items():
        if feat_name is None:
            acc_map[setup_key] = {
                "setting_G": {"case_acc": None, "role_acc": None},
                "setting_C": {"case_acc": None, "role_acc": None},
            }
        else:
            g_case = res_g.get("case", {}).get(feat_name, {}).get("accuracy")
            g_role = res_g.get("role", {}).get(feat_name, {}).get("accuracy")
            c_case = res_c.get("case", {}).get(feat_name, {}).get("accuracy")
            c_role = res_c.get("role", {}).get(feat_name, {}).get("accuracy")
            acc_map[setup_key] = {
                "setting_G": {
                    "case_acc": float(g_case) if g_case is not None else None,
                    "role_acc": float(g_role) if g_role is not None else None,
                },
                "setting_C": {
                    "case_acc": float(c_case) if c_case is not None else None,
                    "role_acc": float(c_role) if c_role is not None else None,
                },
            }

    return acc_map


def compute_bootstrap_ci(data: np.ndarray, n_boot: int = 1000, seed: int = 7) -> Tuple[float, float, float]:
    """Compute mean and 95% bootstrap confidence interval over 1D array."""
    if len(data) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(data))
    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, len(data), size=(n_boot, len(data)))
    boot_means = np.mean(data[boot_indices], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return mean_val, ci_low, ci_high


def evaluate_padt_dev(
    sentences: List[Dict[str, Any]],
    bpe: Tokenizer,
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
) -> Dict[str, Any]:
    """
    Evaluate setups (a)-(g) on UD Arabic-PADT dev.
    Computes unit counts, unit lengths, attention costs, and links kept inside units.
    """
    logger.info(f"--- Evaluating PADT Dev ({len(sentences)} sentences) ---")

    setups = [
        "a_flat_bpe",
        "b_flat_words",
        "c_fixed_2word",
        "d_fixed_3word",
        "e_task09_segments",
        "f_e4_clauses",
        "g_segments_in_clauses",
    ]

    # Metrics accumulation
    total_words = 0
    total_bpe = 0
    total_links = 0

    # Per-sentence data: for bootstrapping
    # Each list stores per-sentence metric values
    sent_word_counts = []
    sent_bpe_counts = []

    # Costs per sentence:
    # cost_word = N^2, cost_bpe = T^2
    sent_cost_word = []
    sent_cost_bpe = []
    sent_setup_costs = {s: [] for s in setups}

    # Unit lengths across the corpus
    setup_unit_lengths = {s: [] for s in setups}
    setup_unit_counts = {s: 0 for s in setups}

    # Links kept counters
    setup_links_kept = {s: 0 for s in setups}
    setup_links_kept_clause_level = 0  # For setup g clause-level
    class_links_total = {cls: 0 for cls in LINK_CLASSES}
    class_links_kept = {s: {cls: 0 for cls in LINK_CLASSES} for s in setups}

    # Per-sentence link kept shares for bootstrap CI
    sent_total_links = []
    sent_kept_links = {s: [] for s in setups}
    sent_kept_links_g_clause = []

    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        n = len(tokens)
        text = sent["meta"]["text"]
        bpe_ids = bpe.encode(text).ids
        t = len(bpe_ids)

        total_words += n
        total_bpe += t
        sent_word_counts.append(n)
        sent_bpe_counts.append(t)

        cost_w = n ** 2
        cost_b = t ** 2
        sent_cost_word.append(cost_w)
        sent_cost_bpe.append(cost_b)

        # Build clean Setting G words_data
        words_data = []
        for tok in tokens:
            form = tok["form"]
            upos = tok["upos"]
            feats = tok["feats"]
            pos = UPOS_MAP.get(upos, "unk")
            stt = "def" if feats.get("Definite") == "Def" else ("cons" if feats.get("Definite") == "Cons" else ("indef" if feats.get("Definite") == "Ind" else "na"))
            gen = "m" if feats.get("Gender") == "Masc" else ("f" if feats.get("Gender") == "Fem" else "na")
            num = "s" if feats.get("Number") == "Sing" else ("d" if feats.get("Number") == "Dual" else ("p" if feats.get("Number") == "Plur" else "na"))
            prc0 = "Al_det" if feats.get("Definite") == "Def" and (form.startswith("ال") or form.startswith("لل")) else "0"
            words_data.append({
                "surface": form,
                "analyses": [{
                    "pos": pos, "prc0": prc0, "prc1": "0", "prc2": "0", "prc3": "0",
                    "enc0": "0", "stt": stt, "gen": gen, "num": num, "diptote": False,
                    "lex": tok["lemma"], "score": 1.0,
                }],
            })

        # Run segmenter and clause splitter
        cl_res = splitter.split_sentences_into_clauses(words_data)
        seg_spans = get_task09_segments(sent, segmenter)
        links = extract_ud_links(sent, segmenter=segmenter)

        # -------------------------------------------------------------
        # Define units and token mappings (1-based token ID -> unit_id)
        # -------------------------------------------------------------

        # (a) Flat BPE tokens: T units
        sent_setup_costs["a_flat_bpe"].append(cost_b)
        setup_unit_counts["a_flat_bpe"] += t
        # In terms of words, unit length is n/t; in BPE tokens, 1 token
        setup_unit_lengths["a_flat_bpe"].extend([n / max(1, t)] * t)

        # (b) Flat words: N units of length 1
        sent_setup_costs["b_flat_words"].append(cost_w)
        setup_unit_counts["b_flat_words"] += n
        setup_unit_lengths["b_flat_words"].extend([1] * n)

        # (c) Fixed 2-word chunks
        k2 = (n + 1) // 2
        lens_2 = [2] * (n // 2) + ([1] if n % 2 != 0 else [])
        cost_2 = sum(l**2 for l in lens_2) + (k2 ** 2)
        sent_setup_costs["c_fixed_2word"].append(cost_2)
        setup_unit_counts["c_fixed_2word"] += k2
        setup_unit_lengths["c_fixed_2word"].extend(lens_2)
        unit_map_c = {i: (i - 1) // 2 for i in range(1, n + 1)}

        # (d) Fixed 3-word chunks
        k3 = (n + 2) // 3
        lens_3 = [3] * (n // 3) + ([n % 3] if n % 3 != 0 else [])
        cost_3 = sum(l**2 for l in lens_3) + (k3 ** 2)
        sent_setup_costs["d_fixed_3word"].append(cost_3)
        setup_unit_counts["d_fixed_3word"] += k3
        setup_unit_lengths["d_fixed_3word"].extend(lens_3)
        unit_map_d = {i: (i - 1) // 3 for i in range(1, n + 1)}

        # (e) Task 09 segments (+ single words outside)
        # seg_spans are 1-based (s, e)
        covered_e = set()
        lens_e = []
        unit_map_e = {i: -i for i in range(1, n + 1)}
        for seg_id, (s_idx, e_idx) in enumerate(seg_spans):
            lens_e.append(e_idx - s_idx + 1)
            for i in range(s_idx, e_idx + 1):
                covered_e.add(i)
                unit_map_e[i] = seg_id
        n_single_e = n - len(covered_e)
        lens_e.extend([1] * n_single_e)
        k_e = len(lens_e)
        cost_e = sum(l**2 for l in lens_e) + (k_e ** 2)
        sent_setup_costs["e_task09_segments"].append(cost_e)
        setup_unit_counts["e_task09_segments"] += k_e
        setup_unit_lengths["e_task09_segments"].extend(lens_e)

        # (f) E4 clauses
        cl_lens = [c["length"] for c in cl_res["clauses"]]
        k_f = len(cl_lens)
        cost_f = sum(l**2 for l in cl_lens) + (k_f ** 2)
        sent_setup_costs["f_e4_clauses"].append(cost_f)
        setup_unit_counts["f_e4_clauses"] += k_f
        setup_unit_lengths["f_e4_clauses"].extend(cl_lens)
        unit_map_f = {}
        for c_id, cl in enumerate(cl_res["clauses"]):
            cs, ce = cl["span"]  # 0-based
            for i in range(cs + 1, ce + 2):
                unit_map_f[i] = c_id

        # (g) Segments inside clauses (three levels)
        # Level 3: Clauses (C clauses -> C^2)
        # Level 2: Inside clause c, M_c segments -> M_c^2
        # Level 1: Inside segment s, L_s words -> L_s^2
        c_num = len(cl_res["clauses"])
        cost_g = c_num ** 2
        unit_map_g_seg = {}
        lens_g_segments = []
        global_seg_id = 0

        for c_id, cl in enumerate(cl_res["clauses"]):
            cs, ce = cl["span"]  # 0-based
            c_toks = set(range(cs + 1, ce + 2))
            c_covered = set()
            c_seg_lens = []

            for s_idx, e_idx in seg_spans:
                inter = set(range(s_idx, e_idx + 1)) & c_toks
                if inter:
                    c_seg_lens.append(len(inter))
                    c_covered.update(inter)
                    for i in inter:
                        unit_map_g_seg[i] = global_seg_id
                    global_seg_id += 1

            uncovered = sorted(list(c_toks - c_covered))
            for i in uncovered:
                unit_map_g_seg[i] = global_seg_id
                global_seg_id += 1
                c_seg_lens.append(1)

            m_c = len(c_seg_lens)
            cost_g += (m_c ** 2) + sum(l**2 for l in c_seg_lens)
            lens_g_segments.extend(c_seg_lens)

        sent_setup_costs["g_segments_in_clauses"].append(cost_g)
        setup_unit_counts["g_segments_in_clauses"] += len(lens_g_segments)
        setup_unit_lengths["g_segments_in_clauses"].extend(lens_g_segments)

        # -------------------------------------------------------------
        # Evaluate Links Kept inside Units
        # -------------------------------------------------------------
        s_links_count = len(links)
        total_links += s_links_count
        sent_total_links.append(s_links_count)

        s_kept = {s: 0 for s in setups}
        s_kept_g_cl = 0

        for lnk in links:
            cls = lnk["link_class"]
            class_links_total[cls] += 1
            g = lnk["gov_id"]
            d = lnk["dep_id"]

            # (a) BPE: 0 (subword cannot contain distinct words)
            # (b) Words: 0 (dependency links connect distinct words)

            # (c) Fixed 2-word
            if unit_map_c.get(g) == unit_map_c.get(d):
                setup_links_kept["c_fixed_2word"] += 1
                class_links_kept["c_fixed_2word"][cls] += 1
                s_kept["c_fixed_2word"] += 1

            # (d) Fixed 3-word
            if unit_map_d.get(g) == unit_map_d.get(d):
                setup_links_kept["d_fixed_3word"] += 1
                class_links_kept["d_fixed_3word"][cls] += 1
                s_kept["d_fixed_3word"] += 1

            # (e) Task 09 segments
            if unit_map_e.get(g) == unit_map_e.get(d):
                setup_links_kept["e_task09_segments"] += 1
                class_links_kept["e_task09_segments"][cls] += 1
                s_kept["e_task09_segments"] += 1

            # (f) E4 clauses
            if unit_map_f.get(g) == unit_map_f.get(d):
                setup_links_kept["f_e4_clauses"] += 1
                class_links_kept["f_e4_clauses"][cls] += 1
                s_kept["f_e4_clauses"] += 1

            # (g) Segments inside clauses:
            # Segment level:
            if unit_map_g_seg.get(g) == unit_map_g_seg.get(d):
                setup_links_kept["g_segments_in_clauses"] += 1
                class_links_kept["g_segments_in_clauses"][cls] += 1
                s_kept["g_segments_in_clauses"] += 1
            # Clause level:
            if unit_map_f.get(g) == unit_map_f.get(d):
                setup_links_kept_clause_level += 1
                s_kept_g_cl += 1

        for s in setups:
            sent_kept_links[s].append(s_kept[s])
        sent_kept_links_g_clause.append(s_kept_g_cl)

    # -----------------------------------------------------------------
    # Compute Aggregate Metrics & Bootstrap CIs
    # -----------------------------------------------------------------
    sum_cost_w = sum(sent_cost_word)
    sum_cost_b = sum(sent_cost_bpe)

    results_dev: Dict[str, Any] = {
        "total_sentences": len(sentences),
        "total_words": total_words,
        "total_bpe": total_bpe,
        "total_links": total_links,
        "setups": {},
    }

    # Sentence bootstrap resamples for link shares and relative costs
    rng = np.random.RandomState(7)
    n_boot = 1000
    n_sents = len(sentences)
    boot_indices = rng.randint(0, n_sents, size=(n_boot, n_sents))

    # Pre-gather numpy arrays
    arr_cost_w = np.array(sent_cost_word, dtype=np.float64)
    arr_cost_b = np.array(sent_cost_bpe, dtype=np.float64)
    arr_links_tot = np.array(sent_total_links, dtype=np.float64)

    boot_sum_cost_w = np.sum(arr_cost_w[boot_indices], axis=1)
    boot_sum_cost_b = np.sum(arr_cost_b[boot_indices], axis=1)
    boot_sum_links_tot = np.sum(arr_links_tot[boot_indices], axis=1)

    for s in setups:
        arr_s_cost = np.array(sent_setup_costs[s], dtype=np.float64)
        arr_s_kept = np.array(sent_kept_links[s], dtype=np.float64)

        # Micro relative costs: sum(Cost) / sum(N^2)
        rel_cost_n2_micro = float(np.sum(arr_s_cost) / sum_cost_w)
        rel_cost_t2_micro = float(np.sum(arr_s_cost) / sum_cost_b)

        # Bootstrap CIs for relative cost vs N^2
        boot_s_cost = np.sum(arr_s_cost[boot_indices], axis=1)
        boot_rel_n2 = boot_s_cost / boot_sum_cost_w
        ci_rel_n2 = [float(np.percentile(boot_rel_n2, 2.5)), float(np.percentile(boot_rel_n2, 97.5))]

        # Bootstrap CIs for relative cost vs T^2
        boot_rel_t2 = boot_s_cost / boot_sum_cost_b
        ci_rel_t2 = [float(np.percentile(boot_rel_t2, 2.5)), float(np.percentile(boot_rel_t2, 97.5))]

        # Links kept share
        links_kept_count = setup_links_kept[s]
        links_kept_share = (links_kept_count / total_links) if total_links > 0 else 0.0

        # Bootstrap CIs for links kept
        boot_s_kept = np.sum(arr_s_kept[boot_indices], axis=1)
        boot_share_links = boot_s_kept / np.maximum(1.0, boot_sum_links_tot)
        ci_links = [float(np.percentile(boot_share_links, 2.5)), float(np.percentile(boot_share_links, 97.5))]

        # Units per 100 words
        n_units = setup_unit_counts[s]
        units_per_100 = (n_units / total_words) * 100.0

        # Unit length statistics
        lens = setup_unit_lengths[s]
        mean_len = float(np.mean(lens)) if lens else 0.0
        p95_len = float(np.percentile(lens, 95)) if lens else 0.0

        # Per-class links breakdown
        class_breakdown = {}
        for cls in LINK_CLASSES:
            cls_tot = class_links_total[cls]
            cls_k = class_links_kept[s][cls]
            class_breakdown[cls] = {
                "total": cls_tot,
                "kept": cls_k,
                "share": (cls_k / cls_tot) if cls_tot > 0 else 0.0,
            }

        res_dict = {
            "units_per_100_words": round(units_per_100, 2),
            "unit_length": {
                "mean": round(mean_len, 2),
                "p95": round(p95_len, 2),
            },
            "attention_cost": {
                "total_ops": int(np.sum(arr_s_cost)),
                "rel_cost_vs_n2": round(rel_cost_n2_micro, 4),
                "rel_cost_vs_n2_ci95": [round(ci_rel_n2[0], 4), round(ci_rel_n2[1], 4)],
                "rel_cost_vs_t2": round(rel_cost_t2_micro, 4),
                "rel_cost_vs_t2_ci95": [round(ci_rel_t2[0], 4), round(ci_rel_t2[1], 4)],
            },
            "links_kept": {
                "total_kept": links_kept_count,
                "total_links": total_links,
                "share": round(links_kept_share * 100.0, 2),
                "ci95": [round(ci_links[0] * 100.0, 2), round(ci_links[1] * 100.0, 2)],
                "by_class": class_breakdown,
            },
        }

        # For setup g, also include clause-level links kept
        if s == "g_segments_in_clauses":
            arr_g_cl = np.array(sent_kept_links_g_clause, dtype=np.float64)
            boot_g_cl = np.sum(arr_g_cl[boot_indices], axis=1) / np.maximum(1.0, boot_sum_links_tot)
            res_dict["links_kept"]["clause_level_share"] = round(
                (setup_links_kept_clause_level / total_links) * 100.0, 2
            )
            res_dict["links_kept"]["clause_level_ci95"] = [
                round(float(np.percentile(boot_g_cl, 2.5)) * 100.0, 2),
                round(float(np.percentile(boot_g_cl, 97.5)) * 100.0, 2),
            ]

        results_dev["setups"][s] = res_dict

    return results_dev


def evaluate_dev_wiki_200k(
    dev_wiki_path: Path,
    bpe: Tokenizer,
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
    max_words: int = 200000,
) -> Dict[str, Any]:
    """
    Evaluate setups (a)-(g) on the first 200,000 words of dev_wiki using CAMeL features.
    Computes units per 100 words, unit lengths, and relative attention costs.
    """
    logger.info(f"--- Evaluating first {max_words:,} words of {dev_wiki_path.name} ---")

    setups = [
        "a_flat_bpe",
        "b_flat_words",
        "c_fixed_2word",
        "d_fixed_3word",
        "e_task09_segments",
        "f_e4_clauses",
        "g_segments_in_clauses",
    ]

    total_words = 0
    total_bpe = 0
    lines_processed = 0

    sent_cost_word = []
    sent_cost_bpe = []
    sent_setup_costs = {s: [] for s in setups}

    setup_unit_lengths = {s: [] for s in setups}
    setup_unit_counts = {s: 0 for s in setups}

    t0 = time.time()

    with open(dev_wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = remove_marks(line).strip()
            if not clean_line:
                continue

            # Tokenize into words and punctuation
            tokens = tokenize_sentence(clean_line)
            n = len(tokens)
            if n == 0:
                continue

            # BPE tokens
            bpe_ids = bpe.encode(clean_line).ids
            t = len(bpe_ids)

            total_words += n
            total_bpe += t
            lines_processed += 1

            cost_w = n ** 2
            cost_b = t ** 2
            sent_cost_word.append(cost_w)
            sent_cost_bpe.append(cost_b)

            # Analyze words with CAMeL (cached)
            analyzed_data = analyze_words(tokens, top_k=4)

            # Split clauses & segments
            cl_res = splitter.split_sentences_into_clauses(analyzed_data)
            seg_res = segmenter.segment_sentence(analyzed_data)
            seg_spans = [s["span"] for s in seg_res.get("segments", [])]  # 0-based [s, e]

            # ---------------------------------------------------------
            # (a) Flat BPE
            # ---------------------------------------------------------
            sent_setup_costs["a_flat_bpe"].append(cost_b)
            setup_unit_counts["a_flat_bpe"] += t
            setup_unit_lengths["a_flat_bpe"].extend([n / max(1, t)] * t)

            # ---------------------------------------------------------
            # (b) Flat words
            # ---------------------------------------------------------
            sent_setup_costs["b_flat_words"].append(cost_w)
            setup_unit_counts["b_flat_words"] += n
            setup_unit_lengths["b_flat_words"].extend([1] * n)

            # ---------------------------------------------------------
            # (c) Fixed 2-word chunks
            # ---------------------------------------------------------
            k2 = (n + 1) // 2
            lens_2 = [2] * (n // 2) + ([1] if n % 2 != 0 else [])
            cost_2 = sum(l**2 for l in lens_2) + (k2 ** 2)
            sent_setup_costs["c_fixed_2word"].append(cost_2)
            setup_unit_counts["c_fixed_2word"] += k2
            setup_unit_lengths["c_fixed_2word"].extend(lens_2)

            # ---------------------------------------------------------
            # (d) Fixed 3-word chunks
            # ---------------------------------------------------------
            k3 = (n + 2) // 3
            lens_3 = [3] * (n // 3) + ([n % 3] if n % 3 != 0 else [])
            cost_3 = sum(l**2 for l in lens_3) + (k3 ** 2)
            sent_setup_costs["d_fixed_3word"].append(cost_3)
            setup_unit_counts["d_fixed_3word"] += k3
            setup_unit_lengths["d_fixed_3word"].extend(lens_3)

            # ---------------------------------------------------------
            # (e) Task 09 segments (+ single words outside)
            # ---------------------------------------------------------
            covered_e = set()
            lens_e = []
            for s_idx, e_idx in seg_spans:
                lens_e.append(e_idx - s_idx + 1)
                for i in range(s_idx, e_idx + 1):
                    covered_e.add(i)
            n_single_e = n - len(covered_e)
            lens_e.extend([1] * n_single_e)
            k_e = len(lens_e)
            cost_e = sum(l**2 for l in lens_e) + (k_e ** 2)
            sent_setup_costs["e_task09_segments"].append(cost_e)
            setup_unit_counts["e_task09_segments"] += k_e
            setup_unit_lengths["e_task09_segments"].extend(lens_e)

            # ---------------------------------------------------------
            # (f) E4 clauses
            # ---------------------------------------------------------
            cl_lens = [c["length"] for c in cl_res["clauses"]]
            k_f = len(cl_lens)
            cost_f = sum(l**2 for l in cl_lens) + (k_f ** 2)
            sent_setup_costs["f_e4_clauses"].append(cost_f)
            setup_unit_counts["f_e4_clauses"] += k_f
            setup_unit_lengths["f_e4_clauses"].extend(cl_lens)

            # ---------------------------------------------------------
            # (g) Segments inside clauses (three levels)
            # ---------------------------------------------------------
            c_num = len(cl_res["clauses"])
            cost_g = c_num ** 2
            lens_g_segments = []

            for cl in cl_res["clauses"]:
                cs, ce = cl["span"]  # 0-based
                c_toks = set(range(cs, ce + 1))
                c_covered = set()
                c_seg_lens = []

                for s_idx, e_idx in seg_spans:
                    inter = set(range(s_idx, e_idx + 1)) & c_toks
                    if inter:
                        c_seg_lens.append(len(inter))
                        c_covered.update(inter)

                uncovered = c_toks - c_covered
                c_seg_lens.extend([1] * len(uncovered))
                m_c = len(c_seg_lens)
                cost_g += (m_c ** 2) + sum(l**2 for l in c_seg_lens)
                lens_g_segments.extend(c_seg_lens)

            sent_setup_costs["g_segments_in_clauses"].append(cost_g)
            setup_unit_counts["g_segments_in_clauses"] += len(lens_g_segments)
            setup_unit_lengths["g_segments_in_clauses"].extend(lens_g_segments)

            if lines_processed % 1000 == 0:
                elapsed = time.time() - t0
                rate = total_words / max(0.1, elapsed)
                logger.info(
                    f"Processed {lines_processed} lines, {total_words:,}/{max_words:,} words "
                    f"({rate:.1f} words/s)..."
                )

            if total_words >= max_words:
                break

    elapsed_tot = time.time() - t0
    logger.info(
        f"Completed {lines_processed} lines ({total_words:,} words) in {elapsed_tot:.1f}s "
        f"({total_words/elapsed_tot:.1f} words/s)."
    )

    sum_cost_w = sum(sent_cost_word)
    sum_cost_b = sum(sent_cost_bpe)

    results_wiki: Dict[str, Any] = {
        "total_lines": lines_processed,
        "total_words": total_words,
        "total_bpe": total_bpe,
        "setups": {},
    }

    for s in setups:
        arr_s_cost = np.array(sent_setup_costs[s], dtype=np.float64)
        rel_cost_n2 = float(np.sum(arr_s_cost) / sum_cost_w)
        rel_cost_t2 = float(np.sum(arr_s_cost) / sum_cost_b)

        n_units = setup_unit_counts[s]
        units_per_100 = (n_units / total_words) * 100.0

        lens = setup_unit_lengths[s]
        mean_len = float(np.mean(lens)) if lens else 0.0
        p95_len = float(np.percentile(lens, 95)) if lens else 0.0

        results_wiki["setups"][s] = {
            "units_per_100_words": round(units_per_100, 2),
            "unit_length": {
                "mean": round(mean_len, 2),
                "p95": round(p95_len, 2),
            },
            "attention_cost": {
                "total_ops": int(np.sum(arr_s_cost)),
                "rel_cost_vs_n2": round(rel_cost_n2, 4),
                "rel_cost_vs_t2": round(rel_cost_t2, 4),
            },
        }

    return results_wiki


def find_pareto_frontier(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Find non-dominated points where objective is to minimize cost and maximize links kept.
    Point A dominates Point B if:
      Cost(A) <= Cost(B) and LinksKept(A) >= LinksKept(B)
      with at least one strict inequality.
    """
    frontier = []
    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            # p_j dominates p_i if it has lower-or-equal cost AND greater-or-equal links kept
            if (p_j["cost"] <= p_i["cost"] and p_j["links"] >= p_i["links"]) and (
                p_j["cost"] < p_i["cost"] or p_j["links"] > p_i["links"]
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p_i)

    # Sort frontier by cost ascending
    frontier.sort(key=lambda x: x["cost"])
    return frontier


def generate_pareto_plot(
    setups_summary: List[Dict[str, Any]],
    frontier_setups: List[Dict[str, Any]],
    out_path: Path,
):
    """
    Generate Pareto plot: Relative Cost vs N² (x-axis) vs Links Kept (%) (y-axis).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)

    # Palette
    colors = {
        "a_flat_bpe": "#6c757d",
        "b_flat_words": "#495057",
        "c_fixed_2word": "#e76f51",
        "d_fixed_3word": "#2a9d8f",
        "e_task09_segments": "#f4a261",
        "f_e4_clauses": "#e63946",
        "g_segments_in_clauses": "#1d3557",
    }

    labels_map = {
        "a_flat_bpe": "(a) Flat BPE",
        "b_flat_words": "(b) Flat words",
        "c_fixed_2word": "(c) 2-word chunks",
        "d_fixed_3word": "(d) 3-word chunks",
        "e_task09_segments": "(e) Task 09 segments",
        "f_e4_clauses": "(f) E4 clauses",
        "g_segments_in_clauses": "(g) 3-level (seg in cl)",
    }

    # Plot all points
    for item in setups_summary:
        key = item["key"]
        x = item["rel_cost_n2"]
        y = item["links_kept"]
        col = colors.get(key, "#333333")
        is_pareto = any(p["key"] == key for p in frontier_setups)

        marker = "D" if is_pareto else "o"
        size = 130 if is_pareto else 90

        ax.scatter(
            x, y,
            color=col,
            s=size,
            marker=marker,
            edgecolors="black" if is_pareto else "none",
            linewidths=1.5 if is_pareto else 0,
            label=f"{labels_map[key]} {'[Pareto]' if is_pareto else ''}",
            zorder=5,
        )

        # Annotate
        offset_x = 0.03 if x < 1.0 else -0.15
        offset_y = 2.0 if y < 85 else -3.5
        if key == "g_segments_in_clauses":
            offset_x = -0.12
            offset_y = 3.0
        elif key == "f_e4_clauses":
            offset_x = 0.03
            offset_y = -4.0
        elif key == "c_fixed_2word":
            offset_x = 0.03
            offset_y = 2.0
        elif key == "e_task09_segments":
            offset_x = 0.03
            offset_y = -3.5

        ax.annotate(
            f"{labels_map[key]}\n({x:.2f}× cost, {y:.1f}%)",
            (x, y),
            xytext=(x + offset_x, y + offset_y),
            fontsize=9.5,
            fontweight="bold" if is_pareto else "normal",
            color="#111111" if is_pareto else "#555555",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.7),
            zorder=6,
        )

    # Plot Pareto Frontier Line
    frontier_x = [p["cost"] for p in frontier_setups]
    frontier_y = [p["links"] for p in frontier_setups]
    ax.plot(
        frontier_x, frontier_y,
        color="#1d3557",
        linestyle="--",
        linewidth=2.0,
        alpha=0.85,
        label="Pareto Frontier (Optimal Trade-off)",
        zorder=4,
    )

    # Decorate plot
    ax.set_title("Task 10 Cost vs Grammatical Links: The Efficiency-Locality Frontier", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Relative Attention-Cost Proxy vs Flat Word Attention ($N^2$)", fontsize=11, fontweight="semibold")
    ax.set_ylabel("Dependency Links Kept Inside Unit (%) [UD PADT Dev]", fontsize=11, fontweight="semibold")

    ax.set_xlim(-0.05, 2.2)
    ax.set_ylim(-5, 105)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.axvline(1.0, color="#888888", linewidth=1.0, linestyle=":", label="Flat Word Baseline (1.0×)")

    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.tight_layout()

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved Pareto plot to {out_path}")


def main():
    logger.info("=== Starting Task 10 Step E5: Cost Model ===")

    dev_conllu_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    dev_wiki_path = PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"

    assert dev_conllu_path.exists(), f"PADT dev not found: {dev_conllu_path}"
    assert dev_wiki_path.exists(), f"dev_wiki not found: {dev_wiki_path}"
    assert BPE_PATH.exists(), f"bpe_8000 tokenizer not found: {BPE_PATH}"

    bpe = Tokenizer.from_file(str(BPE_PATH))
    segmenter = StructureSegmenter()
    splitter = ClauseSplitter()

    # 1. Evaluate PADT dev
    padt_sents = parse_ud_conllu(dev_conllu_path)
    res_padt = evaluate_padt_dev(padt_sents, bpe, segmenter, splitter)

    # 2. Evaluate dev_wiki (first 200k words)
    res_wiki = evaluate_dev_wiki_200k(dev_wiki_path, bpe, segmenter, splitter, max_words=200000)

    # 3. Load E2 decision accuracies
    e2_acc = load_e2_accuracies()

    # 4. Synthesize final summary table data
    setups_order = [
        ("a_flat_bpe", "(a) Flat BPE tokens"),
        ("b_flat_words", "(b) Flat words"),
        ("c_fixed_2word", "(c) Fixed 2-word chunks"),
        ("d_fixed_3word", "(d) Fixed 3-word chunks"),
        ("e_task09_segments", "(e) Task 09 segments (+ single words)"),
        ("f_e4_clauses", "(f) Clauses from E4"),
        ("g_segments_in_clauses", "(g) Segments inside clauses (3 levels)"),
    ]

    table_rows = []
    points_for_pareto = []

    for key, name in setups_order:
        p_info = res_padt["setups"][key]
        w_info = res_wiki["setups"][key]
        acc_info = e2_acc.get(key, {})

        g_acc = acc_info.get("setting_G", {})
        c_acc = acc_info.get("setting_C", {})

        row = {
            "key": key,
            "name": name,
            "units_per_100_padt": p_info["units_per_100_words"],
            "units_per_100_wiki": w_info["units_per_100_words"],
            "unit_len_mean_padt": p_info["unit_length"]["mean"],
            "unit_len_p95_padt": p_info["unit_length"]["p95"],
            "unit_len_mean_wiki": w_info["unit_length"]["mean"],
            "unit_len_p95_wiki": w_info["unit_length"]["p95"],
            "rel_cost_n2_padt": p_info["attention_cost"]["rel_cost_vs_n2"],
            "rel_cost_n2_padt_ci95": p_info["attention_cost"]["rel_cost_vs_n2_ci95"],
            "rel_cost_t2_padt": p_info["attention_cost"]["rel_cost_vs_t2"],
            "rel_cost_n2_wiki": w_info["attention_cost"]["rel_cost_vs_n2"],
            "rel_cost_t2_wiki": w_info["attention_cost"]["rel_cost_vs_t2"],
            "links_kept": p_info["links_kept"]["share"],
            "links_kept_ci95": p_info["links_kept"]["ci95"],
            "case_acc_g": g_acc.get("case_acc"),
            "role_acc_g": g_acc.get("role_acc"),
            "case_acc_c": c_acc.get("case_acc"),
            "role_acc_c": c_acc.get("role_acc"),
        }
        if key == "g_segments_in_clauses":
            row["links_kept_clause_level"] = p_info["links_kept"].get("clause_level_share")
            row["links_kept_clause_level_ci95"] = p_info["links_kept"].get("clause_level_ci95")

        table_rows.append(row)

        points_for_pareto.append({
            "key": key,
            "name": name,
            "cost": row["rel_cost_n2_padt"],
            "links": row["links_kept"] if key != "g_segments_in_clauses" else row["links_kept_clause_level"],
        })

    # 5. Compute Pareto Frontier
    frontier = find_pareto_frontier(points_for_pareto)
    frontier_keys = [p["key"] for p in frontier]
    frontier_names = [p["name"] for p in frontier]
    logger.info(f"Pareto Frontier setups: {frontier_names}")

    # 6. Generate Plot
    generate_pareto_plot(
        [{"key": r["key"], "rel_cost_n2": r["rel_cost_n2_padt"], "links_kept": r.get("links_kept_clause_level", r["links_kept"])} for r in table_rows],
        frontier,
        OUT_PLOT_PATH,
    )

    # 7. Construct Full Output JSON
    final_output = {
        "metadata": {
            "task": "10-E5",
            "title": "Cost Model: What Does Each Way of Cutting the Text Cost?",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "padt_dev_sents": len(padt_sents),
            "padt_dev_words": res_padt["total_words"],
            "dev_wiki_sample_words": res_wiki["total_words"],
            "bpe_tokenizer": "bpe_8000.json",
        },
        "table_summary": table_rows,
        "pareto_frontier": {
            "optimal_setups": frontier_keys,
            "optimal_setup_names": frontier_names,
            "explanation": "No other setup achieves both lower relative cost and higher links kept.",
        },
        "padt_dev_details": res_padt,
        "dev_wiki_details": res_wiki,
        "e2_accuracies": e2_acc,
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved complete results to {OUT_JSON_PATH}")

    # 8. Print Results Table to stdout
    print("\n" + "=" * 115)
    print("TASK 10 STEP E5: COST MODEL RESULTS SUMMARY TABLE")
    print("=" * 115)
    headers = [
        "Setup",
        "Units/100w (PADT/Wiki)",
        "Mean Len (PADT/Wiki)",
        "Rel Cost vs N² (PADT/Wiki)",
        "Rel Cost vs T²",
        "Links Kept (%) [PADT]",
        "Case Acc (G/C)",
        "Role Acc (G/C)",
        "Pareto?",
    ]
    print(f"{headers[0]:<36} | {headers[1]:<22} | {headers[2]:<20} | {headers[3]:<26} | {headers[4]:<15} | {headers[5]:<22} | {headers[6]:<15} | {headers[7]:<15} | {headers[8]}")
    print("-" * 185)

    for r in table_rows:
        u_str = f"{r['units_per_100_padt']:.1f} / {r['units_per_100_wiki']:.1f}"
        l_str = f"{r['unit_len_mean_padt']:.2f} / {r['unit_len_mean_wiki']:.2f}"
        c_n2_str = f"{r['rel_cost_n2_padt']:.3f} / {r['rel_cost_n2_wiki']:.3f}"
        c_t2_str = f"{r['rel_cost_t2_padt']:.3f} / {r['rel_cost_t2_wiki']:.3f}"

        lk_str = f"{r['links_kept']:.1f}%"
        if "links_kept_clause_level" in r:
            lk_str += f" (cl: {r['links_kept_clause_level']:.1f}%)"

        case_g = f"{r['case_acc_g']:.1f}%" if r['case_acc_g'] is not None else "N/A"
        case_c = f"{r['case_acc_c']:.1f}%" if r['case_acc_c'] is not None else "N/A"
        case_str = f"{case_g} / {case_c}"

        role_g = f"{r['role_acc_g']:.1f}%" if r['role_acc_g'] is not None else "N/A"
        role_c = f"{r['role_acc_c']:.1f}%" if r['role_acc_c'] is not None else "N/A"
        role_str = f"{role_g} / {role_c}"

        is_p = "★ YES" if r["key"] in frontier_keys else "No"

        print(f"{r['name']:<36} | {u_str:<22} | {l_str:<20} | {c_n2_str:<26} | {c_t2_str:<15} | {lk_str:<22} | {case_str:<15} | {role_str:<15} | {is_p}")

    print("=" * 115)
    print(f"Pareto Frontier (non-dominated setups): {', '.join(frontier_names)}")
    print("=" * 115 + "\n")


if __name__ == "__main__":
    main()
