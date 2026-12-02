"""
Task 10 Step E2: Decision Layers — How Much Context Does Each Decision Need?

Trains multinomial logistic regression (scikit-learn, L2) to evaluate:
  - 2 Targets: Case (nom, acc, gen, none) and Role (12 Arabic roles from UD)
  - 7 Feature Sets: W1, W2, W3, W5, SEG, CL, RULES
  - 2 Settings:
      (G) Gold UD features (Case strictly removed; for role target, deprel strictly removed)
      (C) CAMeL morphological features on surface text aligned to UD
  - Trained on UD Arabic-PADT train (6,075 sents)
  - Evaluated on UD Arabic-PADT dev (909 sents)
  - 95% bootstrap confidence intervals over sentences (1,000 resamples, seed 7)
  - Per-role accuracy breakdown for the best feature set
  - Stopping criterion: after which unit size does accuracy stop improving by > 1.0 point?

Output:
  - projects/arabic-lm/results/structure_search/e2_decision_layers.json
"""

import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.clauses import ClauseSplitter
from structure.eval_s3_ud import UPOS_MAP, get_surface_tokens_alignment, parse_ud_conllu
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.ud_roles import ROLE_LABELS, extract_token_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_e2_decision_layers")

RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SET_NAMES = ["W1", "W2", "W3", "W5", "SEG", "CL", "RULES"]


def compute_sentence_bootstrap_accuracy_ci(
    sentence_accs: List[float],
    sentence_weights: List[int],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval over sentences for weighted accuracy."""
    n = len(sentence_accs)
    if n == 0 or sum(sentence_weights) == 0:
        return 0.0, 0.0

    acc_arr = np.array(sentence_accs, dtype=np.float64)
    w_arr = np.array(sentence_weights, dtype=np.float64)

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(n_bootstrap, n))

    sample_weights = w_arr[boot_indices]
    sample_correct = (acc_arr * w_arr)[boot_indices].sum(axis=1)
    sample_totals = sample_weights.sum(axis=1)

    boot_accs = np.where(sample_totals > 0, sample_correct / sample_totals, 0.0)
    low = np.percentile(boot_accs, 2.5)
    high = np.percentile(boot_accs, 97.5)
    return round(float(low), 4), round(float(high), 4)


def extract_base_word_features(word_item: Dict[str, Any]) -> Dict[str, Any]:
    """Extract W1 features for a single word."""
    a = word_item["analyses"][0] if word_item.get("analyses") else {}
    surf = word_item.get("surface", "").strip()
    pos = a.get("pos", "unk")
    stt = a.get("stt", "na")
    gen = a.get("gen", "na")
    num = a.get("num", "na")
    prc0 = a.get("prc0", "0")
    prc1 = a.get("prc1", "0")
    enc0 = a.get("enc0", "0")
    has_al = prc0 == "Al_det" or surf.startswith("ال") or surf.startswith("لل")
    has_tanwin_possible = (stt == "indef") and (pos in ("noun", "adj")) and (enc0 == "0")

    return {
        "pos": pos,
        "stt": stt,
        "gen": gen,
        "num": num,
        "has_al": has_al,
        "has_tanwin_possible": has_tanwin_possible,
        "prc0": prc0,
        "prc1": prc1,
        "enc0": enc0,
    }


def build_sentence_feature_layers(
    words_data: List[Dict[str, Any]],
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
) -> List[Dict[str, Dict[str, Any]]]:
    """
    Build all 6 classifier feature sets (W1, W2, W3, W5, SEG, CL) for each word in a sentence.
    Returns list of dicts: one per word, mapping feature set name -> feature dict.
    """
    n = len(words_data)
    w1_list = [extract_base_word_features(w) for w in words_data]

    # Task 09 segmenter
    seg_res = segmenter.segment_sentence(words_data)
    segments = seg_res.get("segments", [])

    # Map word index to segment info
    word_to_seg = {}
    for seg in segments:
        s_i, e_i = seg["span"]
        s_type = seg["type"]
        tool_word = words_data[s_i].get("surface", "none")
        for idx in range(s_i, e_i + 1):
            word_to_seg[idx] = {
                "seg_type": s_type,
                "seg_pos": idx - s_i,
                "seg_tool": tool_word,
            }

    # Clause splitter
    cl_res = splitter.split_sentences_into_clauses(words_data)
    clauses = cl_res.get("clauses", [])

    # Map word index to clause info
    word_to_cl = {}
    for cl in clauses:
        s_i, e_i = cl["span"]
        c_words = words_data[s_i : e_i + 1]

        # First word in clause
        first_a = c_words[0]["analyses"][0] if c_words[0].get("analyses") else {}
        first_pos = first_a.get("pos", "unk")
        first_surf = c_words[0].get("surface", "none")
        first_prc1 = first_a.get("prc1", "0")
        connector = first_surf if first_pos in ("conj", "sconj") or first_prc1 in ("wa_conj", "fa_conj") else "none"

        # Find verbs in clause
        verb_indices = [
            idx for idx in range(s_i, e_i + 1)
            if words_data[idx]["analyses"] and words_data[idx]["analyses"][0].get("pos") == "verb"
        ]

        for idx in range(s_i, e_i + 1):
            earlier_verbs = [v for v in verb_indices if v < idx]
            has_verb_earlier = len(earlier_verbs) > 0
            dist_to_verb = (idx - earlier_verbs[-1]) if has_verb_earlier else -1
            verb_gen = "none"
            verb_num = "none"
            if has_verb_earlier:
                v_a = words_data[earlier_verbs[-1]]["analyses"][0]
                verb_gen = v_a.get("gen", "na")
                verb_num = v_a.get("num", "na")

            word_to_cl[idx] = {
                "has_verb_earlier": has_verb_earlier,
                "dist_to_verb": dist_to_verb,
                "verb_gen": verb_gen,
                "verb_num": verb_num,
                "cl_first_pos": first_pos,
                "cl_connector": connector,
            }

    word_feature_layers = []

    for i in range(n):
        # 1. W1
        w1 = dict(w1_list[i])

        # 2. W2: W1 + w-1
        w2 = dict(w1)
        if i > 0:
            for k, v in w1_list[i - 1].items():
                w2[f"prev_{k}"] = v
        else:
            w2["prev_START"] = True

        # 3. W3: W2 + w+1
        w3 = dict(w2)
        if i < n - 1:
            for k, v in w1_list[i + 1].items():
                w3[f"next_{k}"] = v
        else:
            w3["next_END"] = True

        # 4. W5: W3 + w-2 + w+2
        w5 = dict(w3)
        if i >= 2:
            for k, v in w1_list[i - 2].items():
                w5[f"prev2_{k}"] = v
        else:
            w5["prev2_START"] = True

        if i < n - 2:
            for k, v in w1_list[i + 2].items():
                w5[f"next2_{k}"] = v
        else:
            w5["next2_END"] = True

        # 5. SEG: W3 + segment features
        seg_dict = dict(w3)
        s_info = word_to_seg.get(i, {"seg_type": "none", "seg_pos": -1, "seg_tool": "none"})
        seg_dict["seg_type"] = s_info["seg_type"]
        seg_dict["seg_pos"] = s_info["seg_pos"]
        seg_dict["seg_tool"] = s_info["seg_tool"]

        # 6. CL: SEG + clause features
        cl_dict = dict(seg_dict)
        c_info = word_to_cl.get(i, {
            "has_verb_earlier": False, "dist_to_verb": -1, "verb_gen": "none",
            "verb_num": "none", "cl_first_pos": "none", "cl_connector": "none"
        })
        for k, v in c_info.items():
            cl_dict[k] = v

        word_feature_layers.append({
            "W1": w1,
            "W2": w2,
            "W3": w3,
            "W5": w5,
            "SEG": seg_dict,
            "CL": cl_dict,
        })

    return word_feature_layers


def prepare_setting_g_dataset(
    sentences: List[Dict[str, Any]],
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
) -> Tuple[List[Dict[str, Dict[str, Any]]], List[str], List[str], List[int], List[Optional[str]]]:
    """
    Prepare Setting G dataset:
      - X_layers: per-word layers dict (W1..CL)
      - y_case: gold case targets (nom, acc, gen, none)
      - y_role: gold role targets (12 roles)
      - sent_indices: mapping each word to sentence index
      - rules_case: case decided by Task 09 rules (or None)
    """
    X_layers: List[Dict[str, Dict[str, Any]]] = []
    y_case: List[str] = []
    y_role: List[str] = []
    sent_indices: List[int] = []
    rules_case: List[Optional[str]] = []

    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        roles_dict = extract_token_roles(sent)

        # Build clean input without Case
        words_data = []
        for t in tokens:
            form = t["form"]
            upos = t["upos"]
            feats = t["feats"]
            words_data.append({
                "surface": form,
                "analyses": [{
                    "pos": UPOS_MAP.get(upos, "unk"),
                    "prc0": "Al_det" if (feats.get("Definite") == "Def" and (form.startswith("ال") or form.startswith("لل"))) else "0",
                    "prc1": "0", "prc2": "0", "prc3": "0", "enc0": "0",
                    "stt": "def" if feats.get("Definite") == "Def" else ("cons" if feats.get("Definite") == "Cons" else ("indef" if feats.get("Definite") == "Ind" else "na")),
                    "gen": "m" if feats.get("Gender") == "Masc" else ("f" if feats.get("Gender") == "Fem" else "na"),
                    "num": "s" if feats.get("Number") == "Sing" else ("d" if feats.get("Number") == "Dual" else ("p" if feats.get("Number") == "Plur" else "na")),
                    "diptote": False,
                    "lex": t["lemma"],
                    "score": 1.0,
                }],
            })

        # Run Task 09 rules
        seg_res = segmenter.segment_sentence(words_data)
        word_records = seg_res["words"]

        # Feature layers
        feat_layers = build_sentence_feature_layers(words_data, segmenter, splitter)

        for i, t in enumerate(tokens):
            c_target = t["feats"].get("Case", "none").lower()
            r_target = roles_dict[t["id"]]["role"]
            r_decided = word_records[i].get("decided_case")

            X_layers.append(feat_layers[i])
            y_case.append(c_target)
            y_role.append(r_target)
            sent_indices.append(s_idx)
            rules_case.append(r_decided)

    return X_layers, y_case, y_role, sent_indices, rules_case


def prepare_setting_c_dataset(
    sentences: List[Dict[str, Any]],
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
) -> Tuple[List[Dict[str, Dict[str, Any]]], List[str], List[str], List[int], List[Optional[str]]]:
    """
    Prepare Setting C dataset:
      - Raw surface text analyzed by CAMeL, aligned to UD tokens.
    """
    X_layers: List[Dict[str, Dict[str, Any]]] = []
    y_case: List[str] = []
    y_role: List[str] = []
    sent_indices: List[int] = []
    rules_case: List[Optional[str]] = []

    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        tok_map = {t["id"]: t for t in tokens}
        roles_dict = extract_token_roles(sent)

        align = get_surface_tokens_alignment(sent)
        surf_words = [f for f, _ in align]

        analyzed_data = analyze_words(surf_words, top_k=4)
        seg_res = segmenter.segment_sentence(analyzed_data)
        word_records = seg_res["words"]

        feat_layers = build_sentence_feature_layers(analyzed_data, segmenter, splitter)

        # Align each surface word to its corresponding syntactic tokens
        for surf_idx, (form, tok_ids) in enumerate(align):
            f_dict = feat_layers[surf_idx]
            r_decided = word_records[surf_idx].get("decided_case")

            for tid in tok_ids:
                t = tok_map[tid]
                c_target = t["feats"].get("Case", "none").lower()
                r_target = roles_dict[tid]["role"]

                X_layers.append(f_dict)
                y_case.append(c_target)
                y_role.append(r_target)
                sent_indices.append(s_idx)
                rules_case.append(r_decided)

    return X_layers, y_case, y_role, sent_indices, rules_case


def evaluate_feature_set(
    train_feats: List[Dict[str, Any]],
    train_y: List[str],
    dev_feats: List[Dict[str, Any]],
    dev_y: List[str],
    dev_sent_indices: List[int],
    n_dev_sents: int,
) -> Dict[str, Any]:
    """Train logistic regression on train, evaluate on dev, and compute sentence bootstrap CI."""
    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(train_feats)
    X_dev = vec.transform(dev_feats)

    clf = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=150,
        random_state=7,
    )
    clf.fit(X_train, train_y)
    preds = clf.predict(X_dev)

    # Per-sentence accuracy
    correct_arr = (preds == np.array(dev_y)).astype(int)
    overall_acc = float(np.mean(correct_arr))

    sent_weights = [0] * n_dev_sents
    sent_correct = [0] * n_dev_sents
    for idx, s_i in enumerate(dev_sent_indices):
        sent_weights[s_i] += 1
        sent_correct[s_i] += correct_arr[idx]

    sent_accs = [
        (sent_correct[s_i] / sent_weights[s_i]) if sent_weights[s_i] > 0 else 0.0
        for s_i in range(n_dev_sents)
    ]

    ci_low, ci_high = compute_sentence_bootstrap_accuracy_ci(sent_accs, sent_weights, n_bootstrap=1000, seed=7)

    return {
        "accuracy": round(overall_acc * 100.0, 2),
        "ci95": [round(ci_low * 100.0, 2), round(ci_high * 100.0, 2)],
        "n_features": X_train.shape[1],
        "preds": preds.tolist(),
    }


def evaluate_rules_baseline(
    dev_y_case: List[str],
    dev_rules_case: List[Optional[str]],
    dev_sent_indices: List[int],
    n_dev_sents: int,
) -> Dict[str, Any]:
    """Compute Task 09 rules accuracy and coverage on dev."""
    decided_mask = [r is not None for r in dev_rules_case]
    n_decided = sum(decided_mask)
    n_total = len(dev_y_case)

    # Accuracy on decided words
    correct_decided = [
        1 if (dev_rules_case[i] is not None and dev_rules_case[i] == dev_y_case[i]) else 0
        for i in range(n_total)
    ]

    acc_on_decided = (sum(correct_decided) / n_decided) if n_decided > 0 else 0.0
    coverage = n_decided / n_total

    # Sentence bootstrap
    sent_weights = [0] * n_dev_sents
    sent_correct = [0] * n_dev_sents
    for i, s_i in enumerate(dev_sent_indices):
        if decided_mask[i]:
            sent_weights[s_i] += 1
            sent_correct[s_i] += correct_decided[i]

    sent_accs = [
        (sent_correct[s_i] / sent_weights[s_i]) if sent_weights[s_i] > 0 else 0.0
        for s_i in range(n_dev_sents)
    ]
    ci_low, ci_high = compute_sentence_bootstrap_accuracy_ci(sent_accs, sent_weights, n_bootstrap=1000, seed=7)

    return {
        "accuracy_on_decided": round(acc_on_decided * 100.0, 2),
        "ci95": [round(ci_low * 100.0, 2), round(ci_high * 100.0, 2)],
        "coverage": round(coverage * 100.0, 2),
        "total_decided": n_decided,
        "total_words": n_total,
    }


def run_e2_decision_layers():
    logger.info("=== Task 10 Step E2: Decision Layers Evaluation ===")

    train_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
    dev_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"

    assert train_path.exists(), f"Train file not found: {train_path}"
    assert dev_path.exists(), f"Dev file not found: {dev_path}"

    train_sents = parse_ud_conllu(train_path)
    dev_sents = parse_ud_conllu(dev_path)

    segmenter = StructureSegmenter()
    splitter = ClauseSplitter()

    # 1. Prepare Datasets
    logger.info("Preparing Setting G (Gold features)...")
    t0 = time.time()
    g_train_X, g_train_y_c, g_train_y_r, _, _ = prepare_setting_g_dataset(train_sents, segmenter, splitter)
    g_dev_X, g_dev_y_c, g_dev_y_r, g_dev_sent_idx, g_dev_rules_c = prepare_setting_g_dataset(dev_sents, segmenter, splitter)
    logger.info(f"Setting G prepared in {time.time() - t0:.2f}s ({len(g_train_y_c)} train words, {len(g_dev_y_c)} dev words).")

    logger.info("Preparing Setting C (CAMeL features)...")
    t0 = time.time()
    c_train_X, c_train_y_c, c_train_y_r, _, _ = prepare_setting_c_dataset(train_sents, segmenter, splitter)
    c_dev_X, c_dev_y_c, c_dev_y_r, c_dev_sent_idx, c_dev_rules_c = prepare_setting_c_dataset(dev_sents, segmenter, splitter)
    logger.info(f"Setting C prepared in {time.time() - t0:.2f}s.")

    results_table: Dict[str, Dict[str, Dict[str, Any]]] = {
        "Setting_G": {"case": {}, "role": {}},
        "Setting_C": {"case": {}, "role": {}},
    }

    n_dev_sents = len(dev_sents)

    # 2. Evaluate Setting G
    logger.info("--- Evaluating Setting G Classifiers ---")
    classifier_sets = ["W1", "W2", "W3", "W5", "SEG", "CL"]

    best_role_preds_g = None
    best_role_fset_g = None
    best_role_acc_g = 0.0

    for fset in classifier_sets:
        t0 = time.time()
        # Case target
        train_f = [row[fset] for row in g_train_X]
        dev_f = [row[fset] for row in g_dev_X]

        res_case = evaluate_feature_set(train_f, g_train_y_c, dev_f, g_dev_y_c, g_dev_sent_idx, n_dev_sents)
        results_table["Setting_G"]["case"][fset] = res_case

        # Role target
        res_role = evaluate_feature_set(train_f, g_train_y_r, dev_f, g_dev_y_r, g_dev_sent_idx, n_dev_sents)
        results_table["Setting_G"]["role"][fset] = res_role

        if res_role["accuracy"] > best_role_acc_g:
            best_role_acc_g = res_role["accuracy"]
            best_role_fset_g = fset
            best_role_preds_g = res_role["preds"]

        elapsed = time.time() - t0
        logger.info(f"Setting G [{fset}]: Case = {res_case['accuracy']:.2f}%, Role = {res_role['accuracy']:.2f}% ({elapsed:.2f}s)")

    # Setting G Rules baseline
    rules_g = evaluate_rules_baseline(g_dev_y_c, g_dev_rules_c, g_dev_sent_idx, n_dev_sents)
    results_table["Setting_G"]["case"]["RULES"] = rules_g
    results_table["Setting_G"]["role"]["RULES"] = None

    # 3. Evaluate Setting C
    logger.info("--- Evaluating Setting C Classifiers ---")
    for fset in classifier_sets:
        t0 = time.time()
        train_f = [row[fset] for row in c_train_X]
        dev_f = [row[fset] for row in c_dev_X]

        res_case = evaluate_feature_set(train_f, c_train_y_c, dev_f, c_dev_y_c, c_dev_sent_idx, n_dev_sents)
        results_table["Setting_C"]["case"][fset] = res_case

        res_role = evaluate_feature_set(train_f, c_train_y_r, dev_f, c_dev_y_r, c_dev_sent_idx, n_dev_sents)
        results_table["Setting_C"]["role"][fset] = res_role

        elapsed = time.time() - t0
        logger.info(f"Setting C [{fset}]: Case = {res_case['accuracy']:.2f}%, Role = {res_role['accuracy']:.2f}% ({elapsed:.2f}s)")

    rules_c = evaluate_rules_baseline(c_dev_y_c, c_dev_rules_c, c_dev_sent_idx, n_dev_sents)
    results_table["Setting_C"]["case"]["RULES"] = rules_c
    results_table["Setting_C"]["role"]["RULES"] = None

    # 4. Per-role breakdown for the best feature set in Setting G
    logger.info(f"Computing per-role breakdown for best set: {best_role_fset_g} (Acc = {best_role_acc_g:.2f}%)...")
    per_role_stats = {}
    preds_arr = np.array(best_role_preds_g)
    gold_arr = np.array(g_dev_y_r)

    for r in ROLE_LABELS:
        mask = (gold_arr == r)
        count = int(np.sum(mask))
        if count > 0:
            correct = int(np.sum(preds_arr[mask] == r))
            acc = round(correct / count * 100.0, 2)
        else:
            acc = 0.0
        per_role_stats[r] = {
            "count": count,
            "accuracy": acc,
        }

    # 5. Determine stopping threshold
    # "after which unit size does accuracy stop improving by more than 1 point?"
    def find_stop_point(accs: List[Tuple[str, float]]) -> str:
        for i in range(1, len(accs)):
            diff = accs[i][1] - accs[i - 1][1]
            if diff <= 1.0:
                return f"{accs[i-1][0]} (gains +{diff:.2f} pp to {accs[i][0]} <= 1.0 pp)"
        return accs[-1][0]

    case_g_accs = [(f, results_table["Setting_G"]["case"][f]["accuracy"]) for f in classifier_sets]
    role_g_accs = [(f, results_table["Setting_G"]["role"][f]["accuracy"]) for f in classifier_sets]
    stop_case_g = find_stop_point(case_g_accs)
    stop_role_g = find_stop_point(role_g_accs)

    payload = {
        "metadata": {
            "task": "10-E2",
            "title": "Decision Layers Context Sensitivity",
            "date": "2026-11-13",
            "train_words": len(g_train_y_c),
            "dev_words": len(g_dev_y_c),
            "dev_sentences": n_dev_sents,
            "test_split_touched": False,
            "bootstrap_resamples": 1000,
            "bootstrap_seed": 7,
        },
        "results": results_table,
        "per_role_accuracy_best_G": {
            "best_feature_set": best_role_fset_g,
            "overall_accuracy": best_role_acc_g,
            "roles": per_role_stats,
        },
        "stopping_thresholds": {
            "case_setting_G": stop_case_g,
            "role_setting_G": stop_role_g,
        },
    }

    out_json = RESULTS_DIR / "e2_decision_layers.json"
    with open(out_json, "w", encoding="utf-8") as f:
        # strip preds arrays to keep JSON clean
        for s in ["Setting_G", "Setting_C"]:
            for t in ["case", "role"]:
                for fset in classifier_sets:
                    if "preds" in payload["results"][s][t][fset]:
                        del payload["results"][s][t][fset]["preds"]
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to {out_json} ({out_json.stat().st_size} bytes).")

    # Print summary table
    print("\n" + "=" * 95)
    print("E2 DECISION LAYERS: CONTEXT SENSITIVITY (UD Arabic-PADT Dev: 28,898 words)")
    print("=" * 95)
    print(f"{'Feature Set':<12} | {'Setting G: Case Acc':>22} | {'Setting G: Role Acc':>22} | {'Setting C: Case Acc':>22} | {'Setting C: Role Acc':>22}")
    print("-" * 95)

    for fset in classifier_sets:
        gc = results_table["Setting_G"]["case"][fset]
        gr = results_table["Setting_G"]["role"][fset]
        cc = results_table["Setting_C"]["case"][fset]
        cr = results_table["Setting_C"]["role"][fset]

        gc_str = f"{gc['accuracy']:.2f}% [{gc['ci95'][0]:.1f}, {gc['ci95'][1]:.1f}]"
        gr_str = f"{gr['accuracy']:.2f}% [{gr['ci95'][0]:.1f}, {gr['ci95'][1]:.1f}]"
        cc_str = f"{cc['accuracy']:.2f}% [{cc['ci95'][0]:.1f}, {cc['ci95'][1]:.1f}]"
        cr_str = f"{cr['accuracy']:.2f}% [{cr['ci95'][0]:.1f}, {cr['ci95'][1]:.1f}]"

        print(f"{fset:<12} | {gc_str:>22} | {gr_str:>22} | {cc_str:>22} | {cr_str:>22}")

    print("-" * 95)
    r_g = results_table["Setting_G"]["case"]["RULES"]
    r_c = results_table["Setting_C"]["case"]["RULES"]
    print(f"{'RULES':<12} | {r_g['accuracy_on_decided']:.2f}% ({r_g['coverage']:.1f}% cov) | {'[Task 09 Rules]':>22} | {r_c['accuracy_on_decided']:.2f}% ({r_c['coverage']:.1f}% cov) | {'[Task 09 Rules]':>22}")
    print("=" * 95)

    print(f"\nPer-Role Accuracy for Best Feature Set ({best_role_fset_g}, Overall Acc = {best_role_acc_g:.2f}%):")
    for r, st in per_role_stats.items():
        print(f"  - {r:<15}: {st['accuracy']:6.2f}% ({st['count']} words)")

    print(f"\nStopping Lines:")
    print(f"  - Case Accuracy: Stops improving by > 1.0 point after {stop_case_g}.")
    print(f"  - Role Accuracy: Stops improving by > 1.0 point after {stop_role_g}.")


if __name__ == "__main__":
    run_e2_decision_layers()
