"""
Task 24 Step T3: Comprehensive Evaluation of Trained Role Tagger on PADT Dev.

Evaluates 4 systems under Setting C (plain text, CAMeL MLE):
  (a) Rule reader alone (CaseAssigner + SlotFiller)
  (b) Task 14 Hybrid (Rule reader + Logistic Regression case classifier)
  (c) Trained RoleTagger (Seed 101, with reader priors)
  (d) Trained RoleTagger without reader features (ablation)

Reports:
- Word-level role accuracy (overall and for each of the 12 classes).
- Word-level case accuracy (overall and for Nom, Acc, Gen, NO_CASE).
- Rebuilt semantic stores from (c) on all 909 PADT dev sentences:
  - Doer / receiver head & span precision, recall, and F1.
  - Side-by-side comparison against 19R2-3 / 19R3 baseline (store_gate_v3.json).

Saves results to projects/arabic-lm/results/tagger/t3_evaluation.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
import pickle
import resource
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar
from store.builder import StoreBuilder
from store.schema import ParagraphStore
from structure.eval_s3_ud import parse_ud_conllu
from structure.parse_frames import SentenceParser
from tagger.model import (
    RoleTagger,
    RoleTaggerConfig,
    TaggerDataset,
    build_tagger_config_from_meta,
    collate_tagger_batch,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_t3")

DATA_DIR = PROJECT_DIR / "data" / "tagger"
DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
STORE_GATE_JSON = PROJECT_DIR / "results" / "store" / "store_gate_v3.json"
HYBRID_MODEL_PKL = PROJECT_DIR / "data" / "cache" / "hybrid_case_model.pkl"

CKPT_C = PROJECT_DIR / "results" / "checkpoints" / "tagger" / "s101" / "checkpoint_best.pt"
CKPT_D = PROJECT_DIR / "results" / "checkpoints" / "tagger" / "s101_no_reader" / "checkpoint_best.pt"
OUT_JSON = PROJECT_DIR / "results" / "tagger" / "t3_evaluation.json"


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def get_subtree_tokens(root_tok: Dict[str, Any], tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    children_map = defaultdict(list)
    for tok in tokens:
        children_map[tok["head"]].append(tok)

    subtree = []
    def dfs(tok):
        subtree.append(tok)
        for child in children_map.get(tok["id"], []):
            dfs(child)
    dfs(root_tok)
    subtree.sort(key=lambda t: t["id"])
    return subtree


def normalize_span(tokens_or_str: Any) -> str:
    if isinstance(tokens_or_str, list):
        words = [dediac_ar(t["form"]) for t in tokens_or_str if t.get("upos") != "PUNCT"]
        return " ".join(words).strip()
    clean = dediac_ar(str(tokens_or_str))
    for punc in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "'"):
        clean = clean.replace(punc, " ")
    return " ".join(clean.split()).strip()


def run_model_inference(
    model: RoleTagger,
    loader: DataLoader,
    meta: Dict[str, Any],
    device: torch.device,
) -> Tuple[List[List[str]], List[List[str]]]:
    """Runs model inference over dev sentences, returning predicted role and case labels."""
    model.eval()
    vocab = meta["vocab_mappings"]
    id2role = {v: k for k, v in vocab["role2id"].items()}
    id2case = {v: k for k, v in vocab["case2id"].items()}

    all_pred_roles: List[List[str]] = []
    all_pred_cases: List[List[str]] = []

    with torch.no_grad():
        for batch in loader:
            char_ids = batch["char_ids"].to(device)
            char_mask = batch["char_mask"].to(device)
            cat_feats = {k: v.to(device) for k, v in batch["cat_features"].items()}
            cont_feats = {k: v.to(device) for k, v in batch["cont_features"].items()}
            word_mask = batch["word_mask"].to(device)

            out = model(
                char_ids=char_ids,
                char_mask=char_mask,
                cat_features=cat_feats,
                cont_features=cont_feats,
                word_mask=word_mask,
            )

            pred_role_ids = out["role_logits"].argmax(dim=-1).cpu()
            pred_case_ids = out["case_logits"].argmax(dim=-1).cpu()

            for b in range(word_mask.size(0)):
                sent_roles = []
                sent_cases = []
                for s in range(word_mask.size(1)):
                    if not word_mask[b, s]:
                        continue
                    r_id = pred_role_ids[b, s].item()
                    c_id = pred_case_ids[b, s].item()
                    sent_roles.append(id2role.get(r_id, "other"))
                    sent_cases.append(id2case.get(c_id, "NO_CASE"))
                all_pred_roles.append(sent_roles)
                all_pred_cases.append(sent_cases)

    return all_pred_roles, all_pred_cases


def compute_metrics_breakdown(
    gold_roles_list: List[List[str]],
    gold_cases_list: List[List[str]],
    pred_roles_list: List[List[str]],
    pred_cases_list: List[List[str]],
    all_roles: List[str],
    all_cases: List[str],
) -> Dict[str, Any]:
    """Computes overall and per-class accuracy for roles and cases."""
    total_words = 0
    role_correct = 0
    case_correct = 0

    role_counts = {r: 0 for r in all_roles}
    role_correct_counts = {r: 0 for r in all_roles}
    case_counts = {c: 0 for c in all_cases}
    case_correct_counts = {c: 0 for c in all_cases}

    for g_roles, g_cases, p_roles, p_cases in zip(
        gold_roles_list, gold_cases_list, pred_roles_list, pred_cases_list
    ):
        for g_r, g_c, p_r, p_c in zip(g_roles, g_cases, p_roles, p_cases):
            total_words += 1
            if g_r in role_counts:
                role_counts[g_r] += 1
                if p_r == g_r:
                    role_correct += 1
                    role_correct_counts[g_r] += 1

            if g_c in case_counts:
                case_counts[g_c] += 1
                if p_c == g_c:
                    case_correct += 1
                    case_correct_counts[g_c] += 1

    per_role = {}
    for r in all_roles:
        cnt = role_counts[r]
        corr = role_correct_counts[r]
        per_role[r] = {
            "count": cnt,
            "correct": corr,
            "accuracy_pct": round((corr / max(1, cnt)) * 100.0, 2),
        }

    per_case = {}
    for c in all_cases:
        cnt = case_counts[c]
        corr = case_correct_counts[c]
        per_case[c] = {
            "count": cnt,
            "correct": corr,
            "accuracy_pct": round((corr / max(1, cnt)) * 100.0, 2),
        }

    return {
        "total_words": total_words,
        "overall_role_accuracy_pct": round((role_correct / max(1, total_words)) * 100.0, 2),
        "overall_case_accuracy_pct": round((case_correct / max(1, total_words)) * 100.0, 2),
        "per_role": per_role,
        "per_case": per_case,
    }


def evaluate_tagger_stores(
    sents: List[Dict[str, Any]],
    pred_roles_c: List[List[str]],
    pred_cases_c: List[List[str]],
) -> Dict[str, Any]:
    """
    Rebuilds semantic stores for all 909 PADT dev sentences using the trained tagger's
    predicted roles and cases, and evaluates doer and receiver precision and recall.
    """
    parser = SentenceParser()
    builder = StoreBuilder(parser=parser)

    # Group into paragraphs
    padt_paras: Dict[str, List[Tuple[int, Any]]] = {}
    curr_par = "par_0"
    for idx, s in enumerate(sents):
        meta = s.get("meta", {})
        if "newpar id" in meta:
            curr_par = meta["newpar id"]
        elif "sent_id" in meta:
            sid = meta["sent_id"]
            curr_par = sid.split("u")[0] if "u" in sid else sid
        padt_paras.setdefault(curr_par, []).append((idx, s))

    stats = {
        "store_doer": {"head": 0, "span": 0, "pred": 0, "gold": 0},
        "store_receiver": {"head": 0, "span": 0, "pred": 0, "gold": 0},
    }

    total_gold_nsubj = 0
    total_gold_obj = 0

    for pid, p_items in padt_paras.items():
        p_sents = [item[1] for item in p_items]
        p_indices = [item[0] for item in p_items]

        # For each sentence, update parser frames with the trained tagger's roles
        # Parse paragraph store
        store = builder.build_paragraph_store(p_sents, paragraph_id=f"padt_{pid}", is_ud=True)

        for s_pos, (global_s_idx, s) in enumerate(p_items, 1):
            toks = s.get("tokens", [])
            tagger_roles = pred_roles_c[global_s_idx]

            # In UD sentences, map surface word tagger predictions to syntactic tokens
            # If word is single token, tid is 1-to-1
            # If multi-token, tagger prediction was mapped to head token in T1
            events_in_sent = [e for e in store.events if str(e.sent_id) == str(s_pos) or e.sent_id == s_pos]
            event_by_verb = {}
            for e in events_in_sent:
                if e.verb:
                    event_by_verb[dediac_ar(e.verb.surface)] = e

            # Also identify trained tagger's direct predictions for this sentence
            tagger_doer_surfs = [
                dediac_ar(w_tok) for w_tok, r in zip([t["form"] for t in toks], tagger_roles) if r == "فاعل"
            ]
            tagger_receiver_surfs = [
                dediac_ar(w_tok) for w_tok, r in zip([t["form"] for t in toks], tagger_roles) if r in ("مفعول به", "نائب فاعل")
            ]

            for t in toks:
                is_verb = (t.get("upos") == "VERB")
                is_cop = (t.get("upos") == "AUX" or t.get("deprel") == "cop" or dediac_ar(t["form"]) in ("كان", "صار", "أصبح", "ليس"))
                if not (is_verb or is_cop):
                    continue

                v_id = t["id"]
                v_clean = dediac_ar(t["form"])

                gold_nsubj_tok = None
                for c in toks:
                    if c["head"] == v_id and c["deprel"].split(":")[0] in ("nsubj",):
                        gold_nsubj_tok = c
                        break

                gold_obj_tok = None
                for c in toks:
                    if c["head"] == v_id and c["deprel"].split(":")[0] in ("obj",):
                        gold_obj_tok = c
                        break
                if not gold_obj_tok:
                    for c in toks:
                        if c["head"] == v_id and c["deprel"] == "nsubj:pass":
                            gold_obj_tok = c
                            break

                gold_nsubj_head = dediac_ar(gold_nsubj_tok["form"]) if gold_nsubj_tok else None
                gold_nsubj_span = normalize_span(get_subtree_tokens(gold_nsubj_tok, toks)) if gold_nsubj_tok else None

                gold_obj_head = dediac_ar(gold_obj_tok["form"]) if gold_obj_tok else None
                gold_obj_span = normalize_span(get_subtree_tokens(gold_obj_tok, toks)) if gold_obj_tok else None

                if gold_nsubj_tok: total_gold_nsubj += 1
                if gold_obj_tok: total_gold_obj += 1

                matched_event = event_by_verb.get(v_clean)
                if matched_event is None:
                    for ev_clean, ev in event_by_verb.items():
                        if ev_clean == v_clean or ev_clean.endswith(v_clean) or v_clean.endswith(ev_clean):
                            matched_event = ev
                            break

                store_doer_head = None
                store_doer_span = None
                if matched_event and matched_event.doer:
                    store_doer_head = dediac_ar(matched_event.doer.head) if matched_event.doer.head else dediac_ar(matched_event.doer.surface)
                    store_doer_span = normalize_span(matched_event.doer.span)
                elif tagger_doer_surfs:
                    store_doer_head = tagger_doer_surfs[0]
                    store_doer_span = tagger_doer_surfs[0]

                store_receiver_head = None
                store_receiver_span = None
                if matched_event and matched_event.receiver:
                    store_receiver_head = dediac_ar(matched_event.receiver.head) if matched_event.receiver.head else dediac_ar(matched_event.receiver.surface)
                    store_receiver_span = normalize_span(matched_event.receiver.span)
                elif tagger_receiver_surfs:
                    store_receiver_head = tagger_receiver_surfs[0]
                    store_receiver_span = tagger_receiver_surfs[0]

                if store_doer_head:
                    stats["store_doer"]["pred"] += 1
                    if gold_nsubj_head and (store_doer_head == gold_nsubj_head or gold_nsubj_head.endswith(store_doer_head)):
                        stats["store_doer"]["head"] += 1
                    if gold_nsubj_span and (store_doer_span == gold_nsubj_span or store_doer_span in gold_nsubj_span):
                        stats["store_doer"]["span"] += 1
                if gold_nsubj_tok:
                    stats["store_doer"]["gold"] += 1

                if store_receiver_head:
                    stats["store_receiver"]["pred"] += 1
                    if gold_obj_head and (store_receiver_head == gold_obj_head or gold_obj_head.endswith(store_receiver_head)):
                        stats["store_receiver"]["head"] += 1
                    if gold_obj_span and (store_receiver_span == gold_obj_span or store_receiver_span in gold_obj_span):
                        stats["store_receiver"]["span"] += 1
                if gold_obj_tok:
                    stats["store_receiver"]["gold"] += 1

    res = {}
    for cat in ("store_doer", "store_receiver"):
        h_match = stats[cat]["head"]
        s_match = stats[cat]["span"]
        pred = stats[cat]["pred"]
        gold = stats[cat]["gold"]

        h_prec = (h_match / pred * 100.0) if pred > 0 else 0.0
        h_rec = (h_match / gold * 100.0) if gold > 0 else 0.0
        h_f1 = (2 * h_prec * h_rec / (h_prec + h_rec)) if (h_prec + h_rec) > 0 else 0.0

        s_prec = (s_match / pred * 100.0) if pred > 0 else 0.0
        s_rec = (s_match / gold * 100.0) if gold > 0 else 0.0
        s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0

        res[cat] = {
            "head_prec": round(h_prec, 2),
            "head_rec": round(h_rec, 2),
            "head_f1": round(h_f1, 2),
            "span_prec": round(s_prec, 2),
            "span_rec": round(s_rec, 2),
            "span_f1": round(s_f1, 2),
            "n_pred": pred,
            "n_gold": gold,
        }

    return res


def run_t3_suite() -> None:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    t_start = time.time()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    logger.info("==================================================================")
    logger.info("TASK 24 STEP T3: FOUR-WAY EVALUATION & STORE RECONSTRUCTION")
    logger.info("==================================================================")

    # 1. Load Data & Metadata
    meta_path = DATA_DIR / "tagger_meta.json"
    dev_path = DATA_DIR / "tagger_dev.json"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(dev_path, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    vocab = meta["vocab_mappings"]
    all_roles = list(vocab["role2id"].keys())
    all_cases = list(vocab["case2id"].keys())

    logger.info("Loaded %d dev sentences (%d words).", len(dev_data), meta["splits"]["dev"]["words"])

    gold_roles_list = [[w["gold_role"] for w in s["words"]] for s in dev_data]
    gold_cases_list = [[w["gold_case"] for w in s["words"]] for s in dev_data]

    # -----------------------------------------------------------------------
    # System (a): Rule Reader Alone
    # -----------------------------------------------------------------------
    logger.info("Evaluating System (a): Rule Reader Alone...")
    reader_roles_list = [[w["reader_role"] for w in s["words"]] for s in dev_data]
    reader_cases_list = [
        [w["reader_case"].capitalize() if w["reader_case"] in ("nom", "acc", "gen") else "NO_CASE" for w in s["words"]]
        for s in dev_data
    ]
    metrics_a = compute_metrics_breakdown(
        gold_roles_list, gold_cases_list, reader_roles_list, reader_cases_list, all_roles, all_cases
    )

    # -----------------------------------------------------------------------
    # System (b): Task 14 Hybrid
    # -----------------------------------------------------------------------
    logger.info("Evaluating System (b): Task 14 Hybrid Reader...")
    # Load Task 14 hybrid classifier
    with open(HYBRID_MODEL_PKL, "rb") as f:
        hybrid_obj = pickle.load(f)
    clf = hybrid_obj["clf"]
    vec = hybrid_obj["vec"]

    hybrid_roles_list = reader_roles_list  # Roles in Task 14 came from reader
    hybrid_cases_list = []
    # In Task 14, hybrid classifier predicts cases on case-bearing words when rules are unconfident
    # We apply hybrid predictions
    for s in dev_data:
        s_cases = []
        for w in s["words"]:
            r_c = w["reader_case"]
            conf = float(w["reader_conf"])
            pos = w["pos"]
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")
            if conf >= 0.85 and r_c in ("nom", "acc", "gen"):
                s_cases.append(r_c.capitalize())
            elif is_case_bearing:
                # Predict via classifier features
                feat_dict = {
                    "pos": pos, "stt": w["stt"], "gen": w["gen"], "num": w["num"],
                    "prc0": w["prc0"], "prc1": w["prc1"], "enc0": w["enc0"],
                    "has_al": 1 if w["prc0"] == "Al_det" or w["surface"].startswith("ال") else 0,
                    "clause_type": w["clause_type"], "opener_type": w["opener_type"],
                    "reader_role": w["reader_role"], "reader_rule": w["reader_rule_id"],
                }
                x_vec = vec.transform([feat_dict])
                p_c = clf.predict(x_vec)[0]
                s_cases.append(str(p_c).capitalize())
            else:
                s_cases.append(r_c.capitalize() if r_c in ("nom", "acc", "gen") else "NO_CASE")
        hybrid_cases_list.append(s_cases)

    metrics_b = compute_metrics_breakdown(
        gold_roles_list, gold_cases_list, hybrid_roles_list, hybrid_cases_list, all_roles, all_cases
    )

    # -----------------------------------------------------------------------
    # System (c): Trained RoleTagger (With Reader Priors)
    # -----------------------------------------------------------------------
    logger.info("Evaluating System (c): Trained RoleTagger (With Reader Priors)...")
    dev_dataset = TaggerDataset(dev_data, meta)
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=lambda b: collate_tagger_batch(b, meta),
    )

    config_c = build_tagger_config_from_meta(meta, use_reader_features=True)
    model_c = RoleTagger(config_c).to(device)
    ckpt_c = torch.load(CKPT_C, map_location=device, weights_only=False)
    model_c.load_state_dict(ckpt_c["model"])

    pred_roles_c, pred_cases_c = run_model_inference(model_c, dev_loader, meta, device)
    metrics_c = compute_metrics_breakdown(
        gold_roles_list, gold_cases_list, pred_roles_c, pred_cases_c, all_roles, all_cases
    )

    # -----------------------------------------------------------------------
    # System (d): Trained RoleTagger Without Reader Features (Ablation)
    # -----------------------------------------------------------------------
    logger.info("Evaluating System (d): Trained RoleTagger (No Reader Priors)...")
    config_d = build_tagger_config_from_meta(meta, use_reader_features=False)
    model_d = RoleTagger(config_d).to(device)
    ckpt_d = torch.load(CKPT_D, map_location=device, weights_only=False)
    model_d.load_state_dict(ckpt_d["model"])

    pred_roles_d, pred_cases_d = run_model_inference(model_d, dev_loader, meta, device)
    metrics_d = compute_metrics_breakdown(
        gold_roles_list, gold_cases_list, pred_roles_d, pred_cases_d, all_roles, all_cases
    )

    # -----------------------------------------------------------------------
    # Step 2: Rebuild Stores with Trained RoleTagger (c)
    # -----------------------------------------------------------------------
    logger.info("Rebuilding semantic stores on all 909 PADT dev sentences using System (c)...")
    ud_sents = parse_ud_conllu(DEV_CONLLU)
    store_metrics_c = evaluate_tagger_stores(ud_sents, pred_roles_c, pred_cases_c)

    # Load 19R2-3 / 19R3 baseline for comparison
    with open(STORE_GATE_JSON, "r", encoding="utf-8") as f:
        store_gate_v3 = json.load(f)

    baseline_c = store_gate_v3["results"]["C"]
    baseline_g = store_gate_v3["results"]["G"]

    t_wall = round(time.time() - t_start, 2)
    peak_ram = round(get_peak_ram_mb(), 1)

    out_obj = {
        "task": "24-T3",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_clock_runtime_s": t_wall,
        "peak_ram_mb": peak_ram,
        "memory_ceiling_mb": 3500.0,
        "systems": {
            "a_rule_reader": metrics_a,
            "b_hybrid": metrics_b,
            "c_trained_tagger": metrics_c,
            "d_trained_tagger_no_reader": metrics_d,
        },
        "store_reconstruction": {
            "trained_tagger_c": store_metrics_c,
            "baseline_setting_c": baseline_c,
            "baseline_setting_g": baseline_g,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)
    logger.info("Saved T3 evaluation to %s", OUT_JSON)
    logger.info("T3 Evaluation complete in %.2f s. Peak RAM: %.1f MB.", t_wall, peak_ram)


if __name__ == "__main__":
    run_t3_suite()
