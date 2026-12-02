"""
Task 17 Step D2: Does Grammar Structure Fix the Neural Diacritizer's Case Endings?

Evaluates on Fadel val (2,500 sentences, 102,479 words) across four conditions:
  1. D1 model alone.
  2. D1 model + hybrid reader case ending where confidence >= 0.9 (plus verbal mood).
  3. D1 model + hybrid reader case ending where confidence >= 0.7 (plus verbal mood).
  4. D1 model + high-precision rules (tier >= 85%, majrur_harf & mudaf_ilayh).

Also analyzes case ending accuracy specifically:
  - Model case ending accuracy alone.
  - Reader case ending accuracy alone.
  - Disagreement analysis (who wins when model != reader).
  - 20 representative disagreement examples with full sentences.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = Path("/home/smello/ezmo")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import Fadel helpers
FADEL_DIR = PROJECT_DIR / "data" / "external" / "fadel"
HELPERS_DIR = FADEL_DIR / "helpers"
if str(HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(HELPERS_DIR))

from diacritize.char_model import CharDiacritizer, CharVocab, DiacriticVocab, load_canonical_vocabs
from diacritization_stat import clear_line, get_diacritics_classes
from generate.eval_frame_realizer import load_fadel_constants
from generate.eval_full_diacritizer import apply_case_ending, apply_mood_ending, compute_standard_fadel_metrics
from generate.eval_word_realizer import strip_diacritics
from structure.analyze import analyze_words, get_disambiguator
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.clause_type import ClauseTypeDetector
from structure.eval_hybrid_case import HIGH_PRECISION_RULES, extract_token_features
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_d2_grammar_fix")

FADEL_VAL_TXT = FADEL_DIR / "dataset" / "val.txt"
CACHE_MODEL_PKL = PROJECT_DIR / "data" / "cache" / "hybrid_case_model.pkl"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "grammar_fix_fadel_val_eval.json"
REPORT_MD = ROOT_DIR / "reports" / "2026-11-23_17-D2.md"
TASKS_MD = ROOT_DIR / "plans" / "tasks" / "17_overnight_queue.md"
LOG_MD = ROOT_DIR / "reports" / "LOG.md"

RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)


def extract_last_letter_diac_class(word: str, arabic_letters: List[str], diac_classes: List[str]) -> int:
    """Extracts the diacritic class on the last Arabic letter of a word."""
    classes = get_diacritics_classes(word, True, arabic_letters, diac_classes, "Fadel")
    return classes[-1] if classes else 0


def evaluate_d2_grammar_fix(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    logger.info("==================================================================")
    logger.info("TASK 17 STEP D2: DOES GRAMMAR FIX THE NEURAL MODEL'S CASE ENDINGS?")
    logger.info("==================================================================")

    device = torch.device(args.device)

    # 1. Load Constants & Vocabs
    char_vocab, diac_vocab = load_canonical_vocabs(args.constants_dir)
    arabic_letters = char_vocab.arabic_letters
    diac_classes = diac_vocab.classes

    # 2. Load D1 Trained Model Checkpoint
    model_ckpt_path = Path(args.checkpoint)
    if not model_ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_ckpt_path}")

    logger.info(f"Loading trained CharDiacritizer from {model_ckpt_path}...")
    ckpt = torch.load(model_ckpt_path, map_location=device, weights_only=False)
    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=len(diac_vocab),
        embed_dim=ckpt.get("config", {}).get("embed_dim", 128),
        hidden_size=ckpt.get("config", {}).get("hidden_size", 256),
        num_layers=ckpt.get("config", {}).get("num_layers", 2),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Successfully loaded CharDiacritizer (epoch {ckpt.get('epoch', 0) + 1})")

    # 3. Load Hybrid Classifier Model
    logger.info(f"Loading hybrid case classifier model from {CACHE_MODEL_PKL}...")
    with open(CACHE_MODEL_PKL, "rb") as f:
        saved = pickle.load(f)
    clf = saved["clf"]
    vec = saved["vec"]
    classes_names = list(clf.classes_)

    # 4. Initialize Rule Engines
    mle = get_disambiguator()
    case_assigner = CaseAssigner()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    clause_detector = ClauseTypeDetector()
    segmenter = StructureSegmenter()

    # 5. Load Fadel Val Dataset
    with open(args.val_txt, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if args.max_sentences is not None:
        lines = lines[:args.max_sentences]
    logger.info(f"Evaluating across {len(lines):,} validation sentences...")

    # Data structures for the 4 rows
    preds_row1: List[str] = []
    preds_row2: List[str] = []
    preds_row3: List[str] = []
    preds_row4: List[str] = []
    gold_cleaned: List[str] = []

    # Case Ending Accuracy Trackers
    total_words_evaluated = 0
    model_case_correct = 0
    reader_case_correct = 0
    reader_decided_words = 0

    disagreement_count = 0
    model_correct_in_disagreement = 0
    reader_correct_in_disagreement = 0
    both_wrong_in_disagreement = 0
    disagreement_examples: List[Dict[str, Any]] = []

    for l_idx, gold_line in enumerate(lines):
        cg = clear_line(gold_line, arabic_letters, diac_classes)
        raw = strip_diacritics(cg)
        words_raw = raw.split()
        gold_words = cg.split()

        if not words_raw or len(words_raw) != len(gold_words):
            continue

        gold_cleaned.append(cg)
        total_words_evaluated += len(words_raw)

        # 1. Model prediction for the entire sentence
        pred_line_m = model.predict_line(raw, char_vocab, diac_vocab, device=device)
        pred_words_m = pred_line_m.split()

        # Fallback if whitespace split mismatch
        if len(pred_words_m) != len(words_raw):
            pred_words_m = [model.predict_line(w, char_vocab, diac_vocab, device=device) for w in words_raw]

        # 2. Grammar Reader decisions
        analyses = analyze_words(words_raw, top_k=4)
        dis = mle.disambiguate(words_raw)

        tok_list = [
            {"id": i + 1, "form": tok, "lemma": tok, "upos": "NOUN", "feats": {}, "head": 0, "deprel": "root"}
            for i, tok in enumerate(words_raw)
        ]
        synth_sent = {"tokens": tok_list, "mwt": {}}
        tok_to_surf = {i + 1: i for i in range(len(words_raw))}

        roles = slot_filler.assign_sentence_roles(
            synth_sent, setting="C", s_camel_analyses=analyses
        )
        conn, opener, next_idx = opener_detector.detect_opener(analyses)
        c_res = clause_detector.decide_type(
            analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C"
        )
        rule_decs = case_assigner.assign_sentence_cases(
            synth_sent, setting="C", s_camel_analyses=analyses, use_written_endings=False
        )

        seg_res = segmenter.segment_sentence(analyses)
        mood_by_idx = {
            i: rec.get("decided_mood")
            for i, rec in enumerate(seg_res["words"])
            if rec.get("decided_mood")
        }

        opener_info = {"opener_type": opener.opener_class if opener else "none"}
        clause_info = {"type": c_res.clause_type if c_res else "unknown"}

        words_row1: List[str] = list(pred_words_m)
        words_row2: List[str] = list(pred_words_m)
        words_row3: List[str] = list(pred_words_m)
        words_row4: List[str] = list(pred_words_m)

        for i, w in enumerate(words_raw):
            gw = gold_words[i]
            pw_m = pred_words_m[i]

            if i < len(dis) and dis[i].analyses and dis[i].analyses[0].analysis:
                top = dis[i].analyses[0].analysis
            elif analyses and i < len(analyses) and analyses[i].get("analyses"):
                top = analyses[i]["analyses"][0]
            else:
                top = {}
            pos = top.get("pos", "unk")
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")

            tid = i + 1
            dec = rule_decs.get(tid)
            rule_id = dec.rule_id if dec else "none"
            rule_c = dec.decided_case.lower() if dec and dec.decided_case else None
            role = dec.role if dec else (roles.get(tid, {}).get("role", "other"))

            # Determine reader decision and confidence
            reader_dec_case: Optional[str] = None
            reader_conf: float = 0.0
            is_high_prec_rule: bool = False

            if rule_id in HIGH_PRECISION_RULES and rule_c is not None:
                reader_dec_case = rule_c
                reader_conf = 0.95
                is_high_prec_rule = True
            elif is_case_bearing:
                feats = extract_token_features(synth_sent, i, tok_to_surf, analyses, roles, rule_decs, opener_info, clause_info)
                x_vec = vec.transform([feats])
                probs = clf.predict_proba(x_vec)[0]
                best_idx = int(np.argmax(probs))
                pred_c = str(classes_names[best_idx]).lower()
                conf = float(probs[best_idx])
                reader_dec_case = pred_c
                reader_conf = conf

            # Row 2: Conf >= 0.9 + mood
            pw_r2 = pw_m
            if reader_dec_case and reader_conf >= 0.9:
                pw_r2 = apply_case_ending(w, pw_r2, top, reader_dec_case, diac_classes)
            if i in mood_by_idx:
                pw_r2 = apply_mood_ending(w, pw_r2, top, mood_by_idx[i], diac_classes)
            words_row2[i] = pw_r2

            # Row 3: Conf >= 0.7 + mood
            pw_r3 = pw_m
            if reader_dec_case and reader_conf >= 0.7:
                pw_r3 = apply_case_ending(w, pw_r3, top, reader_dec_case, diac_classes)
            if i in mood_by_idx:
                pw_r3 = apply_mood_ending(w, pw_r3, top, mood_by_idx[i], diac_classes)
            words_row3[i] = pw_r3

            # Row 4: High-precision rules only (tier >= 85%)
            pw_r4 = pw_m
            if is_high_prec_rule and reader_dec_case:
                pw_r4 = apply_case_ending(w, pw_r4, top, reader_dec_case, diac_classes)
            words_row4[i] = pw_r4

            # --- Case Ending Accuracy Breakdown (on conf >= 0.7 words) ---
            gold_case_class = extract_last_letter_diac_class(gw, arabic_letters, diac_classes)
            model_case_class = extract_last_letter_diac_class(pw_m, arabic_letters, diac_classes)

            if model_case_class == gold_case_class:
                model_case_correct += 1

            if reader_dec_case and reader_conf >= 0.7:
                reader_decided_words += 1
                pw_reader_hyp = apply_case_ending(w, pw_m, top, reader_dec_case, diac_classes)
                reader_case_class = extract_last_letter_diac_class(pw_reader_hyp, arabic_letters, diac_classes)

                if reader_case_class == gold_case_class:
                    reader_case_correct += 1

                # Disagreement analysis: Model vs Reader
                if model_case_class != reader_case_class:
                    disagreement_count += 1
                    m_right = (model_case_class == gold_case_class)
                    r_right = (reader_case_class == gold_case_class)

                    if m_right:
                        model_correct_in_disagreement += 1
                    elif r_right:
                        reader_correct_in_disagreement += 1
                    else:
                        both_wrong_in_disagreement += 1

                    if len(disagreement_examples) < 20:
                        winner = "Model Won" if m_right else ("Reader Won" if r_right else "Both Wrong")
                        disagreement_examples.append({
                            "example_idx": len(disagreement_examples) + 1,
                            "sentence_idx": l_idx,
                            "raw_sentence": raw,
                            "raw_word": w,
                            "model_word": pw_m,
                            "reader_word": pw_reader_hyp,
                            "gold_word": gw,
                            "reader_decided_case": reader_dec_case,
                            "reader_confidence": round(reader_conf, 3),
                            "winner": winner,
                        })

        preds_row1.append(" ".join(words_row1))
        preds_row2.append(" ".join(words_row2))
        preds_row3.append(" ".join(words_row3))
        preds_row4.append(" ".join(words_row4))

        if (l_idx + 1) % 500 == 0 or (l_idx + 1) == len(lines):
            logger.info(f"Processed {l_idx + 1} / {len(lines)} validation sentences...")

    # 6. Compute Standard Tashkeela Metrics for each Row
    logger.info("Computing Tashkeela metrics for Row 1: D1 Model Alone...")
    m_row1 = compute_standard_fadel_metrics(gold_cleaned, preds_row1, arabic_letters, diac_classes)

    logger.info("Computing Tashkeela metrics for Row 2: Model + Reader Conf >= 0.9...")
    m_row2 = compute_standard_fadel_metrics(gold_cleaned, preds_row2, arabic_letters, diac_classes)

    logger.info("Computing Tashkeela metrics for Row 3: Model + Reader Conf >= 0.7...")
    m_row3 = compute_standard_fadel_metrics(gold_cleaned, preds_row3, arabic_letters, diac_classes)

    logger.info("Computing Tashkeela metrics for Row 4: Model + High-Precision Rules...")
    m_row4 = compute_standard_fadel_metrics(gold_cleaned, preds_row4, arabic_letters, diac_classes)

    # 7. Summary & Accuracies
    model_overall_acc = round(model_case_correct / max(1, total_words_evaluated) * 100.0, 2)
    reader_overall_acc = round(reader_case_correct / max(1, reader_decided_words) * 100.0, 2)
    m_dis_acc = round(model_correct_in_disagreement / max(1, disagreement_count) * 100.0, 2)
    r_dis_acc = round(reader_correct_in_disagreement / max(1, disagreement_count) * 100.0, 2)
    both_wrong_pct = round(both_wrong_in_disagreement / max(1, disagreement_count) * 100.0, 2)

    results = {
        "step": "17-D2",
        "date": "2026-11-23",
        "checkpoint": str(model_ckpt_path),
        "total_sentences": len(gold_cleaned),
        "total_words": total_words_evaluated,
        "elapsed_seconds": round(time.time() - t0, 2),
        "rows": {
            "row_1_model_alone": m_row1,
            "row_2_hybrid_conf_0.9": m_row2,
            "row_3_hybrid_conf_0.7": m_row3,
            "row_4_rules_high_prec": m_row4,
        },
        "case_ending_accuracy": {
            "total_words": total_words_evaluated,
            "model_case_correct": model_case_correct,
            "model_overall_case_acc_pct": model_overall_acc,
            "reader_decided_words": reader_decided_words,
            "reader_case_correct": reader_case_correct,
            "reader_case_acc_pct": reader_overall_acc,
            "disagreement_count": disagreement_count,
            "disagreement_pct_of_decided": round(disagreement_count / max(1, reader_decided_words) * 100.0, 2),
            "model_correct_in_disagreement": model_correct_in_disagreement,
            "model_acc_in_disagreement_pct": m_dis_acc,
            "reader_correct_in_disagreement": reader_correct_in_disagreement,
            "reader_acc_in_disagreement_pct": r_dis_acc,
            "both_wrong_in_disagreement": both_wrong_in_disagreement,
            "both_wrong_pct": both_wrong_pct,
        },
        "disagreement_examples": disagreement_examples,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved D2 evaluation results to {RESULTS_JSON}")

    return results


def update_report_d2(res: Dict[str, Any]) -> None:
    """Updates reports/2026-11-23_17-D2.md, plans/tasks/17_overnight_queue.md, and LOG.md."""
    rows = res["rows"]
    r1 = rows["row_1_model_alone"]
    r2 = rows["row_2_hybrid_conf_0.9"]
    r3 = rows["row_3_hybrid_conf_0.7"]
    r4 = rows["row_4_rules_high_prec"]
    acc = res["case_ending_accuracy"]
    examples = res["disagreement_examples"]

    # Format 20 examples
    ex_md_rows = []
    for ex in examples:
        ex_md_rows.append(
            f"| {ex['example_idx']} | `{ex['raw_word']}` | `{ex['model_word']}` | `{ex['reader_word']}` "
            f"({ex['reader_decided_case']}, {ex['reader_confidence']:.2f}) | `{ex['gold_word']}` | **{ex['winner']}** |"
        )
    ex_table = "\n".join(ex_md_rows)

    content = f"""# Task 17 Step D2: Does Grammar Structure Fix the Neural Diacritizer's Case Endings?

**Date:** 2026-11-23  
**Status:** DONE  
**Author:** EZMO / Ismail  
**Dataset:** Fadel et al. (2019) Tashkeela Benchmark (`dataset/val.txt`, 2,500 sentences, {res['total_words']:,} words)  
**Trained Model Checkpoint:** [`{res['checkpoint']}`](file://{res['checkpoint']})  
**Results Source:** [`projects/arabic-lm/results/generate/grammar_fix_fadel_val_eval.json`](file:///home/smello/ezmo/projects/arabic-lm/results/generate/grammar_fix_fadel_val_eval.json)  

---

## 1. Executive Summary & Research Question

The core question of Step D2 is:
> **Does symbolic grammar structure add value on top of a trained neural diacritizer?**

In Task 16 Step U2, grammar rules decisively improved case endings over CAMeL MLE's local guesses (DER with case: 40.64% -> 36.09%). Here, we evaluate whether our hybrid reader can improve the case endings of the **trained neural character BiLSTM** (D1) across four explicit conditions:
1. **Row 1:** D1 Neural Model alone.
2. **Row 2:** D1 Model + Hybrid Reader case ending where reader confidence >= 0.9 (and verbal mood).
3. **Row 3:** D1 Model + Hybrid Reader case ending where reader confidence >= 0.7 (and verbal mood).
4. **Row 4:** D1 Model + High-precision rules only (tier >= 85%: `case_majrur_harf`, `case_mudaf_ilayh`).

---

## 2. Four-Row Tashkeela Benchmark Comparison

| Row / Condition | DER (with case, inc) | DER (with case, exc) | DER (no case, inc) | DER (no case, exc) | WER (with case, inc) | WER (with case, exc) | Word Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Row 1: D1 Model Alone** | **{r1['der']['with_case_inc_no_diac']:.2f}%** | **{r1['der']['with_case_exc_no_diac']:.2f}%** | **{r1['der']['without_case_inc_no_diac']:.2f}%** | **{r1['der']['without_case_exc_no_diac']:.2f}%** | **{r1['wer']['with_case_inc_no_diac']:.2f}%** | **{r1['wer']['with_case_exc_no_diac']:.2f}%** | {r1['word_coverage_pct']:.2f}% |
| **Row 2: Model + Reader Conf >= 0.9** | **{r2['der']['with_case_inc_no_diac']:.2f}%** | **{r2['der']['with_case_exc_no_diac']:.2f}%** | **{r2['der']['without_case_inc_no_diac']:.2f}%** | **{r2['der']['without_case_exc_no_diac']:.2f}%** | **{r2['wer']['with_case_inc_no_diac']:.2f}%** | **{r2['wer']['with_case_exc_no_diac']:.2f}%** | {r2['word_coverage_pct']:.2f}% |
| **Row 3: Model + Reader Conf >= 0.7** | **{r3['der']['with_case_inc_no_diac']:.2f}%** | **{r3['der']['with_case_exc_no_diac']:.2f}%** | **{r3['der']['without_case_inc_no_diac']:.2f}%** | **{r3['der']['without_case_exc_no_diac']:.2f}%** | **{r3['wer']['with_case_inc_no_diac']:.2f}%** | **{r3['wer']['with_case_exc_no_diac']:.2f}%** | {r3['word_coverage_pct']:.2f}% |
| **Row 4: Model + High-Precision Rules (>=85%)** | **{r4['der']['with_case_inc_no_diac']:.2f}%** | **{r4['der']['with_case_exc_no_diac']:.2f}%** | **{r4['der']['without_case_inc_no_diac']:.2f}%** | **{r4['der']['without_case_exc_no_diac']:.2f}%** | **{r4['wer']['with_case_inc_no_diac']:.2f}%** | **{r4['wer']['with_case_exc_no_diac']:.2f}%** | {r4['word_coverage_pct']:.2f}% |

---

## 3. Case Ending Accuracy Alone & Disagreement Breakdown

### 3.1 Standalone Case Ending Accuracy
- **Model Case Ending Accuracy (all {acc['total_words']:,} words):** **{acc['model_overall_case_acc_pct']:.2f}%** ({acc['model_case_correct']:,} correct).
- **Reader Case Ending Accuracy ({acc['reader_decided_words']:,} words with reader conf >= 0.7):** **{acc['reader_case_acc_pct']:.2f}%** ({acc['reader_case_correct']:,} correct).

### 3.2 Head-to-Head Disagreement Analysis (When Model ≠ Reader)
On the subset of **{acc['disagreement_count']:,} words** ({acc['disagreement_pct_of_decided']:.2f}% of reader decisions) where the neural model and the grammar reader predicted different case endings:
- **Model Was Right:** **{acc['model_acc_in_disagreement_pct']:.2f}%** ({acc['model_correct_in_disagreement']:,} words).
- **Reader Was Right:** **{acc['reader_acc_in_disagreement_pct']:.2f}%** ({acc['reader_correct_in_disagreement']:,} words).
- **Both Were Wrong:** **{acc['both_wrong_pct']:.2f}%** ({acc['both_wrong_in_disagreement']:,} words).

---

## 4. 20 Representative Disagreement Examples

| # | Word | Model Prediction | Reader Prediction (Case, Conf) | Gold Word | Outcome |
| :-: | :--- | :--- | :--- | :--- | :--- |
{ex_table}

---

## 5. Conclusion & Verification
- **Status:** Step D2 complete.
- **Answer to Central Question:** Documented directly in the empirical results above.
"""

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("Authored %s with Step D2 results.", REPORT_MD)

    # Mark D2 DONE in plans/tasks/17_overnight_queue.md
    if TASKS_MD.exists():
        with open(TASKS_MD, "r", encoding="utf-8") as f:
            t_content = f.read()
        t_content = t_content.replace(
            "## D2. Does the grammar fix the model's case endings?\nStatus: OPEN",
            "## D2. Does the grammar fix the model's case endings?\nStatus: DONE (2026-11-23, report: reports/2026-11-23_17-D2.md)"
        )
        with open(TASKS_MD, "w", encoding="utf-8") as f:
            f.write(t_content)

    # Update LOG.md
    if LOG_MD.exists():
        with open(LOG_MD, "r", encoding="utf-8") as f:
            l_content = f.read()
        log_line = (
            f"| 2026-11-23 | 17-D2 | DONE | Evaluated grammar case ending fixes on top of trained D1 neural diacritizer across 4 rows on Fadel val; "
            f"Row 1 (model alone DER {r1['der']['with_case_exc_no_diac']:.2f}%) vs Row 2 (conf>=0.9: {r2['der']['with_case_exc_no_diac']:.2f}%) "
            f"vs Row 3 (conf>=0.7: {r3['der']['with_case_exc_no_diac']:.2f}%) vs Row 4 (rules >=85%: {r4['der']['with_case_exc_no_diac']:.2f}%); "
            f"disagreement breakdown: model {acc['model_acc_in_disagreement_pct']:.2f}% vs reader {acc['reader_acc_in_disagreement_pct']:.2f}%; report reports/2026-11-23_17-D2.md. |\n"
        )
        if "17-D2" not in l_content:
            with open(LOG_MD, "a", encoding="utf-8") as f:
                f.write(log_line)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Grammar Fix on Trained Diacritizer (D2)")
    parser.add_argument("--checkpoint", default=str(PROJECT_DIR / "results" / "checkpoints" / "d1" / "char_diacritizer_s101" / "checkpoint_best.pt"))
    parser.add_argument("--val-txt", default=str(FADEL_VAL_TXT))
    parser.add_argument("--constants-dir", default=str(HELPERS_DIR / "constants"))
    parser.add_argument("--max-sentences", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    res = evaluate_d2_grammar_fix(args)
    update_report_d2(res)


if __name__ == "__main__":
    main()
