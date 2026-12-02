"""
Task 24 Step T1: Data Preparation for Trained Role and Case Tagger.

Extracts word-level features and gold labels from UD Arabic-PADT:
  - Train: ar_padt-ud-train.conllu slice [:-4000] (exactly 2,075 sentences)
  - Dev: ar_padt-ud-dev.conllu (exactly 909 sentences)
  - Heldouts ([-4000:] and [-5000:-4000]) remain strictly CLOSED.

Per-word inputs:
  1. Surface word (characters)
  2. CAMeL top analysis features (POS, prc0/1/2, enc0, gender, number, state)
  3. Rule reader decision, rule ID, case, and confidence score
  4. Clause type, clause index, opener type, and is_opener flag

Per-word gold targets:
  - Syntactic role: 12 classes (فعل، فاعل، نائب فاعل، مفعول به، مبتدأ، خبر، مجرور، مضاف إليه، نعت، معطوف، أداة، other)
  - Case label: 4 classes (Nom, Acc, Gen, NO_CASE)
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.parse_frames import SentenceParser
from structure.ud_roles import extract_token_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tagger_prepare_data")

ROLE_LABELS_12: List[str] = [
    "فعل",
    "فاعل",
    "نائب فاعل",
    "مفعول به",
    "مبتدأ",
    "خبر",
    "مجرور",
    "مضاف إليه",
    "نعت",
    "معطوف",
    "أداة",
    "other",
]

CASE_LABELS_4: List[str] = [
    "Nom",
    "Acc",
    "Gen",
    "NO_CASE",
]

RULE_CONFIDENCE_TABLE: Dict[str, float] = {
    # High-precision morphological & syntactic rules
    "case_majrur_harf": 0.98,
    "case_mudaf_ilayh": 0.89,
    "case_naat": 0.84,
    "case_ism_kana": 0.83,
    "case_ism_inna": 0.81,
    "case_matuf": 0.79,
    "case_mubtada": 0.64,
    "case_maful_bih": 0.57,
    "case_fail": 0.50,
    "case_khabar_kana": 0.44,
    "case_khabar": 0.41,
    "case_naib_fail": 0.39,
    "case_khabar_inna": 0.34,
    # Slot rules
    "slot_punct": 0.99,
    "slot_adawa": 0.95,
    "slot_verb": 0.95,
    "slot_jar_majrur": 0.95,
    "slot_jar_majrur_enclitic": 0.95,
    "slot_jar_majrur_proclitic": 0.95,
    "slot_mudaf_ilayh_enclitic": 0.90,
    "slot_mudaf_ilayh": 0.85,
    "slot_maful_bih_enclitic": 0.85,
    "slot_naat": 0.80,
    "slot_atf": 0.75,
    "slot_mubtada": 0.60,
    "slot_fail_overt": 0.55,
    "slot_maful_bih": 0.55,
    "slot_fail_svo_head": 0.50,
    "slot_maful_bih_post_svo": 0.50,
    "slot_khabar": 0.45,
    "slot_naib_fail": 0.40,
    "none": 0.0,
}


def get_git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def resolve_word_label(
    surf: str,
    tids: List[int],
    tokens_by_id: Dict[int, Dict[str, Any]],
    roles_by_id: Dict[int, Dict[str, Any]],
) -> Tuple[str, str]:
    """
    Resolve syntactic role and case for a surface word in UD PADT.
    For multiword tokens (e.g. preposition + noun, verb + object pronoun),
    selects the core content head whose head is outside the token group.
    """
    if len(tids) == 1:
        tid = tids[0]
        r = roles_by_id[tid]["role"]
        if r == "مجرور بحرف":
            r = "مجرور"
        if r not in ROLE_LABELS_12:
            r = "other"
        c = tokens_by_id[tid]["feats"].get("Case", "NO_CASE")
        if c not in ("Nom", "Acc", "Gen"):
            c = "NO_CASE"
        return r, c

    # Multi-token word:
    heads_outside = [tid for tid in tids if tokens_by_id[tid]["head"] not in tids]
    content_heads = [tid for tid in heads_outside if roles_by_id[tid]["role"] != "أداة"]

    if content_heads:
        chosen_tid = content_heads[0]
    elif heads_outside:
        chosen_tid = heads_outside[-1]
    else:
        non_tools = [tid for tid in tids if roles_by_id[tid]["role"] != "أداة"]
        chosen_tid = non_tools[0] if non_tools else tids[-1]

    r = roles_by_id[chosen_tid]["role"]
    if r == "مجرور بحرف":
        r = "مجرور"
    if r not in ROLE_LABELS_12:
        r = "other"

    c = tokens_by_id[chosen_tid]["feats"].get("Case", "NO_CASE")
    if c not in ("Nom", "Acc", "Gen"):
        c = "NO_CASE"
        for tid in tids:
            cand_c = tokens_by_id[tid]["feats"].get("Case")
            if cand_c in ("Nom", "Acc", "Gen"):
                c = cand_c
                break

    return r, c


def process_sentence(
    sent: Dict[str, Any],
    parser: SentenceParser,
) -> Dict[str, Any]:
    """
    Extract word-level features and gold labels for a single UD sentence.
    Uses Setting C pipeline: unvowelled surface text -> CAMeL analysis -> SentenceParser.
    """
    align = get_surface_tokens_alignment(sent)
    surf_words = [p[0] for p in align]
    tokens_by_id = {t["id"]: t for t in sent["tokens"]}
    roles_by_id = extract_token_roles(sent)

    analyses = analyze_words(surf_words, top_k=4)
    frames = parser.parse_sentence(surf_words, is_ud=False, s_camel_analyses=analyses)

    # Flatten words from frames and record clause/opener attributes
    reader_word_data = []
    for c_idx, frame in enumerate(frames):
        c_type = frame.type if frame.type in ("فعلية", "اسمية") else "other"
        op_type = frame.opener.opener_class if frame.opener else "none"
        for w_idx, w in enumerate(frame.words):
            is_op = 1 if (frame.opener and w.surface == frame.opener.word) or (w_idx == 0 and frame.opener is not None) else 0
            r_role = "مجرور" if w.role == "مجرور بحرف" else w.role
            if r_role not in ROLE_LABELS_12:
                r_role = "other"
            r_rule = w.rule_ids[0] if w.rule_ids else "none"
            r_case = w.case.lower() if w.case else "none"
            r_conf = RULE_CONFIDENCE_TABLE.get(r_rule, 0.5 if r_rule != "none" else 0.0)

            reader_word_data.append({
                "reader_role": r_role,
                "reader_rule_id": r_rule,
                "reader_case": r_case,
                "reader_conf": r_conf,
                "clause_type": c_type,
                "clause_idx": c_idx,
                "opener_type": op_type,
                "is_clause_opener": is_op,
            })

    assert len(reader_word_data) == len(surf_words), (
        f"Length mismatch: {len(reader_word_data)} reader words vs {len(surf_words)} surface words"
    )

    words_out: List[Dict[str, Any]] = []
    for i, (surf, tids) in enumerate(align):
        gold_role, gold_case = resolve_word_label(surf, tids, tokens_by_id, roles_by_id)

        top_a = analyses[i]["analyses"][0] if (analyses[i].get("analyses")) else {}
        pos = top_a.get("pos", "unk")
        prc0 = top_a.get("prc0", "0")
        prc1 = top_a.get("prc1", "0")
        prc2 = top_a.get("prc2", "0")
        enc0 = top_a.get("enc0", "0")
        gen = top_a.get("gen", "na")
        num = top_a.get("num", "na")
        stt = top_a.get("stt", "na")

        rw = reader_word_data[i]

        words_out.append({
            "surface": surf,
            "chars": list(surf),
            "gold_role": gold_role,
            "gold_case": gold_case,
            "pos": pos,
            "prc0": prc0,
            "prc1": prc1,
            "prc2": prc2,
            "enc0": enc0,
            "gen": gen,
            "num": num,
            "stt": stt,
            "reader_role": rw["reader_role"],
            "reader_rule_id": rw["reader_rule_id"],
            "reader_case": rw["reader_case"],
            "reader_conf": rw["reader_conf"],
            "clause_type": rw["clause_type"],
            "clause_idx": rw["clause_idx"],
            "opener_type": rw["opener_type"],
            "is_clause_opener": rw["is_clause_opener"],
        })

    sent_meta = sent.get("meta", {})
    return {
        "sent_id": sent_meta.get("sent_id", ""),
        "sent_text": " ".join(surf_words),
        "num_words": len(words_out),
        "words": words_out,
    }


def build_vocabularies(train_data: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Build feature vocabularies with <pad>=0 and <unk>=1."""
    char_counts = Counter()
    pos_counts = Counter()
    prc0_counts = Counter()
    prc1_counts = Counter()
    prc2_counts = Counter()
    enc0_counts = Counter()
    gen_counts = Counter()
    num_counts = Counter()
    stt_counts = Counter()
    reader_role_counts = Counter()
    reader_case_counts = Counter()
    rule_counts = Counter()
    clause_type_counts = Counter()
    opener_type_counts = Counter()

    for s in train_data:
        for w in s["words"]:
            for ch in w["chars"]:
                char_counts[ch] += 1
            pos_counts[w["pos"]] += 1
            prc0_counts[w["prc0"]] += 1
            prc1_counts[w["prc1"]] += 1
            prc2_counts[w["prc2"]] += 1
            enc0_counts[w["enc0"]] += 1
            gen_counts[w["gen"]] += 1
            num_counts[w["num"]] += 1
            stt_counts[w["stt"]] += 1
            reader_role_counts[w["reader_role"]] += 1
            reader_case_counts[w["reader_case"]] += 1
            rule_counts[w["reader_rule_id"]] += 1
            clause_type_counts[w["clause_type"]] += 1
            opener_type_counts[w["opener_type"]] += 1

    def make_vocab(counter: Counter, min_freq: int = 1) -> Dict[str, int]:
        vocab = {"<pad>": 0, "<unk>": 1}
        idx = 2
        for item, count in counter.most_common():
            if count >= min_freq and item not in vocab:
                vocab[item] = idx
                idx += 1
        return vocab

    role2id = {r: i for i, r in enumerate(ROLE_LABELS_12)}
    case2id = {c: i for i, c in enumerate(CASE_LABELS_4)}

    vocabs = {
        "char2id": make_vocab(char_counts),
        "pos2id": make_vocab(pos_counts),
        "prc02id": make_vocab(prc0_counts),
        "prc12id": make_vocab(prc1_counts),
        "prc22id": make_vocab(prc2_counts),
        "enc02id": make_vocab(enc0_counts),
        "gen2id": make_vocab(gen_counts),
        "num2id": make_vocab(num_counts),
        "stt2id": make_vocab(stt_counts),
        "reader_role2id": make_vocab(reader_role_counts),
        "reader_case2id": make_vocab(reader_case_counts),
        "rule2id": make_vocab(rule_counts),
        "clause_type2id": make_vocab(clause_type_counts),
        "opener_type2id": make_vocab(opener_type_counts),
        "role2id": role2id,
        "case2id": case2id,
    }
    return vocabs


def compute_label_distributions(dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
    role_counts = Counter()
    case_counts = Counter()
    total_words = 0
    for s in dataset:
        for w in s["words"]:
            role_counts[w["gold_role"]] += 1
            case_counts[w["gold_case"]] += 1
            total_words += 1

    return {
        "total_words": total_words,
        "role_distribution": {r: role_counts[r] for r in ROLE_LABELS_12},
        "role_shares_pct": {r: round(role_counts[r] / total_words * 100.0, 2) if total_words else 0.0 for r in ROLE_LABELS_12},
        "case_distribution": {c: case_counts[c] for c in CASE_LABELS_4},
        "case_shares_pct": {c: round(case_counts[c] / total_words * 100.0, 2) if total_words else 0.0 for c in CASE_LABELS_4},
    }


def main():
    parser = argparse.ArgumentParser(description="Task 24 Data Preparation")
    parser.add_argument(
        "--train-conllu",
        type=Path,
        default=PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu",
        help="Path to ar_padt-ud-train.conllu",
    )
    parser.add_argument(
        "--dev-conllu",
        type=Path,
        default=PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu",
        help="Path to ar_padt-ud-dev.conllu",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "tagger",
        help="Directory to save preprocessed tagger datasets",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    logger.info("Starting Task 24 Data Preparation...")

    # Load UD PADT datasets
    logger.info("Loading training CONLLU from %s...", args.train_conllu)
    all_train_sents = parse_ud_conllu(args.train_conllu)
    # Strictly enforce slice [:-4000] (leaving heldouts closed)
    train_sents = all_train_sents[:-4000]
    logger.info(
        "Total train CONLLU sentences: %d | Filtered slice [:-4000]: %d (heldout strictly closed)",
        len(all_train_sents),
        len(train_sents),
    )
    assert len(train_sents) == 2075, f"Expected exactly 2,075 train sentences, got {len(train_sents)}"

    logger.info("Loading dev CONLLU from %s...", args.dev_conllu)
    dev_sents = parse_ud_conllu(args.dev_conllu)
    logger.info("Total dev CONLLU sentences: %d", len(dev_sents))
    assert len(dev_sents) == 909, f"Expected exactly 909 dev sentences, got {len(dev_sents)}"

    sentence_parser = SentenceParser()

    # Process Train Split
    logger.info("Processing %d training sentences...", len(train_sents))
    train_data: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(train_sents, 1):
        processed = process_sentence(s, sentence_parser)
        train_data.append(processed)
        if s_idx % 500 == 0 or s_idx == len(train_sents):
            logger.info("  Processed %d / %d train sentences", s_idx, len(train_sents))

    # Process Dev Split
    logger.info("Processing %d dev sentences...", len(dev_sents))
    dev_data: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(dev_sents, 1):
        processed = process_sentence(s, sentence_parser)
        dev_data.append(processed)
        if s_idx % 300 == 0 or s_idx == len(dev_sents):
            logger.info("  Processed %d / %d dev sentences", s_idx, len(dev_sents))

    # Build Vocabularies
    logger.info("Building vocabularies from training data...")
    vocabs = build_vocabularies(train_data)
    for v_name, v_dict in vocabs.items():
        logger.info("  %s size: %d", v_name, len(v_dict))

    # Compute Distributions
    train_stats = compute_label_distributions(train_data)
    dev_stats = compute_label_distributions(dev_data)

    elapsed_s = time.time() - t0
    peak_ram = get_peak_ram_mb()
    git_hash = get_git_commit_hash()

    metadata: Dict[str, Any] = {
        "task": "Task 24 Step T1: Data Preparation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_hash,
        "runtime_seconds": round(elapsed_s, 2),
        "peak_ram_mb": round(peak_ram, 1),
        "splits": {
            "train": {
                "source": "ar_padt-ud-train.conllu[:-4000]",
                "sentences": len(train_data),
                "words": train_stats["total_words"],
                "distributions": train_stats,
            },
            "dev": {
                "source": "ar_padt-ud-dev.conllu",
                "sentences": len(dev_data),
                "words": dev_stats["total_words"],
                "distributions": dev_stats,
            },
        },
        "vocabularies": {k: len(v) for k, v in vocabs.items()},
        "vocab_mappings": vocabs,
    }

    train_out_path = args.output_dir / "tagger_train.json"
    dev_out_path = args.output_dir / "tagger_dev.json"
    meta_out_path = args.output_dir / "tagger_meta.json"

    logger.info("Saving datasets to %s...", args.output_dir)
    with open(train_out_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False)

    with open(dev_out_path, "w", encoding="utf-8") as f:
        json.dump(dev_data, f, ensure_ascii=False)

    with open(meta_out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info(
        "T1 Complete! Saved: %s (%.1f MB), %s (%.1f MB), %s (%.1f KB). Runtime: %.2f s, Peak RAM: %.1f MB.",
        train_out_path.name,
        train_out_path.stat().st_size / (1024 * 1024),
        dev_out_path.name,
        dev_out_path.stat().st_size / (1024 * 1024),
        meta_out_path.name,
        meta_out_path.stat().st_size / 1024,
        elapsed_s,
        peak_ram,
    )


if __name__ == "__main__":
    main()
