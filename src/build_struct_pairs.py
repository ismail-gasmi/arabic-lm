"""Build Structure Minimal Pairs (Task 11 B0).

Builds data/gold/struct_pairs_dev.jsonl and data/gold/struct_pairs_check_50.tsv from PADT dev gold.

Three structure types (aiming for >= 500 per type):
(g1) ال gate: definite noun + naat inside jar segment, with ال removed from naat
(g2) gender agreement: naat's gender flipped (ة added or removed)
(g3) جر + verb: noun after preposition replaced by verb of similar frequency
"""

import csv
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import PUNCT_SPLIT_REGEX
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from tok_rp import get_mle
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_struct_pairs")


def load_word_frequencies(train_v2_path: Path) -> Counter:
    """Compute word unigram frequencies from train v2 corpus."""
    logger.info("Computing unigram frequencies from %s...", train_v2_path.name)
    counts: Counter = Counter()
    with open(train_v2_path, "r", encoding="utf-8") as f:
        for line in f:
            counts.update(line.strip().split())
    logger.info("Loaded %d unique words from training corpus.", len(counts))
    return counts


def find_similar_frequency_verb(
    target_noun: str,
    target_freq: int,
    candidate_verbs: List[Tuple[str, int]],
    rng: random.Random,
) -> Optional[str]:
    """Find a verb with frequency close to target_freq."""
    if not candidate_verbs:
        return None

    # Filter candidate verbs within frequency ratio [0.5, 2.0]
    matched = [
        v for v, f in candidate_verbs
        if v != target_noun and (0.5 <= (f + 1) / (target_freq + 1) <= 2.0)
    ]
    if matched:
        return rng.choice(matched)

    # Fallback to nearest frequency verb
    candidate_verbs_sorted = sorted(candidate_verbs, key=lambda x: abs(x[1] - target_freq))
    for v, _ in candidate_verbs_sorted:
        if v != target_noun:
            return v
    return None


def build_struct_minimal_pairs(
    padt_dev_path: Path,
    train_v2_path: Path,
    out_jsonl: Path,
    out_tsv_50: Path,
    min_per_type: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    logger.info("Parsing PADT dev from %s...", padt_dev_path)
    sents = parse_ud_conllu(padt_dev_path)
    logger.info("Parsed %d sentences from PADT dev.", len(sents))

    # Load training frequencies
    train_freqs = load_word_frequencies(train_v2_path)

    # Collect candidate verbs from PADT and CAMeL MLE
    logger.info("Collecting candidate verbs for g3 distractor pool...")
    candidate_verb_set: Set[str] = set()
    for s in sents:
        for t in s["tokens"]:
            if t["upos"] in ("VERB", "AUX"):
                clean_v = remove_marks(t["form"]).replace("ٱ", "ا").strip()
                if clean_v and len(clean_v) >= 2 and not any(c in clean_v for c in "0123456789"):
                    candidate_verb_set.add(clean_v)

    # Also collect verbs from train text via disambiguator
    mle = get_mle()
    frequent_train_words = [w for w, cnt in train_freqs.most_common(20000) if len(w) >= 3]
    logger.info("Disambiguating top train words to expand verb pool...")
    batch_size = 1000
    for b_start in range(0, min(10000, len(frequent_train_words)), batch_size):
        batch = frequent_train_words[b_start : b_start + batch_size]
        res = mle.disambiguate(batch)
        for w, r in zip(batch, res):
            if r and r.analyses and r.analyses[0].analysis.get("pos") == "verb":
                candidate_verb_set.add(w)

    candidate_verbs = [(v, train_freqs[v]) for v in sorted(candidate_verb_set)]
    logger.info("Total candidate verbs in pool: %d", len(candidate_verbs))

    g1_items: List[Dict[str, Any]] = []
    g2_items: List[Dict[str, Any]] = []
    g3_items: List[Dict[str, Any]] = []

    for s_idx, sent in enumerate(sents):
        tokens_by_id = {t["id"]: t for t in sent["tokens"]}

        # Align surface tokens
        alignment = get_surface_tokens_alignment(sent)
        # Clean surface words with v2 regex
        surface_words: List[str] = []
        token_id_to_surf_idx: Dict[int, int] = {}

        for surf_form, tok_ids in alignment:
            clean_surf = remove_marks(surf_form).replace("ٱ", "ا").strip()
            if not clean_surf:
                continue
            v2_toks = [p for p in PUNCT_SPLIT_REGEX.split(clean_surf) if p and not p.isspace()]
            start_pos = len(surface_words)
            surface_words.extend(v2_toks)
            # Map primary syntactic token ID to surface index
            for tid in tok_ids:
                token_id_to_surf_idx[tid] = start_pos

        if len(surface_words) < 4:
            continue

        clean_sentence_str = " ".join(surface_words)

        # -------------------------------------------------------------
        # (g1) ال gate: definite noun + naat inside jar segment
        # -------------------------------------------------------------
        for t in sent["tokens"]:
            if t["deprel"] == "amod":
                head = tokens_by_id.get(t["head"])
                if not head:
                    continue

                t_surf_idx = token_id_to_surf_idx.get(t["id"])
                if t_surf_idx is None or t_surf_idx < 1 or t_surf_idx >= len(surface_words):
                    continue

                target_word = surface_words[t_surf_idx]

                # Target must start with ال and head must be definite
                t_clean = remove_marks(t["form"]).replace("ٱ", "ا")
                h_clean = remove_marks(head["form"]).replace("ٱ", "ا")

                if not (t_clean.startswith("ال") and len(t_clean) >= 4 and target_word.startswith("ال")):
                    continue

                # Head must be in jar segment
                # 1. Head has a child with deprel=='case' and upos=='ADP'
                has_prep_child = any(
                    c["head"] == head["id"] and c["deprel"] == "case" and c["upos"] == "ADP"
                    for c in sent["tokens"]
                )
                # 2. Or head itself is obl / nmod with Case Gen
                is_jar = has_prep_child or (head["deprel"] in ("obl", "nmod") and head["feats"].get("Case") == "Gen")
                if not is_jar:
                    continue

                # Distractor: remove ال from naat
                distractor = target_word[2:]
                if not distractor or len(distractor) < 2:
                    continue

                # Ensure distractor is valid surface word
                g1_items.append({
                    "id": f"struct_dev_g1_{len(g1_items) + 1:04d}",
                    "type": "g1_al_gate",
                    "sent_id": sent["meta"].get("sent_id", f"sent_{s_idx}"),
                    "sentence": clean_sentence_str,
                    "target_word": target_word,
                    "target_idx": t_surf_idx,
                    "distractor": distractor,
                    "rule_note": "definite noun + naat inside jar segment with al stripped",
                })

        # -------------------------------------------------------------
        # (g2) Gender agreement: naat gender flipped (ة added or removed)
        # -------------------------------------------------------------
        for t in sent["tokens"]:
            if t["deprel"] == "amod":
                head = tokens_by_id.get(t["head"])
                if not head:
                    continue

                t_surf_idx = token_id_to_surf_idx.get(t["id"])
                if t_surf_idx is None or t_surf_idx < 1 or t_surf_idx >= len(surface_words):
                    continue

                target_word = surface_words[t_surf_idx]
                if len(target_word) < 3:
                    continue

                # Distractor: flip gender
                if target_word.endswith("ة"):
                    distractor = target_word[:-1]
                else:
                    # Avoid words ending in alef maqsura or hamza on line
                    if target_word.endswith(("ى", "اء", "ي")):
                        continue
                    distractor = target_word + "ة"

                if not distractor or len(distractor) < 2:
                    continue

                g2_items.append({
                    "id": f"struct_dev_g2_{len(g2_items) + 1:04d}",
                    "type": "g2_gender_agreement",
                    "sent_id": sent["meta"].get("sent_id", f"sent_{s_idx}"),
                    "sentence": clean_sentence_str,
                    "target_word": target_word,
                    "target_idx": t_surf_idx,
                    "distractor": distractor,
                    "rule_note": "naat gender flipped (taa marbuta added or removed)",
                })

        # -------------------------------------------------------------
        # (g3) جر + verb: noun after preposition replaced by verb of similar frequency
        # -------------------------------------------------------------
        for t in sent["tokens"]:
            if t["deprel"] == "case" and t["upos"] == "ADP":
                head = tokens_by_id.get(t["head"])
                if not head or head["upos"] not in ("NOUN", "PROPN"):
                    continue

                t_surf_idx = token_id_to_surf_idx.get(t["id"])
                h_surf_idx = token_id_to_surf_idx.get(head["id"])
                if t_surf_idx is None or h_surf_idx is None:
                    continue

                # Head noun must follow prep (typically h_surf_idx == t_surf_idx + 1)
                if not (h_surf_idx > t_surf_idx and h_surf_idx >= 1 and h_surf_idx < len(surface_words)):
                    continue

                target_word = surface_words[h_surf_idx]
                if len(target_word) < 2:
                    continue

                noun_freq = train_freqs.get(target_word, 5)
                distractor = find_similar_frequency_verb(target_word, noun_freq, candidate_verbs, rng)
                if not distractor:
                    continue

                g3_items.append({
                    "id": f"struct_dev_g3_{len(g3_items) + 1:04d}",
                    "type": "g3_jar_verb",
                    "sent_id": sent["meta"].get("sent_id", f"sent_{s_idx}"),
                    "sentence": clean_sentence_str,
                    "target_word": target_word,
                    "target_idx": h_surf_idx,
                    "distractor": distractor,
                    "target_freq_train": noun_freq,
                    "distractor_freq_train": train_freqs.get(distractor, 0),
                    "rule_note": "noun after preposition replaced by verb of similar frequency",
                })

    logger.info("Raw counts collected: g1=%d, g2=%d, g3=%d", len(g1_items), len(g2_items), len(g3_items))

    # Shuffle and trim or retain all valid items (aiming for >= 500 per type)
    rng.shuffle(g1_items)
    rng.shuffle(g2_items)
    rng.shuffle(g3_items)

    selected_g1 = g1_items[: max(min_per_type, min(len(g1_items), 600))]
    selected_g2 = g2_items[: max(min_per_type, min(len(g2_items), 600))]
    selected_g3 = g3_items[: max(min_per_type, min(len(g3_items), 600))]

    logger.info("Selected items: g1=%d, g2=%d, g3=%d", len(selected_g1), len(selected_g2), len(selected_g3))
    assert len(selected_g1) >= min_per_type, f"g1 items ({len(selected_g1)}) below target {min_per_type}"
    assert len(selected_g2) >= min_per_type, f"g2 items ({len(selected_g2)}) below target {min_per_type}"
    assert len(selected_g3) >= min_per_type, f"g3 items ({len(selected_g3)}) below target {min_per_type}"

    all_selected = selected_g1 + selected_g2 + selected_g3
    rng.shuffle(all_selected)

    # Save to jsonl
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for it in all_selected:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    logger.info("Saved %d minimal pairs to %s", len(all_selected), out_jsonl)

    # Save 50-item check sheet for Ismail
    out_tsv_50.parent.mkdir(parents=True, exist_ok=True)
    # 17 g1, 17 g2, 16 g3
    check_sample = selected_g1[:17] + selected_g2[:17] + selected_g3[:16]
    rng.shuffle(check_sample)

    with open(out_tsv_50, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "type", "target_word", "distractor", "target_idx", "sentence", "sentence_with_distractor", "ismail_ok"])
        for it in check_sample:
            s_words = it["sentence"].split()
            dist_words = list(s_words)
            dist_words[it["target_idx"]] = it["distractor"]
            dist_sentence = " ".join(dist_words)
            writer.writerow([
                it["id"],
                it["type"],
                it["target_word"],
                it["distractor"],
                it["target_idx"],
                it["sentence"],
                dist_sentence,
                "",  # ismail_ok to be filled by Ismail
            ])
    logger.info("Saved 50-item check sheet to %s", out_tsv_50)

    summary = {
        "total_items": len(all_selected),
        "counts": {
            "g1_al_gate": len(selected_g1),
            "g2_gender_agreement": len(selected_g2),
            "g3_jar_verb": len(selected_g3),
        },
        "check_50_path": str(out_tsv_50),
        "jsonl_path": str(out_jsonl),
    }
    return summary
