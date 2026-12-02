"""Build independent meaning measures for Arabic roots (Task 05-T1).

Constructs two primary sources of semantic representations for Arabic roots:
1. Dictionary glosses and pre-registered semantic tags from CAMeL morphology DB.
2. Static Word2Vec continuous embeddings trained on train_wiki.txt, frequency-pooled by root.
3. Learned neural root embeddings extracted from the Task 03/04 pooled LM checkpoint.
"""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.morphology.database import MorphologyDB
from gensim.models import Word2Vec
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Pre-registered semantic keyword patterns from docs/letter_meaning_research.md
TAG_KEYWORDS = {
    "FORCE_HARD": [
        "break", "cut", "strike", "crush", "hard", "sever", "strong", "snap",
        "shatter", "tear", "smash", "force", "kill", "hit", "pound", "pierce",
        "split", "violent", "blunt", "hurt", "chop", "stab", "fracture", "bite",
        "gnaw", "crunch", "rigid", "shivering", "fracturing"
    ],
    "SOFT_POROUS": [
        "soft", "loose", "hollow", "porous", "hide", "secret", "leak", "gently",
        "frail", "fade", "seep", "tender", "mild", "whisper", "conceal", "obscure",
        "empty", "thin", "slack", "lax", "munch", "chew", "permeable", "covert",
        "sponge", "cavity", "faint"
    ],
    "HEAT_VITALITY": [
        "heat", "burn", "warm", "fire", "fever", "life", "sharp", "rub", "glow",
        "friction", "flame", "ignite", "blaze", "boil", "hot", "passion", "rage",
        "vital", "stir", "combustion", "spurt", "gush", "fervor", "spark"
    ],
    "HEAVY_ENCLOSED": [
        "heavy", "thick", "mass", "enclose", "press", "compact", "severe", "broad",
        "gross", "dense", "aggregate", "shut", "bind", "tighten", "oppress",
        "squeeze", "crowd", "block", "obstruct", "heaviness", "solidify"
    ],
}


def compile_tag_regexes() -> Dict[str, List[re.Pattern]]:
    patterns = {}
    for tag, kws in TAG_KEYWORDS.items():
        patterns[tag] = [
            re.compile(r"\b" + re.escape(kw) + r"(s|ed|ing|er|est|ness|ly|en|ens)?\b", re.IGNORECASE)
            for kw in kws
        ]
    return patterns


def build_root_glosses_and_tags(
    census_path: Path,
    output_path: Path,
) -> Dict[str, dict]:
    """Extract English glosses and map to semantic tags for all roots."""
    logger.info("Loading corpus census from %s...", census_path)
    with open(census_path, "r", encoding="utf-8") as f:
        census = json.load(f)
    root_counts = census.get("root_counts", {})

    sorted_roots = sorted(root_counts.items(), key=lambda x: x[1], reverse=True)
    total_tokens = sum(root_counts.values())

    cum = 0
    root_percentiles = {}
    for r, count in sorted_roots:
        cum += count
        root_percentiles[r] = cum / total_tokens

    logger.info("Loading CAMeL MorphologyDB...")
    db = MorphologyDB.builtin_db()
    compiled_patterns = compile_tag_regexes()

    root_to_glosses: Dict[str, Set[str]] = {}
    for stem, entries in db.stem_hash.items():
        for cat, entry in entries:
            r = entry.get("root")
            g = entry.get("gloss")
            if r and g and r != "NTWS":
                if r not in root_to_glosses:
                    root_to_glosses[r] = set()
                for part in g.split(";"):
                    part = part.strip().lower()
                    if part:
                        root_to_glosses[r].add(part)

    all_roots = sorted(list(set(root_counts.keys()).union(root_to_glosses.keys())))
    logger.info("Processing %d total distinct roots...", len(all_roots))

    records = {}
    for r in all_roots:
        glosses = sorted(list(root_to_glosses.get(r, [])))
        radicals = r.split(".")
        is_trilateral = (len(radicals) == 3)
        is_strong = is_trilateral and ("#" not in radicals)

        matched_tags = []
        for tag, regexes in compiled_patterns.items():
            matched = False
            for g in glosses:
                g_clean = g.replace("_", " ")
                if any(rg.search(g_clean) for rg in regexes):
                    matched = True
                    break
            if matched:
                matched_tags.append(tag)

        records[r] = {
            "root": r,
            "radicals": radicals,
            "is_trilateral": is_trilateral,
            "is_strong": is_strong,
            "corpus_count": root_counts.get(r, 0),
            "cum_percentile": root_percentiles.get(r, 1.0),
            "glosses": glosses,
            "tags": sorted(matched_tags),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    tagged_count = sum(1 for rec in records.values() if rec["tags"])
    logger.info(
        "Saved %d root records (%d tagged) to %s",
        len(records),
        tagged_count,
        output_path,
    )
    return records


def train_word2vec_and_pool_roots(
    corpus_path: Path,
    root_records: Dict[str, dict],
    model_out_path: Path,
    vectors_out_path: Path,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 10,
    epochs: int = 5,
    workers: int = 4,
) -> None:
    """Train Word2Vec on train_wiki and pool word vectors by CAMeL root."""
    logger.info("Training Word2Vec model on %s (epochs=%d, dim=%d)...", corpus_path, epochs, vector_size)
    t0 = time.time()
    w2v = Word2Vec(
        corpus_file=str(corpus_path),
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        seed=42,
    )
    elapsed = time.time() - t0
    logger.info(
        "Word2Vec training complete in %.1f s. Vocab size: %d words",
        elapsed,
        len(w2v.wv),
    )
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    w2v.save(str(model_out_path))

    logger.info("Disambiguating vocabulary words to roots via CAMeL...")
    db = MorphologyDB.builtin_db()
    analyzer = Analyzer(db)

    root_to_words: Dict[str, List[Tuple[str, int]]] = {}
    vocab_keys = list(w2v.wv.key_to_index.keys())

    t1 = time.time()
    for i, word in enumerate(vocab_keys):
        analyses = analyzer.analyze(word)
        if not analyses:
            continue
        # Use first analysis root as canonical
        root = analyses[0].get("root")
        if not root or root == "NTWS":
            continue

        freq = w2v.wv.get_vecattr(word, "count")
        if root not in root_to_words:
            root_to_words[root] = []
        root_to_words[root].append((word, freq))

    logger.info(
        "Mapped %d vocabulary words across %d distinct roots in %.1f s",
        sum(len(ws) for ws in root_to_words.values()),
        len(root_to_words),
        time.time() - t1,
    )

    roots_list = []
    vectors_list = []
    word_counts_list = []
    token_counts_list = []

    for root, words in sorted(root_to_words.items()):
        total_tokens = sum(cnt for _, cnt in words)
        vec_sum = np.zeros(vector_size, dtype=np.float32)
        for w, cnt in words:
            vec_sum += (cnt / total_tokens) * w2v.wv[w]

        norm = np.linalg.norm(vec_sum)
        if norm > 1e-8:
            vec_sum /= norm
            roots_list.append(root)
            vectors_list.append(vec_sum)
            word_counts_list.append(len(words))
            token_counts_list.append(total_tokens)

    vectors_arr = np.stack(vectors_list, axis=0)
    np.savez_compressed(
        vectors_out_path,
        roots=np.array(roots_list, dtype=object),
        vectors=vectors_arr,
        word_counts=np.array(word_counts_list, dtype=np.int32),
        token_counts=np.array(token_counts_list, dtype=np.int64),
    )
    logger.info(
        "Saved %d pooled root vectors (shape %s) to %s",
        len(roots_list),
        vectors_arr.shape,
        vectors_out_path,
    )


def extract_learned_root_vectors(
    checkpoint_path: Path,
    tokenizer_path: Path,
    vectors_out_path: Path,
) -> None:
    """Extract learned root embeddings from Task 03/04 pooled LM checkpoint."""
    logger.info("Loading learned root embeddings from checkpoint %s...", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = ckpt.get("model", ckpt)
    weight = model_state["tok_embeddings.weight"].detach().cpu().numpy()

    logger.info("Loading tokenizer from %s...", tokenizer_path)
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    roots_list = []
    vectors_list = []
    for token_str, idx in sorted(vocab.items(), key=lambda x: x[1]):
        if token_str.startswith("[R:") and token_str.endswith("]"):
            root = token_str[3:-1]
            vec = weight[idx].astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                vec /= norm
                roots_list.append(root)
                vectors_list.append(vec)

    vectors_arr = np.stack(vectors_list, axis=0)
    np.savez_compressed(
        vectors_out_path,
        roots=np.array(roots_list, dtype=object),
        vectors=vectors_arr,
    )
    logger.info(
        "Saved %d learned root vectors (dim %d) to %s",
        len(roots_list),
        vectors_arr.shape[1],
        vectors_out_path,
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    results_dir = base_dir / "results"

    census_path = data_dir / "census_full.json"
    train_wiki_path = data_dir / "splits" / "train_wiki.txt"
    rp_vocab_path = data_dir / "tokenizers" / "rp_tokenizer" / "rp_vocab.json"
    checkpoint_path = results_dir / "checkpoints" / "t6_arm_a_free" / "checkpoint_latest.pt"

    meaning_dir = data_dir / "meaning"
    meaning_dir.mkdir(parents=True, exist_ok=True)

    root_tags_out = meaning_dir / "root_gloss_tags.json"
    w2v_model_out = meaning_dir / "w2v_wiki100d.model"
    w2v_vectors_out = meaning_dir / "root_vectors_w2v.npz"
    learned_vectors_out = meaning_dir / "root_vectors_learned.npz"

    # Step 1: Dictionary glosses and tags
    records = build_root_glosses_and_tags(census_path, root_tags_out)

    # Step 2: Word2Vec and pooled root vectors
    train_word2vec_and_pool_roots(
        corpus_path=train_wiki_path,
        root_records=records,
        model_out_path=w2v_model_out,
        vectors_out_path=w2v_vectors_out,
        vector_size=100,
        window=5,
        min_count=10,
        epochs=5,
        workers=4,
    )

    # Step 3: Learned root vectors
    if checkpoint_path.exists() and rp_vocab_path.exists():
        extract_learned_root_vectors(checkpoint_path, rp_vocab_path, learned_vectors_out)
    else:
        logger.warning("Checkpoint %s not found, skipping learned vector extraction", checkpoint_path)


if __name__ == "__main__":
    main()
