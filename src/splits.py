"""Dataset splits generation for Arabic LM project.

Splits documents (Wikipedia articles, Tashkeela files, and school textbooks) into
90% train, 5% dev, and 5% test using seed 13.
Guarantees zero cross-split document leakage and removes exact-duplicate lines across splits.
Outputs split files to data/splits/, manifest to results/splits_manifest.json,
and unseen test vocabulary to results/unseen_words_test.json.
"""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq

# Import clean_arabic_text from clean_corpus
sys.path.insert(0, str(Path(__file__).parent))
from clean_corpus import clean_arabic_text
from transforms import remove_marks

ARABIC_LETTERS_ONLY_RE = re.compile(r"^[\u0621-\u064A]+$")
PUNCT_STRIP_RE = re.compile(r"^[\s.,!?:()\"«»\-،؛؟]+|[\s.,!?:()\"«»\-،؛؟]+$")


def collect_wikipedia_docs(
    parquet_dir: Path,
    per_file_max_bytes: int = 100 * 1024 * 1024,
    min_length: int = 20,
) -> Dict[str, List[str]]:
    """Read articles from Wikipedia Parquet files and return dict of doc_id -> list of cleaned lines."""
    parquet_files = sorted(list(parquet_dir.glob("*.parquet")))
    print(f"Collecting Wikipedia documents from {len(parquet_files)} files (target {per_file_max_bytes // (1024*1024)} MB per file)...")

    wiki_docs: Dict[str, List[str]] = {}

    for pfile in parquet_files:
        file_bytes = 0
        try:
            reader = pq.ParquetFile(pfile)
            for batch in reader.iter_batches(batch_size=2000, columns=["id", "text"]):
                ids = batch["id"].to_pylist()
                texts = batch["text"].to_pylist()
                for aid, text in zip(ids, texts):
                    if not text:
                        continue
                    doc_lines = []
                    for paragraph in text.split("\n"):
                        cleaned = clean_arabic_text(paragraph)
                        if len(cleaned) >= min_length and len(cleaned.split()) >= 3:
                            encoded_len = len((cleaned + "\n").encode("utf-8"))
                            if (file_bytes + encoded_len) > per_file_max_bytes:
                                break
                            doc_lines.append(cleaned)
                            file_bytes += encoded_len

                    if doc_lines:
                        wiki_docs[str(aid)] = doc_lines

                    if file_bytes >= per_file_max_bytes:
                        break
                if file_bytes >= per_file_max_bytes:
                    break
        except Exception as e:
            print(f"Error reading {pfile}: {e}", file=sys.stderr)

    print(f"Collected {len(wiki_docs):,} Wikipedia documents.")
    return wiki_docs


def collect_tashkeela_docs(
    texts_dir: Path,
    min_length: int = 15,
) -> Dict[str, List[str]]:
    """Read individual .txt files from Tashkeela and return dict of doc_id -> list of cleaned lines."""
    txt_files = sorted(list(texts_dir.rglob("*.txt")))
    print(f"Collecting Tashkeela documents from {len(txt_files)} files in {texts_dir}...")

    tashkeela_docs: Dict[str, List[str]] = {}

    for fpath in txt_files:
        rel_id = fpath.relative_to(texts_dir).as_posix()
        doc_lines = []
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    cleaned = clean_arabic_text(line)
                    if len(cleaned) >= min_length and len(cleaned.split()) >= 2:
                        doc_lines.append(cleaned)
            if doc_lines:
                tashkeela_docs[rel_id] = doc_lines
        except Exception as e:
            print(f"Error reading {fpath}: {e}", file=sys.stderr)

    print(f"Collected {len(tashkeela_docs):,} Tashkeela documents.")
    return tashkeela_docs


def collect_textbooks_docs(
    textbooks_dir: Path,
) -> Dict[str, List[str]]:
    """Read textbook chapters if directory exists, else return empty dict."""
    if not textbooks_dir.exists():
        return {}
    txt_files = sorted(list(textbooks_dir.rglob("*.txt")))
    docs: Dict[str, List[str]] = {}
    for fpath in txt_files:
        rel_id = fpath.relative_to(textbooks_dir).as_posix()
        lines = []
        with open(fpath, "r", encoding="utf-8", errors="replace") as fin:
            for line in fin:
                cleaned = clean_arabic_text(line)
                if len(cleaned) >= 15 and len(cleaned.split()) >= 2:
                    lines.append(cleaned)
        if lines:
            docs[rel_id] = lines
    return docs


def split_doc_ids(
    doc_ids: List[str],
    seed: int = 13,
    train_ratio: float = 0.90,
    dev_ratio: float = 0.05,
) -> Tuple[List[str], List[str], List[str]]:
    """Deterministically split document IDs into train, dev, and test sets."""
    sorted_ids = sorted(doc_ids)
    rng = random.Random(seed)
    shuffled_ids = list(sorted_ids)
    rng.shuffle(shuffled_ids)

    n = len(shuffled_ids)
    n_train = int(train_ratio * n)
    n_dev = int(dev_ratio * n)

    train_ids = shuffled_ids[:n_train]
    dev_ids = shuffled_ids[n_train : n_train + n_dev]
    test_ids = shuffled_ids[n_train + n_dev :]

    # Sanity assertion
    assert len(set(train_ids) & set(dev_ids)) == 0, "Leakage between train and dev"
    assert len(set(train_ids) & set(test_ids)) == 0, "Leakage between train and test"
    assert len(set(dev_ids) & set(test_ids)) == 0, "Leakage between dev and test"
    assert len(train_ids) + len(dev_ids) + len(test_ids) == n

    return train_ids, dev_ids, test_ids


def write_splits_and_deduplicate(
    source_name: str,
    docs: Dict[str, List[str]],
    train_ids: List[str],
    dev_ids: List[str],
    test_ids: List[str],
    out_dir: Path,
    seen_train_lines: Set[str],
    seen_dev_lines: Set[str],
) -> Dict[str, Dict[str, any]]:
    """Write train, dev, and test split text files, removing cross-split exact-duplicate lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Dict[str, any]] = {}

    for split_name, split_ids in [("train", train_ids), ("dev", dev_ids), ("test", test_ids)]:
        out_path = out_dir / f"{split_name}_{source_name}.txt"
        doc_count = len(split_ids)
        line_count = 0
        word_count = 0
        byte_count = 0

        with open(out_path, "w", encoding="utf-8") as fout:
            for doc_id in split_ids:
                lines = docs.get(doc_id, [])
                for line in lines:
                    # Remove exact-duplicate lines across splits
                    if split_name == "dev":
                        if line in seen_train_lines:
                            continue
                        seen_dev_lines.add(line)
                    elif split_name == "test":
                        if line in seen_train_lines or line in seen_dev_lines:
                            continue
                    else:  # train
                        seen_train_lines.add(line)

                    encoded = (line + "\n").encode("utf-8")
                    fout.write(line + "\n")
                    line_count += 1
                    word_count += len(line.split())
                    byte_count += len(encoded)

        mb = byte_count / (1024 * 1024)
        stats[split_name] = {
            "file": str(out_path),
            "documents": doc_count,
            "lines": line_count,
            "words": word_count,
            "bytes": byte_count,
            "mb": round(mb, 2),
        }

    return stats


def compute_unseen_test_words(
    splits_dir: Path,
    out_json_path: Path,
    max_words: int = 5000,
) -> int:
    """Find unvowelled test words (>=3 letters, freq >=2 in test) never seen in train."""
    print("Building vocabulary from train splits...")
    train_vocab: Set[str] = set()

    for train_file in splits_dir.glob("train_*.txt"):
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                for raw_w in line.split():
                    clean_w = PUNCT_STRIP_RE.sub("", raw_w)
                    unv_w = remove_marks(clean_w)
                    if len(unv_w) >= 3 and ARABIC_LETTERS_ONLY_RE.match(unv_w):
                        train_vocab.add(unv_w)

    print(f"Total distinct unvowelled train words: {len(train_vocab):,}")

    test_counts: Dict[str, int] = {}
    for test_file in splits_dir.glob("test_*.txt"):
        with open(test_file, "r", encoding="utf-8") as f:
            for line in f:
                for raw_w in line.split():
                    clean_w = PUNCT_STRIP_RE.sub("", raw_w)
                    unv_w = remove_marks(clean_w)
                    if len(unv_w) >= 3 and ARABIC_LETTERS_ONLY_RE.match(unv_w):
                        test_counts[unv_w] = test_counts.get(unv_w, 0) + 1

    # Filter unseen words with frequency >= 2 in test
    unseen = {
        w: count
        for w, count in test_counts.items()
        if count >= 2 and w not in train_vocab
    }

    # Sort descending by count, then alphabetical
    sorted_unseen = sorted(unseen.items(), key=lambda x: (-x[1], x[0]))
    top_unseen = dict(sorted_unseen[:max_words])

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(top_unseen, f, ensure_ascii=False, indent=2)

    print(f"Identified {len(unseen):,} unseen words with test freq >= 2 (saved top {len(top_unseen)} to {out_json_path})")
    return len(unseen)


def main():
    parser = argparse.ArgumentParser(description="Create document-level train/dev/test splits")
    parser.add_argument("--wiki-dir", type=Path, default=Path("projects/arabic-lm/data/raw/wiki_ar/data"), help="Directory with Wikipedia parquet files")
    parser.add_argument("--tashkeela-dir", type=Path, default=Path("projects/arabic-lm/data/raw/tashkeela/Tashkeela-arabic-diacritized-text-utf8-0.3/texts.txt"), help="Directory with Tashkeela texts")
    parser.add_argument("--textbooks-dir", type=Path, default=Path("projects/arabic-lm/data/raw/textbooks"), help="Directory with raw textbooks")
    parser.add_argument("--out-dir", type=Path, default=Path("projects/arabic-lm/data/splits"), help="Output directory for split text files")
    parser.add_argument("--manifest-path", type=Path, default=Path("projects/arabic-lm/results/splits_manifest.json"), help="Output manifest file")
    parser.add_argument("--unseen-words-path", type=Path, default=Path("projects/arabic-lm/results/unseen_words_test.json"), help="Output unseen words JSON")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for deterministic split")
    args = parser.parse_args()

    wiki_docs = collect_wikipedia_docs(args.wiki_dir)
    tashkeela_docs = collect_tashkeela_docs(args.tashkeela_dir)
    textbooks_docs = collect_textbooks_docs(args.textbooks_dir)

    wiki_train, wiki_dev, wiki_test = split_doc_ids(list(wiki_docs.keys()), seed=args.seed)
    tash_train, tash_dev, tash_test = split_doc_ids(list(tashkeela_docs.keys()), seed=args.seed)
    tb_train, tb_dev, tb_test = split_doc_ids(list(textbooks_docs.keys()), seed=args.seed)

    # Cross-split duplicate tracking sets
    seen_train_lines: Set[str] = set()
    seen_dev_lines: Set[str] = set()

    stats_wiki = write_splits_and_deduplicate(
        "wiki", wiki_docs, wiki_train, wiki_dev, wiki_test, args.out_dir, seen_train_lines, seen_dev_lines
    )
    stats_tash = write_splits_and_deduplicate(
        "tashkeela", tashkeela_docs, tash_train, tash_dev, tash_test, args.out_dir, seen_train_lines, seen_dev_lines
    )
    stats_tb = write_splits_and_deduplicate(
        "textbooks", textbooks_docs, tb_train, tb_dev, tb_test, args.out_dir, seen_train_lines, seen_dev_lines
    )

    # Write splits manifest (doc ids only, no text)
    manifest = {
        "seed": args.seed,
        "split_ratios": {"train": 0.90, "dev": 0.05, "test": 0.05},
        "wiki": {
            "train": wiki_train,
            "dev": wiki_dev,
            "test": wiki_test,
        },
        "tashkeela": {
            "train": tash_train,
            "dev": tash_dev,
            "test": tash_test,
        },
        "textbooks": {
            "train": tb_train,
            "dev": tb_dev,
            "test": tb_test,
        },
    }

    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest to {args.manifest_path}")

    # Compute unseen words
    total_unseen = compute_unseen_test_words(args.out_dir, args.unseen_words_path)

    # Print summary table
    print("\n=== SPLIT SUMMARY TABLE ===")
    print(f"{'Source':<12} | {'Split':<6} | {'Docs':<8} | {'Lines':<10} | {'Words':<12} | {'MB':<8}")
    print("-" * 65)
    for src_name, src_stats in [("Wikipedia", stats_wiki), ("Tashkeela", stats_tash), ("Textbooks", stats_tb)]:
        for split_name in ["train", "dev", "test"]:
            s = src_stats[split_name]
            print(f"{src_name:<12} | {split_name:<6} | {s['documents']:<8,} | {s['lines']:<10,} | {s['words']:<12,} | {s['mb']:<8.2f}")


if __name__ == "__main__":
    main()
