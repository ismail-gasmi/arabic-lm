"""Text cleaning and normalization pipeline for Arabic corpora.

Keeps Arabic letters, harakat (diacritics), spaces, and basic punctuation.
Strips HTML tags, URLs, Latin characters, and decorative tatweel.
Streams line-by-line to stay within memory limits.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, Generator, Iterable, List, Optional, Tuple

# Core Arabic Unicode ranges:
# Letters: Hamza, Alif variants, Baa through Yaa, Taa Marbuta, Alif Maqsura
# Harakat: Fathatan (064B), Dammatan (064C), Kasratan (064D), Fatha (064E),
#          Damma (064F), Kasra (0650), Shadda (0651), Sukun (0652), Dagger Alif (0670)
ARABIC_LETTERS_HARAKAT = r"\u0621-\u063A\u0641-\u064A\u064B-\u0652\u0670"
BASIC_PUNCTUATION = r".,!?:()\"«»\-،؛؟"

ALLOWED_RE = re.compile(rf"[^{ARABIC_LETTERS_HARAKAT}{BASIC_PUNCTUATION}\s]")
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TATWEEL_RE = re.compile(r"\u0640")
WHITESPACE_RE = re.compile(r"[ \t]+")
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")


def clean_arabic_text(text: str) -> str:
    """Clean a single string of Arabic text according to project rules.

    - Removes HTML markup and URLs
    - Removes tatweel (kashida elongation)
    - Replaces non-Arabic and non-punctuation characters with spaces
    - Collapses multiple spaces into a single space
    """
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = TATWEEL_RE.sub("", text)
    text = ALLOWED_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_tashkeela_directory(
    input_dir: Path,
    output_file: Path,
    max_words: Optional[int] = None,
    min_length: int = 15,
) -> Dict[str, any]:
    """Iterate through Tashkeela raw .txt files, clean lines, and write to output_file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    total_words = 0
    total_diacritics = 0
    total_bytes = 0
    sample_lines: List[str] = []

    txt_files = sorted(list(input_dir.rglob("*.txt")))
    print(f"Found {len(txt_files)} text files in {input_dir}")

    with open(output_file, "w", encoding="utf-8") as fout:
        for fpath in txt_files:
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as fin:
                    for line in fin:
                        cleaned = clean_arabic_text(line)
                        if len(cleaned) >= min_length:
                            words = cleaned.split()
                            word_count = len(words)
                            if word_count < 2:
                                continue

                            encoded = (cleaned + "\n").encode("utf-8")
                            fout.write(cleaned + "\n")
                            total_lines += 1
                            total_words += word_count
                            total_bytes += len(encoded)
                            total_diacritics += len(DIACRITICS_RE.findall(cleaned))

                            if len(sample_lines) < 10 and total_lines % 50 == 1:
                                sample_lines.append(cleaned)

                            if max_words and total_words >= max_words:
                                break
            except Exception as e:
                print(f"Error reading {fpath}: {e}", file=sys.stderr)

            if max_words and total_words >= max_words:
                break

    file_size_mb = total_bytes / (1024 * 1024)
    return {
        "file_path": str(output_file),
        "total_lines": total_lines,
        "total_words": total_words,
        "total_bytes": total_bytes,
        "file_size_mb": round(file_size_mb, 2),
        "total_diacritics": total_diacritics,
        "sample_lines": sample_lines[:5],
    }


def clean_wikipedia_parquet(
    parquet_path: Path,
    output_file: Path,
    max_bytes: int = 300 * 1024 * 1024,
    min_length: int = 20,
) -> Dict[str, any]:
    """Extract and clean articles from Arabic Wikipedia Parquet up to max_bytes.
    
    Streams batch-by-batch across one or multiple parquet files to stay within RAM limits.
    """
    import pyarrow.parquet as pq

    output_file.parent.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    total_words = 0
    total_diacritics = 0
    total_bytes = 0
    sample_lines: List[str] = []

    if parquet_path.is_dir():
        parquet_files = sorted(list(parquet_path.glob("*.parquet")))
    else:
        parquet_files = [parquet_path]

    per_file_max = max_bytes // len(parquet_files)
    print(f"Reading Wikipedia Parquet files: {[str(p) for p in parquet_files]} (target per file: {per_file_max / (1024*1024):.1f} MB)")

    with open(output_file, "w", encoding="utf-8") as fout:
        for pfile in parquet_files:
            file_bytes = 0
            try:
                parquet_reader = pq.ParquetFile(pfile)
                for batch in parquet_reader.iter_batches(batch_size=2000, columns=["text"]):
                    for text_scalar in batch["text"]:
                        article = text_scalar.as_py()
                        if not article:
                            continue

                        for paragraph in article.split("\n"):
                            cleaned = clean_arabic_text(paragraph)
                            if len(cleaned) >= min_length:
                                words = cleaned.split()
                                if len(words) < 3:
                                    continue

                                encoded = (cleaned + "\n").encode("utf-8")
                                if (file_bytes + len(encoded)) > per_file_max:
                                    break

                                fout.write(cleaned + "\n")
                                total_lines += 1
                                total_words += len(words)
                                total_bytes += len(encoded)
                                file_bytes += len(encoded)
                                total_diacritics += len(DIACRITICS_RE.findall(cleaned))

                                if len(sample_lines) < 10 and total_lines % 50 == 1:
                                    sample_lines.append(cleaned)
                    if file_bytes >= per_file_max:
                        break
            except Exception as e:
                print(f"Error reading parquet file {pfile}: {e}", file=sys.stderr)

    file_size_mb = total_bytes / (1024 * 1024)
    return {
        "file_path": str(output_file),
        "total_lines": total_lines,
        "total_words": total_words,
        "total_bytes": total_bytes,
        "file_size_mb": round(file_size_mb, 2),
        "total_diacritics": total_diacritics,
        "sample_lines": sample_lines[:5],
    }


def main():
    parser = argparse.ArgumentParser(description="Clean Arabic corpora")
    parser.add_argument("--tashkeela-dir", type=Path, help="Path to raw Tashkeela directory")
    parser.add_argument("--wiki-parquet", type=Path, help="Path to raw Wikipedia Parquet file")
    parser.add_argument("--out-tashkeela", type=Path, help="Path to output clean Tashkeela text")
    parser.add_argument("--out-wiki", type=Path, help="Path to output clean Wikipedia text")
    parser.add_argument("--tashkeela-max-words", type=int, default=10000000, help="Max words for Tashkeela (default 10M)")
    parser.add_argument("--wiki-max-mb", type=int, default=300, help="Max MB for Wikipedia (default 300)")
    args = parser.parse_args()

    if args.tashkeela_dir and args.out_tashkeela:
        print("Cleaning Tashkeela...")
        stats_tashkeela = clean_tashkeela_directory(
            args.tashkeela_dir,
            args.out_tashkeela,
            max_words=args.tashkeela_max_words,
        )
        print("\n--- Tashkeela Stats ---")
        print(f"File: {stats_tashkeela['file_path']}")
        print(f"Size: {stats_tashkeela['file_size_mb']} MB ({stats_tashkeela['total_bytes']} bytes)")
        print(f"Lines: {stats_tashkeela['total_lines']:,}")
        print(f"Words: {stats_tashkeela['total_words']:,}")
        print(f"Diacritics: {stats_tashkeela['total_diacritics']:,}")
        print("\nSample lines:")
        for i, s in enumerate(stats_tashkeela['sample_lines'], 1):
            print(f"[{i}] {s}")

    if args.wiki_parquet and args.out_wiki:
        print("\nCleaning Wikipedia...")
        stats_wiki = clean_wikipedia_parquet(
            args.wiki_parquet,
            args.out_wiki,
            max_bytes=args.wiki_max_mb * 1024 * 1024,
        )
        print("\n--- Wikipedia Stats ---")
        print(f"File: {stats_wiki['file_path']}")
        print(f"Size: {stats_wiki['file_size_mb']} MB ({stats_wiki['total_bytes']} bytes)")
        print(f"Lines: {stats_wiki['total_lines']:,}")
        print(f"Words: {stats_wiki['total_words']:,}")
        print(f"Diacritics: {stats_wiki['total_diacritics']:,}")
        print("\nSample lines:")
        for i, s in enumerate(stats_wiki['sample_lines'], 1):
            print(f"[{i}] {s}")


if __name__ == "__main__":
    main()
