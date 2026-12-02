"""Build Root x Pattern Minimal-Pair Evaluation Test (for H5).

Task 03 - T8:
- From dev_wiki, pick 1,000 sentences, each with one target word whose root and stem pattern
  are both in the RP v2 vocabulary (no two targets with the same root + pattern).
- For each target, makes 3 distractors keeping the target's clitics:
  (a) same root, another common pattern (must occur >= 1 in train)
  (b) same pattern, another common root (must occur >= 1 in train)
  (c) a root that never occurs in census, on target's pattern (must occur 0 in train)
- Saves data/gold/rp_pairs_dev.jsonl and 50-item sample data/gold/rp_pairs_check_50.tsv for Ismail.
"""

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tok_rp import RootPatternTokenizer, peel_clitics_and_stem, derive_unvowelled_pattern, reconstruct_surface_from_rp, get_mle
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def build_rp_pairs(
    dev_path: Path,
    census_path: Path,
    rp_tok_dir: Path,
    train_paths: List[Path],
    out_jsonl: Path,
    out_tsv_50: Path,
    max_items: int = 1000,
    seed: int = 42,
) -> int:
    random.seed(seed)
    logging.info("Starting RP minimal-pairs generation (target: %d items)...", max_items)

    # 1. Load RP Tokenizer and Census
    rp_tok = RootPatternTokenizer.load(rp_tok_dir)
    with open(census_path, "r", encoding="utf-8") as f:
        census = json.load(f)

    root_counts: Dict[str, int] = census.get("root_counts", {})
    pat_counts: Dict[str, int] = census.get("unvowelled_pattern_counts", {})

    rp_roots = sorted(list(rp_tok.roots))
    rp_patterns = sorted(list(rp_tok.patterns))

    # Top common roots and patterns
    top_roots = [r for r, cnt in Counter(root_counts).most_common(500) if r in rp_tok.roots]
    top_patterns = [p for p, cnt in Counter(pat_counts).most_common(200) if p in rp_tok.patterns]

    # 2. Build vocabulary of words occurring in train
    logging.info("Building train words vocabulary for distractor validation...")
    train_words: Set[str] = set()
    for tp in train_paths:
        if not tp.exists():
            continue
        logging.info("Reading train file %s...", tp.name)
        with open(tp, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                clean = remove_marks(line).replace("ٱ", "ا").strip()
                if clean:
                    train_words.update(clean.split())
                if idx >= 500000:  # 500k lines gives extensive coverage of real words
                    break
    logging.info("Collected %d distinct train words.", len(train_words))

    # 3. Candidate fake roots for distractor (c) that never occur in census
    # Combination of phonotactically non-occurring roots in Arabic
    fake_radicals = ["ض.ظ.غ", "ط.ظ.ص", "ق.ك.ج", "ح.ه.ع", "ذ.ز.ث", "خ.غ.ق", "ء.ع.ح", "ث.ذ.ظ"]
    candidate_fake_roots = [
        r for r in fake_radicals if r not in root_counts and not any(r.replace(".", "") in w for w in train_words)
    ]
    if not candidate_fake_roots:
        candidate_fake_roots = ["ض.ظ.غ", "ط.ظ.ص"]

    mle = get_mle()
    seen_target_pairs: Set[Tuple[str, str]] = set()
    items: List[Dict[str, Any]] = []
    dropped_counts: Counter = Counter()

    logging.info("Scanning %s for target words...", dev_path.name)
    with open(dev_path, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean_line:
                continue

            words = clean_line.split()
            if len(words) < 5 or len(words) > 35:
                continue

            for target_idx, target_w in enumerate(words):
                # Audit fix (Nov 2026): drop target if at sentence position 0 so flat
                # models score it fairly in context.
                if target_idx == 0:
                    continue
                if len(target_w) < 3 or target_w not in train_words:
                    continue

                res = mle.disambiguate([target_w])
                best = res[0].analyses[0].analysis if (res and res[0].analyses) else None
                if not best:
                    continue

                root = best.get("root")
                if not root or len(root.split(".")) not in (3, 4):
                    continue

                prc, stem, enc = peel_clitics_and_stem(target_w, best)
                unv_pat = derive_unvowelled_pattern(stem, root)
                if not unv_pat:
                    continue

                if root not in rp_tok.roots or unv_pat not in rp_tok.patterns:
                    continue

                if not all(p in rp_tok.proclitics for p in prc) or not all(e in rp_tok.enclitics for e in enc):
                    continue

                if reconstruct_surface_from_rp(prc, root, unv_pat, enc) != target_w:
                    continue

                pair_key = (root, unv_pat)
                if pair_key in seen_target_pairs:
                    continue

                # Generate Distractor (a): same root, different common pattern
                # Audit fix: candidate pattern must have a slot for every radical,
                # surface word must contain root letters in order, and CAMeL must confirm root.
                distractor_a = None
                radicals = root.split(".")
                shuffled_pats = list(top_patterns)
                random.shuffle(shuffled_pats)
                for cand_pat in shuffled_pats:
                    if cand_pat == unv_pat:
                        continue
                    if not all(str(k) in cand_pat for k in range(1, len(radicals) + 1)):
                        continue
                    cand_w = reconstruct_surface_from_rp(prc, root, cand_pat, enc)
                    if cand_w == target_w or cand_w not in train_words:
                        continue
                    # Subsequence check: distractor (a) must contain root letters in order
                    c_idx = 0
                    has_root_seq = True
                    for rc in radicals:
                        found = cand_w.find(rc, c_idx)
                        if found == -1:
                            has_root_seq = False
                            break
                        c_idx = found + 1
                    if not has_root_seq:
                        continue
                    # CAMeL root confirmation
                    c_res = mle.disambiguate([cand_w])
                    c_best = c_res[0].analyses[0].analysis if (c_res and c_res[0].analyses) else None
                    if c_best and c_best.get("root") == root:
                        distractor_a = cand_w
                        break

                if not distractor_a:
                    dropped_counts["no_distractor_a"] += 1
                    continue

                # Generate Distractor (b): same pattern, different common root
                # Audit fix: candidate word must NOT contain target root letters in order,
                # and CAMeL must confirm its root is cand_r (not target root).
                distractor_b = None
                shuffled_roots = list(top_roots)
                random.shuffle(shuffled_roots)
                for cand_r in shuffled_roots:
                    if cand_r == root or len(cand_r.split(".")) != len(root.split(".")):
                        continue
                    cand_w = reconstruct_surface_from_rp(prc, cand_r, unv_pat, enc)
                    if cand_w == target_w or cand_w not in train_words:
                        continue
                    # Subsequence check: must NOT contain target root letters in order
                    c_idx = 0
                    has_target_root_seq = True
                    for rc in root.split("."):
                        found = cand_w.find(rc, c_idx)
                        if found == -1:
                            has_target_root_seq = False
                            break
                        c_idx = found + 1
                    if has_target_root_seq:
                        continue
                    # CAMeL confirmation
                    c_res = mle.disambiguate([cand_w])
                    c_best = c_res[0].analyses[0].analysis if (c_res and c_res[0].analyses) else None
                    if c_best and c_best.get("root") == cand_r and c_best.get("root") != root:
                        distractor_b = cand_w
                        break

                if not distractor_b:
                    dropped_counts["no_distractor_b"] += 1
                    continue

                # Generate Distractor (c): fake root on target's pattern (0 in train)
                distractor_c = None
                for fake_r in candidate_fake_roots:
                    if len(fake_r.split(".")) != len(root.split(".")):
                        continue
                    cand_w = reconstruct_surface_from_rp(prc, fake_r, unv_pat, enc)
                    if cand_w not in train_words:
                        distractor_c = cand_w
                        break

                if not distractor_c:
                    dropped_counts["no_distractor_c"] += 1
                    continue

                # Success: keep item
                seen_target_pairs.add(pair_key)
                items.append(
                    {
                        "sentence": clean_line,
                        "target_word": target_w,
                        "target_idx": target_idx,
                        "root": root,
                        "pattern": unv_pat,
                        "distractor_a_same_root": distractor_a,
                        "distractor_b_same_pattern": distractor_b,
                        "distractor_c_fake_root": distractor_c,
                    }
                )
                break  # Only one target per sentence

            if len(items) >= max_items:
                break

    logging.info("Generated %d minimal-pair items (dropped: %s)", len(items), dict(dropped_counts))

    # Save to jsonl
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Saved %s", out_jsonl)

    # Save 50-item sample TSV for Ismail
    out_tsv_50.parent.mkdir(parents=True, exist_ok=True)
    sample_50 = items[:50]
    with open(out_tsv_50, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["target", "distractor_a", "distractor_b", "distractor_c", "target_root", "target_pattern", "sentence", "ok_yes_no"])
        for it in sample_50:
            writer.writerow(
                [
                    it["target_word"],
                    it["distractor_a_same_root"],
                    it["distractor_b_same_pattern"],
                    it["distractor_c_fake_root"],
                    it["root"],
                    it["pattern"],
                    it["sentence"],
                    "",  # ok_yes_no for Ismail to fill
                ]
            )
    logging.info("Saved 50-item check sample to %s", out_tsv_50)

    return len(items)


def main():
    parser = argparse.ArgumentParser(description="Build Root x Pattern minimal pairs.")
    parser.add_argument("--dev-path", type=Path, default=Path("projects/arabic-lm/data/splits/dev_wiki.txt"))
    parser.add_argument("--census-path", type=Path, default=Path("projects/arabic-lm/data/census_full.json"))
    parser.add_argument("--rp-dir", type=Path, default=Path("projects/arabic-lm/data/tokenizers/rp_tokenizer"))
    parser.add_argument("--train-wiki", type=Path, default=Path("projects/arabic-lm/data/splits/train_wiki.txt"))
    parser.add_argument("--train-tashkeela", type=Path, default=Path("projects/arabic-lm/data/splits/train_tashkeela.txt"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("projects/arabic-lm/data/gold/rp_pairs_dev_v2.jsonl"))
    parser.add_argument("--out-tsv", type=Path, default=Path("projects/arabic-lm/data/gold/rp_pairs_check_50_v2.tsv"))
    parser.add_argument("--max-items", type=int, default=1000)
    args = parser.parse_args()

    count = build_rp_pairs(
        dev_path=args.dev_path,
        census_path=args.census_path,
        rp_tok_dir=args.rp_dir,
        train_paths=[args.train_wiki, args.train_tashkeela],
        out_jsonl=args.out_jsonl,
        out_tsv_50=args.out_tsv,
        max_items=args.max_items,
    )
    print(f"Total minimal pairs built: {count}")


if __name__ == "__main__":
    main()
