"""Calculate the share of distinct vowelled stem patterns associated with weak roots.

Task 03 - T1 Step 4:
In Tashkeela census (1M words), what share of distinct vowelled stem patterns
come from roots containing a weak radical (#, و, ي)?
"""

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from camel_tools.utils.dediac import dediac_ar

from morph import analyses_compatible_with_diacritics, analyze_word
from stem_pattern import extract_stem_pattern

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

WEAK_RADICALS = set(["#", "و", "ي", "ى", "ء", "أ", "إ", "آ", "ؤ", "ئ"])


def is_weak_root(root: str) -> bool:
    """Return True if any radical in the root is a weak radical or defective placeholder."""
    radicals = root.split(".")
    return any(r in WEAK_RADICALS or any(c in WEAK_RADICALS for c in r) for r in radicals)


def measure_weak_pattern_share(
    corpus_path: Path,
    max_words: int = 1000000,
) -> Dict[str, Any]:
    logging.info("Measuring weak root pattern share on %s (max_words=%d)...", corpus_path, max_words)
    pattern_to_roots: Dict[str, Set[str]] = defaultdict(set)
    pattern_counts: Dict[str, int] = defaultdict(int)
    total_tokens_read = 0

    word_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}

    start_time = time.time()
    last_log = time.time()

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            for w in line.strip().split():
                if not w:
                    continue
                total_tokens_read += 1

                if w not in word_cache:
                    ans = analyze_word(w)
                    if ans:
                        filtered = analyses_compatible_with_diacritics(w, ans)
                        best = filtered[0] if filtered else ans[0]
                        r_val = best.get("root")
                        pos = best.get("pos", "")
                        is_part = pos.startswith(("prep", "conj", "pron", "part", "sub_conj", "interj", "digit"))
                        if r_val and not is_part and len(r_val.split(".")) in (3, 4) and not r_val.startswith("NTWS"):
                            r, pat, _, _ = extract_stem_pattern(best)
                            word_cache[w] = (r, pat)
                        else:
                            word_cache[w] = (None, None)
                    else:
                        word_cache[w] = (None, None)

                r, pat = word_cache[w]
                if r and pat:
                    pattern_to_roots[pat].add(r)
                    pattern_counts[pat] += 1

                if total_tokens_read >= max_words:
                    break
            if total_tokens_read >= max_words:
                break

            if time.time() - last_log > 30:
                logging.info("Processed %d / %d words (%.1f%%)...", total_tokens_read, max_words, total_tokens_read / max_words * 100)
                last_log = time.time()

    elapsed = time.time() - start_time
    total_distinct_patterns = len(pattern_to_roots)

    # Patterns co-occurring with at least one weak root
    weak_patterns = {
        p for p, roots in pattern_to_roots.items() if any(is_weak_root(r) for r in roots)
    }
    # Patterns that ONLY appear with weak roots
    purely_weak_patterns = {
        p for p, roots in pattern_to_roots.items() if all(is_weak_root(r) for r in roots)
    }
    # Patterns that appear with sound roots
    sound_patterns = {
        p for p, roots in pattern_to_roots.items() if any(not is_weak_root(r) for r in roots)
    }
    # Patterns that ONLY appear with sound roots
    purely_sound_patterns = {
        p for p, roots in pattern_to_roots.items() if all(not is_weak_root(r) for r in roots)
    }

    weak_share_pct = round(len(weak_patterns) / total_distinct_patterns * 100, 2) if total_distinct_patterns > 0 else 0.0
    purely_weak_pct = round(len(purely_weak_patterns) / total_distinct_patterns * 100, 2) if total_distinct_patterns > 0 else 0.0

    logging.info("Total tokens read: %d in %.2fs", total_tokens_read, elapsed)
    logging.info("Total distinct vowelled stem patterns: %d", total_distinct_patterns)
    logging.info("Patterns co-occurring with weak roots: %d (%.2f%%)", len(weak_patterns), weak_share_pct)
    logging.info("Patterns exclusively occurring with weak roots: %d (%.2f%%)", len(purely_weak_patterns), purely_weak_pct)

    return {
        "corpus": corpus_path.name,
        "tokens_read": total_tokens_read,
        "elapsed_seconds": round(elapsed, 2),
        "total_distinct_vowelled_patterns": total_distinct_patterns,
        "patterns_cooccurring_with_weak_roots": len(weak_patterns),
        "weak_patterns_pct": weak_share_pct,
        "patterns_exclusively_weak": len(purely_weak_patterns),
        "purely_weak_patterns_pct": purely_weak_pct,
        "patterns_cooccurring_with_sound_roots": len(sound_patterns),
        "patterns_exclusively_sound": len(purely_sound_patterns),
    }


if __name__ == "__main__":
    import sys
    corpus = Path("projects/arabic-lm/data/splits/train_tashkeela.txt")
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1000000
    res = measure_weak_pattern_share(corpus, max_words=limit)
    out_file = Path("projects/arabic-lm/results/weak_pattern_share.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, indent=2))
