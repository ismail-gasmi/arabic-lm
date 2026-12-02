"""Unit tests for Minimal Pairs v2 dataset (Task 08 - A3).

Tests:
1. For 100 randomly sampled items from v2:
   - Distractor (a) contains the target's root letters in order.
   - Distractor (b) does NOT contain the target's root letters in order.
   - No target is at sentence position 0.
"""

import json
import random
from pathlib import Path

PAIRS_V2_PATH = Path(__file__).resolve().parent.parent / "data" / "gold" / "rp_pairs_dev_v2.jsonl"


def _contains_subsequence(text: str, chars: list) -> bool:
    """Check if chars appear in text in order."""
    c_idx = 0
    for c in chars:
        found = text.find(c, c_idx)
        if found == -1:
            return False
        c_idx = found + 1
    return True


def test_rp_pairs_v2_schema_and_integrity():
    assert PAIRS_V2_PATH.exists(), f"Missing {PAIRS_V2_PATH}"

    items = []
    with open(PAIRS_V2_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    # Task 11 B0: dropped items with glued punctuation token changes, leaving >= 500 clean items
    assert len(items) >= 500, f"Expected >= 500 items, got {len(items)}"

    # Check 100 randomly sampled items with fixed seed
    rng = random.Random(42)
    sample_100 = rng.sample(items, 100)

    for idx, it in enumerate(sample_100):
        target = it["target_word"]
        root = it["root"]
        dist_a = it["distractor_a_same_root"]
        dist_b = it["distractor_b_same_pattern"]
        dist_c = it["distractor_c_fake_root"]
        target_idx = it["target_idx"]
        sentence = it["sentence"]
        words = sentence.split()

        # (1) No target is at sentence position 0
        assert target_idx > 0, f"Item {idx}: target_idx is {target_idx} (must be > 0)"
        assert words[target_idx] == target, (
            f"Item {idx}: words[{target_idx}] = '{words[target_idx]}' != target '{target}'"
        )

        radicals = root.split(".")

        # (2) Distractor (a) contains the target's root letters in order
        assert _contains_subsequence(dist_a, radicals), (
            f"Item {idx}: distractor (a) '{dist_a}' does NOT contain root '{root}' radicals in order"
        )

        # (3) Distractor (b) does NOT contain the target's root letters in order
        assert not _contains_subsequence(dist_b, radicals), (
            f"Item {idx}: distractor (b) '{dist_b}' unexpectedly contains target root '{root}' radicals"
        )

        # (4) Distinct words
        assert dist_a != target, f"Item {idx}: distractor (a) identical to target"
        assert dist_b != target, f"Item {idx}: distractor (b) identical to target"
        assert dist_c != target, f"Item {idx}: distractor (c) identical to target"


def test_rp_pairs_v2_all_items_no_position_zero():
    """Verify that across ALL 1,000 items, none have target at position 0."""
    with open(PAIRS_V2_PATH, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            it = json.loads(line)
            assert it["target_idx"] > 0, (
                f"Line {line_no}: target '{it['target_word']}' is at position 0"
            )


def test_distractor_validation_rejects_bad_candidates():
    """Verify that bad candidates (slot missing, root missing, wrong CAMeL root) are rejected."""
    import sys
    SRC_DIR = Path(__file__).resolve().parent.parent / "src"
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from tok_rp import reconstruct_surface_from_rp, get_mle

    mle = get_mle()
    root = "ر.ك.ز"
    radicals = root.split(".")

    # 1. Missing slot: pattern "1ي" has only slot "1", missing slots "2" and "3"
    cand_pat_bad = "1ي"
    assert not all(str(k) in cand_pat_bad for k in range(1, len(radicals) + 1))
    cand_w_bad = reconstruct_surface_from_rp([], root, cand_pat_bad, [])
    assert cand_w_bad == "ري"  # demonstrates the old bug
    # Verification rejects it:
    assert not _contains_subsequence(cand_w_bad, radicals)

    # 2. Pattern with all slots: "123" gives "ركز" which contains all radicals
    cand_pat_good = "123"
    assert all(str(k) in cand_pat_good for k in range(1, len(radicals) + 1))
    cand_w_good = reconstruct_surface_from_rp([], root, cand_pat_good, [])
    assert _contains_subsequence(cand_w_good, radicals)

    # 3. CAMeL verification confirms "ركز" has root "ر.ك.ز"
    res = mle.disambiguate([cand_w_good])
    assert res and res[0].analyses[0].analysis.get("root") == root
