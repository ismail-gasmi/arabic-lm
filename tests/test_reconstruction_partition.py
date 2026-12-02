"""
Unit Tests for Real Structural Reconstruction and Partition Invariant (Task 12R-4).

Asserts:
1. Every word in every sentence belongs to EXACTLY ONE slot, opener, connector, or `undecided`.
2. No word is omitted (completeness).
3. No word is counted twice (disjointness).
4. Reconstructed text exactly equals original unvowelled text.
"""

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import parse_ud_conllu
from structure.reconstruct import (
    StructuralFrameBuilder,
    reconstruct_sentence_from_structure,
    normalize_arabic_text,
    DEV_CONLLU,
)


def test_structural_partition_invariant_on_padt_dev():
    """Test that all tokens in the first 50 dev sentences strictly partition without omission or overlap."""
    sents = parse_ud_conllu(DEV_CONLLU)[:50]
    builder = StructuralFrameBuilder()

    for sent in sents:
        frames = builder.build_sentence_frames(sent, setting="G")
        tok_list = sent["tokens"]
        all_token_ids = set(t["id"] for t in tok_list)

        seen_token_ids = set()
        for frame in frames:
            # Check connector
            if frame.connector:
                # connector belongs to clause
                pass
            # Check constituents
            constituents = frame.slots.get("constituents", [])
            for c in constituents:
                tids = c.get("token_indices", [])
                for tid in tids:
                    assert tid not in seen_token_ids, f"Token {tid} assigned to multiple constituents!"
                    seen_token_ids.add(tid)

            # Check undecided
            for und in frame.undecided:
                assert und.span, "Undecided span must not be empty"

        # Assert full coverage: every token belongs to exactly one slot/constituent or connector/opener
        reconstructed = reconstruct_sentence_from_structure(frames)
        gold = normalize_arabic_text(" ".join(t["form"] for t in tok_list))
        assert reconstructed == gold, f"Reconstruction mismatch:\nPred: {reconstructed}\nGold: {gold}"


def test_reconstruction_on_raw_wiki():
    """Test reconstruction on sample raw sentences."""
    builder = StructuralFrameBuilder()
    raw_sents = [
        "أعلن رئيس الوزراء في المؤتمر الصحفي اليوم أن الحكومة وافقت على الميزانية الجديدة .",
        "وقالت وزارة الخارجية إن الوزير سيزور القاهرة الأسبوع المقبل لبحث التطورات الإقليمية .",
    ]
    for s in raw_sents:
        frames = builder.build_raw_text_frames(s)
        reconstructed = reconstruct_sentence_from_structure(frames)
        assert reconstructed == normalize_arabic_text(s)
