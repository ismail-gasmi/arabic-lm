"""
Unit tests for Real Paragraph Stores (Task 19 Step S2).

Tests:
1. Partition invariant on real paragraphs: every single word belongs to a record or undecided.
2. Entity merging rule: mentions merged only when root and lemma are identical.
3. Unlinked pronoun rule: pronouns are not merged into nominal entities.
4. Grammar vs Meaning role separation on real passive sentences.
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import parse_ud_conllu
from store.builder import StoreBuilder
from store.validator import validate_store

DEV_CONLLU = Path(__file__).resolve().parent.parent / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"


@pytest.fixture(scope="module")
def builder():
    return StoreBuilder()


def test_padt_paragraphs_partition_invariant(builder):
    sents = parse_ud_conllu(DEV_CONLLU)
    # Test on first 10 paragraphs
    para_map = {}
    for s in sents:
        meta = s.get("meta", {})
        pid = meta.get("newpar id") or meta.get("sent_id", "").split("u")[0]
        para_map.setdefault(pid, []).append(s)
        if len(para_map) >= 10:
            break

    for pid, p_sents in para_map.items():
        store = builder.build_paragraph_store(p_sents, paragraph_id=pid, is_ud=True)
        assert store.metadata["partition_verified"] is True
        total_w = store.metadata["total_words"]
        assigned_w = store.metadata["words_assigned_to_records"]
        undecided_w = store.metadata["words_in_undecided"]
        assert assigned_w + undecided_w == total_w
        # Validate against schema
        validate_store(store.to_dict())


def test_entity_merging_identical_root_and_lemma(builder):
    # Two sentences referring to the same entity with same root and lemma (الكاتب)
    sents = [
        "كتب الكاتب الرسالة.",
        "قرأ الكاتب الكتاب.",
    ]
    store = builder.build_paragraph_store(sents, paragraph_id="test_merge_01")
    validate_store(store.to_dict())

    # Find الكاتب entity
    katib_ents = [e for e in store.entities if "كاتب" in e.lemma or "الكاتب" in e.head_word]
    assert len(katib_ents) == 1, "Expected identical root+lemma mentions to merge into single EntityRecord"
    assert len(katib_ents[0].mentions) >= 2


def test_entity_separation_different_lemmas_same_root(builder):
    # Two words with same root but different lemmas: كاتب (writer) vs كتاب (book) vs مكتبة (library)
    sents = [
        "كتب الكاتب كتابا في المكتبة.",
    ]
    store = builder.build_paragraph_store(sents, paragraph_id="test_sep_01")
    validate_store(store.to_dict())

    # Check distinct entities for distinct lemmas
    lemmas = [e.lemma for e in store.entities]
    # Root ك.ت.ب should have distinct entities for distinct lemmas
    ktb_ents = [e for e in store.entities if e.root == "ك.ت.ب"]
    assert len(ktb_ents) >= 2, "Expected distinct entities for distinct lemmas with same root"
