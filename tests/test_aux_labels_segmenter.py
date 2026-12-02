"""
Unit tests for Task 11 R3: AUX labels from frozen full-context segmenter (commit 42a46aa).

Verifies:
1. For 200 random training words sampled from the 5M training split, the loaded precomputed labels
   equal a fresh call to the frozen StructureSegmenter and CAMeL top analysis.
2. The prefix heuristics are completely replaced by structural rules.
3. Edge case tests for jar, idafa, naat, inna, and verbal subjunctive/jussive tools.
"""

import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import build_sentence_aware_windows
from precompute_aux_labels import extract_aux_labels_for_window
from structure.causal_state import CASE_MAP, ROLE_MAP, WORD_CLASS_MAP
from structure.segmenter import StructureSegmenter


@pytest.fixture(scope="module")
def segmenter():
    return StructureSegmenter()


def test_segmenter_structural_relations(segmenter):
    """Test that individual structural constructions yield exact expected AUX labels."""
    # 1. Jar and Majrur: في البيتِ
    win1 = ["في", "البيت"]
    classes, cases, roles = extract_aux_labels_for_window(win1, segmenter)
    assert classes[0] == WORD_CLASS_MAP["prep"]
    assert classes[1] == WORD_CLASS_MAP["noun"]
    assert cases[1] == CASE_MAP["gen"]
    assert roles[1] == ROLE_MAP["jar_object"]

    # 2. Idafa construct: كتاب الطالب
    win2 = ["كتاب", "الطالب"]
    classes2, cases2, roles2 = extract_aux_labels_for_window(win2, segmenter)
    assert classes2[0] == WORD_CLASS_MAP["noun"]
    assert classes2[1] == WORD_CLASS_MAP["noun"]
    assert cases2[1] == CASE_MAP["gen"]
    assert roles2[1] == ROLE_MAP["mudaf_ilayh"]

    # 3. Naat agreement: البيت الكبير
    win3 = ["البيت", "الكبير"]
    classes3, cases3, roles3 = extract_aux_labels_for_window(win3, segmenter)
    assert classes3[0] == WORD_CLASS_MAP["noun"]
    assert classes3[1] == WORD_CLASS_MAP["adj"]
    assert roles3[1] == ROLE_MAP["naat"]

    # 4. Inna and its ism: إن العلم مفيد
    win4 = ["إن", "العلم", "مفيد"]
    classes4, cases4, roles4 = extract_aux_labels_for_window(win4, segmenter)
    assert classes4[1] == WORD_CLASS_MAP["noun"]
    assert cases4[1] == CASE_MAP["acc"]
    assert roles4[1] == ROLE_MAP["inna_ism"]

    # 5. Verbal subjunctive: لن يذهب
    win5 = ["لن", "يذهب"]
    classes5, cases5, roles5 = extract_aux_labels_for_window(win5, segmenter)
    assert classes5[0] == WORD_CLASS_MAP["part"]
    assert classes5[1] == WORD_CLASS_MAP["verb"]
    assert roles5[1] == ROLE_MAP["verb_subj"]

    # 6. Verbal jussive: لم يحضر
    win6 = ["لم", "يحضر"]
    classes6, cases6, roles6 = extract_aux_labels_for_window(win6, segmenter)
    assert classes6[0] == WORD_CLASS_MAP["part"]
    assert classes6[1] == WORD_CLASS_MAP["verb"]
    assert roles6[1] == ROLE_MAP["verb_juss"]


def test_200_random_training_words_match_fresh_call(segmenter):
    """
    Mandatory Gate for R3:
    For 200 random training words from the 5M training windows, the loaded precomputed label
    strictly equals a fresh segmenter call.
    """
    aux_file = PROJECT_DIR / "data" / "precomputed" / "train_wiki_5m_aux_labels.pt"
    if not aux_file.exists():
        pytest.skip(f"Precomputed AUX labels file not yet created at {aux_file}. Run precompute_aux_labels.py first.")

    payload = torch.load(str(aux_file), map_location="cpu")
    cached_windows = payload["windows"]

    train_corpus = PROJECT_DIR / "data" / "splits" / "train_wiki.txt"
    windows, total_words = build_sentence_aware_windows(str(train_corpus), max_words=5000000, window_size=128)
    assert len(windows) == len(cached_windows), f"Window count mismatch: {len(windows)} vs {len(cached_windows)}"

    # Sample 200 random (win_idx, word_idx) locations across the entire corpus
    rng = random.Random(42)
    sample_indices = []
    for _ in range(200):
        win_idx = rng.randint(0, len(windows) - 1)
        word_idx = rng.randint(0, len(windows[win_idx]) - 1)
        sample_indices.append((win_idx, word_idx))

    # Evaluate unique windows fresh
    unique_win_indices = sorted(list(set(w_idx for w_idx, _ in sample_indices)))
    fresh_cache = {}
    for w_idx in unique_win_indices:
        win = windows[w_idx]
        fresh_classes, fresh_cases, fresh_roles = extract_aux_labels_for_window(win, segmenter)
        fresh_cache[w_idx] = (fresh_classes, fresh_cases, fresh_roles)

    # Verify each of the 200 sampled words
    for win_idx, word_idx in sample_indices:
        fresh_cls, fresh_case, fresh_role = fresh_cache[win_idx]
        c_win = cached_windows[win_idx]

        loaded_cls = int(c_win["classes"][word_idx])
        loaded_case = int(c_win["cases"][word_idx])
        loaded_role = int(c_win["roles"][word_idx])

        assert loaded_cls == fresh_cls[word_idx], (
            f"Word class mismatch at win {win_idx}, word {word_idx} ('{windows[win_idx][word_idx]}'): "
            f"loaded {loaded_cls} vs fresh {fresh_cls[word_idx]}"
        )
        assert loaded_case == fresh_case[word_idx], (
            f"Case mismatch at win {win_idx}, word {word_idx} ('{windows[win_idx][word_idx]}'): "
            f"loaded {loaded_case} vs fresh {fresh_case[word_idx]}"
        )
        assert loaded_role == fresh_role[word_idx], (
            f"Role mismatch at win {win_idx}, word {word_idx} ('{windows[win_idx][word_idx]}'): "
            f"loaded {loaded_role} vs fresh {fresh_role[word_idx]}"
        )
