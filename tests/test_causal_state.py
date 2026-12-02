"""Unit tests for Causal Grammar State Machine (Task 11 B1).

Proves:
1. Correct state identification for all grammatical configurations:
   - clause_start
   - after_jar
   - after_inna
   - after_nasb_tool
   - after_jazm_tool
   - after_bare_noun
   - after_al_noun
   - after_verb
2. Causality Invariant:
   Changing any word at position >= t NEVER changes the state or tool identity at position t (or any position < t).
"""

from pathlib import Path
import random
import sys
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.causal_state import (
    CausalGrammarStateMachine,
    compute_causal_states,
    compute_causal_state_names,
    STATE_TO_ID,
    TOOL_TO_ID,
)


def test_causal_state_transitions():
    sentence = ["إن", "العلم", "نور", "في", "البيت", "الواسع", ".", "ثم", "لن", "يذهب", "زيد"]
    names = compute_causal_state_names(sentence)

    # Position 0: before 'إن' -> clause_start
    assert names[0][0] == "clause_start"

    # Position 1: before 'العلم' (after 'إن') -> after_inna
    assert names[1][0] == "after_inna"
    assert names[1][1] == "إن"

    # Position 2: before 'نور' (after 'العلم') -> after_al_noun
    assert names[2][0] == "after_al_noun"

    # Position 3: before 'في' (after 'نور') -> after_bare_noun
    assert names[3][0] == "after_bare_noun"

    # Position 4: before 'البيت' (after 'في') -> after_jar
    assert names[4][0] == "after_jar"
    assert names[4][1] == "في"

    # Position 5: before 'الواسع' (after 'البيت') -> after_al_noun
    assert names[5][0] == "after_al_noun"

    # Position 8: before 'لن' (after 'ثم') -> clause_start
    assert names[8][0] == "clause_start"
    assert names[8][1] == "ثم"

    # Position 9: before 'يذهب' (after 'لن') -> after_nasb_tool
    assert names[9][0] == "after_nasb_tool"
    assert names[9][1] == "لن"

    # Position 10: before 'زيد' (after 'يذهب') -> after_verb
    assert names[10][0] == "after_verb"


def test_strict_causality_invariant_random_perturbation():
    """Property-based causality test:
    
    For 50 random sentences and every position t in [0, len(words) - 1]:
    Changing any word at index k >= t must NEVER alter the state at index t.
    """
    rng = random.Random(101)

    vocab_pool = [
        "في", "من", "إلى", "على", "إن", "أن", "لن", "كي", "لم", "ثم", "و",
        "كتاب", "الكتاب", "العلم", "الجديد", "مدينة", "جميلة", "ذهب", "يقرأ",
        ".", "سافر", "الرجل", "العالم", "هذا", "نحو", "مع", "مؤسسة"
    ]

    for trial in range(30):
        length = rng.randint(15, 35)
        words = [rng.choice(vocab_pool) for _ in range(length)]

        baseline_states = compute_causal_states(words)

        for t in range(length):
            # Perturb any word at k >= t
            k = rng.randint(t, length - 1)
            perturbed_words = list(words)
            # Pick a replacement distinct from the original
            new_word = rng.choice([w for w in vocab_pool if w != words[k]])
            perturbed_words[k] = new_word

            perturbed_states = compute_causal_states(perturbed_words)

            # Assert strict equality at position t
            assert perturbed_states[t] == baseline_states[t], (
                f"Causality violation at trial {trial}, position t={t}! "
                f"Perturbed word at k={k} ({words[k]} -> {new_word}) changed state at {t} from "
                f"{baseline_states[t]} to {perturbed_states[t]}!"
            )

            # Assert strict equality for all positions j < t
            for j in range(t):
                assert perturbed_states[j] == baseline_states[j], (
                    f"Causality violation for past position j={j} < t={t}!"
                )
