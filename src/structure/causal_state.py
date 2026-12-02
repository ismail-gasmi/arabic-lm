"""Causal Grammar State Machine and Auxiliary Target Generator (Task 11 B1).

Implements:
1. STATE (input): A strictly causal left-to-right state machine operating over words read so far.
   Predicting word t may only use words before t (positions < t).
   Emits:
   - state_id in [0, NUM_STATES - 1]
   - tool_id in [0, NUM_TOOLS - 1]

   States:
   - clause_start: Initial position or after a clausal connector / sentence boundary
   - after_jar: A preposition was read; a genitive noun (مجرور) is due
   - after_inna: An inna-class sister was read; an accusative noun (منصوب) is due
   - after_nasb_tool: A subjunctive particle was read; an imperfect verb is due
   - after_jazm_tool: A jussive particle was read; an imperfect verb is due
   - after_bare_noun: An indefinite bare noun was read; an idafa complement or naat may follow
   - after_al_noun: A definite noun with ال was read; an agreed naat with ال may follow
   - after_verb: A verb was read; an agent / subject (فاعل) is due
   - default: General neutral state

2. AUX (extra training target): Labels produced with full context for the next word:
   - word_class: grammatical POS class (noun, verb, adj, prep, etc.)
   - decided_case: 0: none, 1: gen, 2: acc
   - segment_role: 0: none, 1: jar_object, 2: mudaf_ilayh, 3: naat, 4: inna_ism, 5: verb_subj, 6: verb_juss
"""

from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import PUNCT_SPLIT_REGEX, SENT_DELIMS
from transforms import remove_marks

# State Definitions
STATES = [
    "clause_start",       # 0
    "after_jar",           # 1
    "after_inna",          # 2
    "after_nasb_tool",     # 3
    "after_jazm_tool",     # 4
    "after_bare_noun",     # 5
    "after_al_noun",       # 6
    "after_verb",          # 7
    "default",             # 8
]
STATE_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(STATES)}
NUM_STATES: int = len(STATES)

# Tool Vocabulary (canonical tools and connectors)
TOOLS = [
    "[NONE]",
    # Prepositions
    "في", "من", "إلى", "الى", "على", "عن", "مع", "حتى", "خلال", "نحو",
    "دون", "بين", "تحت", "فوق", "أمام", "امام", "خلف", "بعد", "قبل",
    "ب", "ل", "ك",
    # Inna sisters
    "إن", "إنّ", "أن", "أنّ", "كأن", "كأنّ", "لكن", "لكنّ", "ليت", "لعل",
    # Nasb tools
    "لن", "كي", "لكي",
    # Jazm tools
    "لم", "لما", "لمّا",
    # Connectors
    "و", "ف", "ثم", "أو", "أم", "بل", "حيث", "إذا", "إذ", "بينما", "عندما",
]
TOOL_TO_ID: Dict[str, int] = {t: i for i, s in enumerate(TOOLS) for t in [s]}
NUM_TOOLS: int = len(TOOLS)

# Word lists for quick causal classification
JAR_PREPOSITIONS: Set[str] = {
    "في", "من", "إلى", "الى", "على", "عن", "مع", "حتى", "خلال", "نحو",
    "دون", "بين", "تحت", "فوق", "أمام", "امام", "خلف", "بعد", "قبل",
    "لدى", "عند", "ضد", "حول", "إثر", "اثر", "منذ", "مذ",
}
INNA_SISTERS: Set[str] = {
    "إن", "إنّ", "أن", "أنّ", "كأن", "كأنّ", "لكن", "لكنّ", "ليت", "لعل", "لعلّ", "ليتما", "لعلما",
}
NASB_TOOLS: Set[str] = {
    "أن", "أنْ", "لن", "كي", "لكي", "حتى",
}
JAZM_TOOLS: Set[str] = {
    "لم", "لما", "لمّا",
}
CLAUSE_CONNECTORS: Set[str] = {
    "و", "ف", "ثم", "أو", "أم", "بل", "حيث", "إذا", "إذ", "بينما", "عندما", "حين", "لأن", "لو", "لولا",
}

# AUX Target Label Mappings
WORD_CLASS_MAP = {
    "none": 0,
    "noun": 1,
    "adj": 2,
    "verb": 3,
    "prep": 4,
    "pron": 5,
    "conj": 6,
    "part": 7,
    "adv": 8,
    "punc": 9,
    "other": 10,
}

CASE_MAP = {
    "none": 0,
    "gen": 1,
    "acc": 2,
    "nom": 3,
}

ROLE_MAP = {
    "none": 0,
    "jar_object": 1,
    "mudaf_ilayh": 2,
    "naat": 3,
    "inna_ism": 4,
    "verb_subj": 5,
    "verb_juss": 6,
}


class CausalGrammarStateMachine:
    """Strictly causal grammar state tracker.
    
    Given a list of words [w_0, w_1, ..., w_{N-1}], computes for every index t in [0, N]:
    the grammar state BEFORE word t is observed.
    
    Causality Invariant:
    state_at(t) depends strictly and solely on words [w_0, ..., w_{t-1}].
    Any modification to words at indices >= t has zero effect on state_at(t).
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.current_state = "clause_start"
        self.last_tool = "[NONE]"

    def step(self, prev_word: str) -> Tuple[str, str]:
        """Observe prev_word and transition to the next state (the state before the next word)."""
        w = remove_marks(prev_word).replace("ٱ", "ا").strip()

        # Sentence delimiter resets to clause_start
        if w in SENT_DELIMS:
            self.current_state = "clause_start"
            self.last_tool = "[NONE]"
            return self.current_state, self.last_tool

        # Connectors
        if w in CLAUSE_CONNECTORS:
            self.current_state = "clause_start"
            self.last_tool = w if w in TOOL_TO_ID else "[NONE]"
            return self.current_state, self.last_tool

        # Prepositions
        if w in JAR_PREPOSITIONS:
            self.current_state = "after_jar"
            self.last_tool = w if w in TOOL_TO_ID else "[NONE]"
            return self.current_state, self.last_tool

        # Inna sisters
        if w in INNA_SISTERS:
            self.current_state = "after_inna"
            self.last_tool = w if w in TOOL_TO_ID else "[NONE]"
            return self.current_state, self.last_tool

        # Subjunctive verbal tools
        if w in NASB_TOOLS:
            self.current_state = "after_nasb_tool"
            self.last_tool = w if w in TOOL_TO_ID else "[NONE]"
            return self.current_state, self.last_tool

        # Jussive verbal tools
        if w in JAZM_TOOLS:
            self.current_state = "after_jazm_tool"
            self.last_tool = w if w in TOOL_TO_ID else "[NONE]"
            return self.current_state, self.last_tool

        # Attached prepositions: بـ / لـ / كـ attached to definite/indefinite noun
        if (w.startswith("ب") or w.startswith("ل") or w.startswith("ك")) and len(w) >= 3:
            # If word itself was a prepositional phrase, the state after it is either after_al_noun or default
            if w.startswith("بال") or w.startswith("لل") or w.startswith("كال"):
                self.current_state = "after_al_noun"
                return self.current_state, self.last_tool

        # Check verbal features (prefix / pattern / common prefixes)
        # Imperfect verb prefix check: ي/ت/ن/أ + 3 radicals
        if len(w) >= 4 and (w.startswith("ي") or w.startswith("ت") or w.startswith("ن") or w.startswith("أ")) and not w.startswith("ال"):
            # Potential verb
            self.current_state = "after_verb"
            return self.current_state, self.last_tool

        # Noun with ال
        if w.startswith("ال") and len(w) >= 3:
            self.current_state = "after_al_noun"
            return self.current_state, self.last_tool

        # Bare noun: words without ال that are non-punctuation
        if len(w) >= 2 and not w in PUNCT_SPLIT_REGEX.pattern:
            self.current_state = "after_bare_noun"
            return self.current_state, self.last_tool

        # Default fallback
        self.current_state = "default"
        return self.current_state, self.last_tool


def compute_causal_states(words: List[str]) -> List[Tuple[int, int]]:
    """Compute causal (state_id, tool_id) tuples for every word position t in [0, len(words) - 1].
    
    Position t receives the grammar state resulting from words 0 .. t-1.
    Position 0 always receives (STATE_TO_ID['clause_start'], TOOL_TO_ID['[NONE]']).
    """
    sm = CausalGrammarStateMachine()
    results: List[Tuple[int, int]] = []

    # Position 0
    results.append((STATE_TO_ID[sm.current_state], TOOL_TO_ID[sm.last_tool]))

    # Subsequent positions
    for t in range(len(words) - 1):
        state, tool = sm.step(words[t])
        s_id = STATE_TO_ID.get(state, STATE_TO_ID["default"])
        t_id = TOOL_TO_ID.get(tool, 0)
        results.append((s_id, t_id))

    return results


def compute_causal_state_names(words: List[str]) -> List[Tuple[str, str]]:
    """Return readable state names and tool names for debugging."""
    sm = CausalGrammarStateMachine()
    results = [(sm.current_state, sm.last_tool)]
    for t in range(len(words) - 1):
        s, tool = sm.step(words[t])
        results.append((s, tool))
    return results
