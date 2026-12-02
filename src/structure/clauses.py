"""
Rule-based Clause Splitter for Arabic Text.

Implements Task 10 Step E4:
  - Splitting sentences into clauses over morphological word analyses (Setting G and Setting C)
  - Hard punctuation boundaries: . ؟ ! ؛ :
  - Soft punctuation boundary: ، (when followed by connector, verb, or pronoun)
  - Conjunctions (و، ف، ثم، أو، أم، بل، لكن، حتى): distinguishing clause-level from phrase-level
  - Subordinating connectors and compound particles (بعد أن، قبل أن، إلا أن، حيث، كما، لأن، إذا...)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.segmenter import strip_diacritics

HARD_PUNCT: Set[str] = {".", "؟", "!", "؛", ":", "…"}
SOFT_PUNCT: Set[str] = {"،", ","}
QUOTE_PUNCT: Set[str] = {"\"", "«", "»", "”", "“", "-"}

COMPOUND_PREFIXES: Set[str] = {
    "بعد", "قبل", "إلا", "الا", "بما", "على", "منذ", "رغم", "مع", "غير", "دون",
}

STANDALONE_SUBORDINATORS: Set[str] = {
    "حيث", "حيثما", "عندما", "بينما", "ريثما", "إذا", "إذ", "كلما", "لو", "لولا", "لأن", "لئن",
}

REL_PRONOUNS: Set[str] = {
    "الذي", "التي", "الذين", "اللواتي", "اللاتي", "اللتان", "اللذان", "اللتين", "اللذين",
}

INDEPENDENT_PRONOUNS: Set[str] = {
    "أنا", "نحن", "أنت", "أنتِ", "أنتما", "أنتم", "أنتن",
    "هو", "هي", "هما", "هم", "هن",
}

NEG_PARTICLES: Set[str] = {"لا", "لم", "لن", "ما", "ليس"}

KANA_LEMMAS: Set[str] = {
    "كان", "أصبح", "اصبح", "أمسى", "امسى", "أضحى", "اضحى",
    "بات", "ظل", "صار", "ليس", "زال", "مازال", "ما زال",
    "برح", "ما برح", "انفك", "ما انفك", "فتئ", "ما فتئ", "دام", "ما دام",
    "كاد", "أوشك", "اوشك", "عسى", "شرع", "بدأ",
}

INNA_LEMMAS: Set[str] = {
    "إن", "ان", "أن", "إِنَّ", "أَنَّ", "كأن", "كَأَنَّ",
    "لكن", "لَكِنَّ", "ليت", "لَيْتَ", "لعل", "لَعَلَّ",
}

CLAUSE_START_PARTICLES: Set[str] = {
    "قد", "سوف", "س", "ما", "لا", "لم", "لن", "أن", "ان", "إن", "إذا", "إذ", "لو", "لولا", "هل", "أ",
}


class ClauseSplitter:
    """
    Rule-based Arabic clause splitter operating on word analysis objects.
    Compatible with both Setting G (UD-derived analyses) and Setting C (CAMeL analyses).
    """

    def __init__(self):
        pass

    def is_clause_boundary(
        self,
        curr_item: Dict[str, Any],
        prev_item: Optional[Dict[str, Any]],
        next_item: Optional[Dict[str, Any]],
        future_items: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[bool, str, str]:
        """
        Determine whether curr_item marks the beginning of a new clause.
        Returns (is_boundary, reason, rule_id).
        """
        if prev_item is None:
            return True, "sentence_start", "sentence_start"

        curr_surf = curr_item.get("surface", "").strip()
        prev_surf = prev_item.get("surface", "").strip()
        next_surf = next_item.get("surface", "").strip() if next_item else ""

        curr_a = curr_item["analyses"][0] if curr_item.get("analyses") else {}
        prev_a = prev_item["analyses"][0] if prev_item.get("analyses") else {}
        next_a = next_item["analyses"][0] if next_item and next_item.get("analyses") else {}

        curr_pos = curr_a.get("pos", "unk")
        curr_prc1 = curr_a.get("prc1", "0")
        curr_prc2 = curr_a.get("prc2", "0")
        curr_lem = strip_diacritics(curr_a.get("lex", ""))

        prev_pos = prev_a.get("pos", "unk")
        prev_lem = strip_diacritics(prev_a.get("lex", ""))

        next_pos = next_a.get("pos", "unk")
        next_lem = strip_diacritics(next_a.get("lex", ""))

        # 1. Hard terminal punctuation preceding current word
        if prev_surf in HARD_PUNCT and curr_pos != "punc":
            return True, "after_hard_punctuation", "punct_hard"

        # Quotation or dash before curr_item when followed by clausal opener/predicate
        if prev_surf in QUOTE_PUNCT and curr_pos != "punc":
            if curr_pos in ("verb", "conj", "sconj", "conj_sub") or curr_surf in ("و", "ف", "إن", "أن", "قال", "قالت"):
                return True, "after_quote_punctuation", "punct_quote"

        # 2. Soft punctuation (comma) followed by connector or verbal predicate
        if prev_surf in SOFT_PUNCT:
            if curr_surf in ("و", "ف", "ثم", "أو", "لكن", "بل", "أم", "حيث", "كما", "لأن"):
                return True, "comma_connector", f"rabt_{curr_surf}"
            if curr_prc1 in ("wa_conj", "fa_conj") or curr_prc2 in ("wa_conj", "fa_conj"):
                return True, "comma_proclitic_conj", "rabt_waw" if "wa" in curr_prc1 or "wa" in curr_prc2 else "rabt_fa"
            if curr_pos in ("verb", "pron") or curr_surf in INDEPENDENT_PRONOUNS or curr_surf in REL_PRONOUNS:
                return True, "comma_predicate_or_pron", "comma_clause"
            if curr_lem in KANA_LEMMAS or curr_lem in INNA_LEMMAS:
                return True, "comma_nasikh", "comma_nasikh"

        # 3. Subordinators
        # 3a. Relative pronoun family (صلة الموصول)
        if curr_surf in REL_PRONOUNS or curr_pos == "pron_rel":
            return True, f"rel_pronoun_{curr_surf}", "rabt_mawsool"

        # 3b. Standalone subordinators (حيث، عندما، إذا، لو، لولا...)
        if curr_surf in STANDALONE_SUBORDINATORS or curr_lem in STANDALONE_SUBORDINATORS:
            if curr_surf in ("حيث", "حيثما"):
                return True, f"subordinator_{curr_surf}", "rabt_haythu"
            elif curr_surf in ("إذا", "إذ"):
                return True, f"subordinator_{curr_surf}", "rabt_shart_idha"
            elif curr_surf in ("عندما", "بينما", "ريثما", "كلما"):
                return True, f"subordinator_{curr_surf}", "rabt_indama"
            else:
                return True, f"subordinator_{curr_surf}", "rabt_murakkab"

        curr_clean = strip_diacritics(curr_surf)

        # 3c. Compound subordinators: بعد أن، قبل أن، إلا أن، مع أن، غير أن، رغم أن، بما أن، على أن، دون أن
        if curr_surf in COMPOUND_PREFIXES or curr_lem in COMPOUND_PREFIXES:
            if next_surf in ("أن", "ان", "إن", "ما") or next_pos in ("sconj", "conj_sub"):
                return True, f"compound_subordinator_{curr_surf}", "rabt_murakkab"

        # 3d. Complementizers / subordinators: أنّ / أنْ (when not already preceded by compound prefix)
        is_anna_family = (
            curr_clean in ("أن", "ان", "إن", "بأن", "لأن", "أنه", "أنها", "أنهم", "بأنه", "بأنها", "لأنه", "لأنها", "فإن", "وأن")
            or curr_pos in ("conj_sub", "sconj")
            or (curr_pos in ("part", "adv") and curr_lem in ("أن", "ان", "إن", "أَنَّ", "أَنْ", "إِنَّ"))
        )
        if is_anna_family and prev_surf not in COMPOUND_PREFIXES and prev_lem not in COMPOUND_PREFIXES:
            return True, f"subordinator_{curr_surf}", "rabt_anna_an"

        # 3e. حتى + verb
        if curr_clean in ("حتى", "حَتَّى"):
            lookahead = future_items or []
            if next_item:
                lookahead = [next_item] + lookahead
            if lookahead:
                f0 = lookahead[0]
                f0_pos = f0.get("analyses", [{}])[0].get("pos", "unk")
                if f0_pos == "verb":
                    return True, "subordinator_حتى_verb", "rabt_hatta"

        # 4. Coordinating Connectors: و / ف / ثم / أو / لكن / بل / أم
        # Count as clause-level ONLY when followed by:
        # a finite verb, overt pronoun subject, inna/kana nasikh, qad/fut, or neg particle.
        is_standalone_connector = (
            curr_clean in ("و", "ف", "ثم", "أو", "لكن", "بل", "أم")
            and (curr_pos in ("conj", "cconj", "part", "sconj", "adv") or curr_clean in ("ثم", "لكن", "بل"))
        )
        is_proclitic_connector = (curr_prc1 in ("wa_conj", "fa_conj") or curr_prc2 in ("wa_conj", "fa_conj"))

        rule_map = {
            "و": "rabt_waw", "ف": "rabt_fa", "ثم": "rabt_thumma",
            "أو": "rabt_aw", "لكن": "rabt_lakin", "بل": "rabt_bal", "أم": "rabt_am",
        }

        if is_standalone_connector:
            r_id = rule_map.get(curr_clean, "rabt_waw")
            lookahead = future_items or []
            if next_item:
                lookahead = [next_item] + lookahead

            if lookahead:
                f0 = lookahead[0]
                f0_a = f0.get("analyses", [{}])[0]
                f0_pos = f0_a.get("pos", "unk")
                f0_surf = f0.get("surface", "").strip()
                f0_lem = strip_diacritics(f0_a.get("lex", ""))
                f0_has_verb = f0_pos == "verb" or any(a.get("pos") == "verb" for a in f0.get("analyses", []))

                # A) Directly followed by verb
                if f0_has_verb or curr_clean in ("ثم", "لكن", "بل"):
                    if curr_clean in ("ثم", "لكن", "بل"):
                        return True, f"connector_{curr_clean}", r_id
                    return True, f"clausal_conjunction_followed_by_verb", r_id

                # B) Directly followed by independent pronoun subject
                if f0_surf in INDEPENDENT_PRONOUNS or (f0_pos == "pron" and f0_surf not in ("ه", "ها", "هم", "هن", "ك", "ي", "نا")):
                    if curr_surf in ("ثم", "لكن", "بل"):
                        return True, f"connector_{curr_surf}", r_id
                    return True, f"clausal_conjunction_followed_by_pron", r_id

                # C) Directly followed by nasikh (inna / kana)
                if f0_lem in KANA_LEMMAS or f0_lem in INNA_LEMMAS or f0_surf in ("كان", "كانت", "يكون", "تكون", "إن", "أن", "ليس"):
                    if curr_surf in ("ثم", "لكن", "بل"):
                        return True, f"connector_{curr_surf}", r_id
                    return True, f"clausal_conjunction_followed_by_nasikh", r_id

                # D) Directly followed by قد or سوف or س
                if f0_surf in ("قد", "سوف", "س") or f0_lem == "قد":
                    return True, f"clausal_conjunction_followed_by_{f0_surf}", r_id

                # E) Directly followed by negative particle (لا / لم / لن / ما / ليس)
                if f0_surf in NEG_PARTICLES:
                    return True, f"clausal_conjunction_followed_by_{f0_surf}", r_id

                # F) Preceded by punctuation and followed by a noun that has a verb in lookahead
                if prev_surf in (".", "!", "؟", "؛", "،", "\"") and len(lookahead) >= 2:
                    for f_item in lookahead[1:3]:
                        f_a = f_item.get("analyses", [{}])[0]
                        if f_a.get("pos") == "verb":
                            return True, f"clausal_conjunction_punct_subject_verb", r_id

        if is_proclitic_connector:
            r_id = "rabt_waw" if ("wa" in curr_prc1 or "wa" in curr_prc2) else "rabt_fa"
            if curr_pos == "verb":
                return True, "clausal_proclitic_verb", r_id
            if curr_lem in KANA_LEMMAS or curr_lem in INNA_LEMMAS:
                return True, "clausal_proclitic_nasikh", r_id
            if curr_surf in INDEPENDENT_PRONOUNS:
                return True, "clausal_proclitic_pron", r_id

        # 5. Finite verbs starting a new clause without preceding connector (after punctuation)
        if curr_pos == "verb" and curr_surf not in ("س", "سوف"):
            if prev_pos == "punc" or prev_surf in HARD_PUNCT or prev_surf in QUOTE_PUNCT:
                return True, "verb_after_punctuation", "finite_verb"

        return False, "non_boundary", "none"

    def split_sentences_into_clauses(
        self,
        words_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Split a sequence of analyzed words into clauses.
        
        Returns:
          - 'boundaries': list of 0-based word indices that start a clause
          - 'clauses': list of clause dicts with span, words, and metadata
        """
        n = len(words_data)
        if n == 0:
            return {"boundaries": [], "clauses": []}

        boundaries = [0]  # First word is always boundary 0
        reasons = {0: "sentence_start"}
        rule_ids = {0: "sentence_start"}

        for i in range(1, n):
            curr_item = words_data[i]
            prev_item = words_data[i - 1]
            next_item = words_data[i + 1] if i + 1 < n else None
            future_items = words_data[i + 2 : min(i + 5, n)]

            is_b, reason, r_id = self.is_clause_boundary(curr_item, prev_item, next_item, future_items)
            if is_b:
                boundaries.append(i)
                reasons[i] = reason
                rule_ids[i] = r_id

        # Construct clauses
        clauses = []
        for c_idx in range(len(boundaries)):
            start_i = boundaries[c_idx]
            end_i = (boundaries[c_idx + 1] - 1) if c_idx + 1 < len(boundaries) else (n - 1)
            c_words = words_data[start_i : end_i + 1]
            clauses.append({
                "clause_id": c_idx,
                "span": (start_i, end_i),
                "length": end_i - start_i + 1,
                "start_reason": reasons[start_i],
                "rule_id": rule_ids[start_i],
                "surface_text": " ".join(w["surface"] for w in c_words),
                "words": c_words,
            })

        return {
            "boundaries": boundaries,
            "clauses": clauses,
            "n_clauses": len(clauses),
        }

        return {
            "boundaries": boundaries,
            "clauses": clauses,
            "n_clauses": len(clauses),
        }
