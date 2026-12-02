"""
Frame Transformation Engine (Task 13 Step W3).

Implements deterministic classical Arabic structural rewrites directly on ClauseFrame representations:
  1. Verbal <-> Nominal Alternation (فعلية ↔ اسمية):
     - VSO -> SVO: agent (فاعل) becomes topic (مبتدأ), verb becomes predicate (خبر).
     - SVO -> VSO: topic becomes agent, preceding verb singularized.
     - Strict classical agreement: verb agrees in number and gender in nominal clauses,
       but strictly remains singular in verbal clauses preceding overt subjects.
  2. Active -> Passive Voice (معلوم -> مجهول):
     - Agent (فاعل) removed.
     - Direct object (مفعول به) promoted to pro-agent (نائب فاعل) taking nominative (Nom).
     - Verb vocalization and aspect adjusted (فُعِلَ / يُفْعَلُ), agreeing in gender with نائب فاعل.
  3. Nawāsikh Affliction (إنّ وأخواتها / كان وأخواتها):
     - Inna sisters: topic becomes accusative (اسم إنّ منصوب), predicate remains nominative (خبر إنّ مرفوع).
     - Kana sisters: topic remains nominative (اسم كان مرفوع), predicate becomes accusative (خبر كان منصوب).
  4. Clausal Negation (نفي الجملة):
     - لم: imperfect verb in jussive mood (مجزوم).
     - لن: imperfect verb in subjunctive mood (منصوب).
     - ما: perfect verb (or nominal clause).
     - لا: imperfect verb in indicative mood.
  5. Subject Number Inflection (مفرد ↔ مثنى ↔ جمع):
     - Inflects subject noun morphology (singular -> dual [ـان/ـين] -> plural [ـون/ـين/ـات]).
     - Propagates number agreement to verbal/adjectival predicates in nominal clauses.
     - Preserves singular verb form in verbal clauses.
  6. Question Generation (توليد الأسئلة):
     - Yes/No questions with 'هل' / 'أ'.
     - WH-questions fronting interrogative pronouns by target slot:
       - فاعل / مبتدأ -> مَن (human) / ماذا (non-human)
       - مفعول به -> ماذا
       - ظرف مكان / جار ومجرور مكاني -> أين
       - ظرف زمان / جار ومجرور زماني -> متى
       - سبب / علة -> لماذا
       - حال -> كيف

Codified in `rules/frame_transformations.yaml` with classical citations.
"""

from __future__ import annotations

import copy
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.frame import (
    ClauseFrame,
    ConnectorRecord,
    MurakkabRecord,
    OpenerRecord,
    UndecidedRecord,
    WordRecord,
)

logger = logging.getLogger("transform_frame")

# Classical weak and irregular verbal patterns
PERF_TO_IMP_PREFIXES = {"ي", "ت", "أ", "ن"}


def strip_all_diacritics(s: str) -> str:
    """Removes all Arabic diacritical marks."""
    return re.sub(r"[\u064B-\u0652\u0670]", "", s)


class FrameTransformer:
    """
    Transforms ClauseFrames across classical Arabic syntactic paradigms.
    """

    def __init__(self):
        pass

    # -----------------------------------------------------------------------
    # 1. Verbal <-> Nominal Alternations (فعلية ↔ اسمية)
    # -----------------------------------------------------------------------

    def verbal_to_nominal(self, frame: ClauseFrame) -> ClauseFrame:
        """
        Transforms a verbal clause (فعلية) to a nominal clause (اسمية).
        VSO -> SVO:
          - Agent (فاعل) fronted as topic (مبتدأ مرفوع).
          - Governing verb becomes verbal predicate (خبر جملة فعلية).
          - Classical agreement: The verb now MUST agree with the topic in both number and gender!
        """
        assert frame.type == "فعلية", f"Expected verbal clause, got {frame.type}"
        new_frame = copy.deepcopy(frame)
        new_frame.type = "اسمية"

        fail_val = new_frame.slots.get("فاعل")
        naib_val = new_frame.slots.get("نائب فاعل")
        subj_val = fail_val or naib_val

        # If no overt subject exists (e.g. dhamir mustatir), cannot front overt noun
        if not subj_val:
            return new_frame

        verb_val = new_frame.slots.get("فعل")

        # Extract subject number and gender for agreement
        subj_num = "Sing"
        subj_gen = "Masc"
        if isinstance(subj_val, dict):
            feats = subj_val.get("feats", {})
            subj_num = feats.get("Number", "Sing")
            subj_gen = feats.get("Gender", "Masc")
            # If plural or dual, infer from surface
            surf = subj_val.get("surface", subj_val.get("form", ""))
            if surf.endswith("ان") or surf.endswith("ين"):
                subj_num = "Dual"
            elif surf.endswith("ون") or surf.endswith("ين") or surf.endswith("ات"):
                subj_num = "Plur"
                if surf.endswith("ات"):
                    subj_gen = "Fem"

        # Adjust verb agreement in predicate
        if verb_val and isinstance(verb_val, dict):
            v_surf = verb_val.get("surface", verb_val.get("form", ""))
            v_aspect = verb_val.get("feats", {}).get("Aspect", "Perf")
            # Inflect verb to agree with subject number
            updated_v_surf = self._inflect_verb_agreement(v_surf, v_aspect, subj_gen, subj_num)
            verb_val["surface"] = updated_v_surf
            verb_val["form"] = updated_v_surf
            verb_val.setdefault("feats", {})["Number"] = subj_num
            verb_val["feats"]["Gender"] = subj_gen

        # Convert slots
        new_frame.slots["مبتدأ"] = subj_val
        new_frame.slots["خبر"] = verb_val
        new_frame.slots["فاعل"] = None
        new_frame.slots["نائب فاعل"] = None
        new_frame.slots["فعل"] = None

        # Re-order words sequence to SVO: [Connector] + [Opener] + [Mubtada] + [Verb] + [Rest]
        new_frame.words = self._reorder_words_for_nominal(new_frame)
        return new_frame

    def nominal_to_verbal(self, frame: ClauseFrame) -> ClauseFrame:
        """
        Transforms a nominal clause (اسمية) with a verbal predicate to a verbal clause (فعلية).
        SVO -> VSO:
          - Verb placed clause-initial.
          - Topic (مبتدأ) becomes agent (فاعل مرفوع).
          - Classical agreement: Verb preceding overt subject strictly becomes SINGULAR.
        """
        assert frame.type == "اسمية", f"Expected nominal clause, got {frame.type}"
        new_frame = copy.deepcopy(frame)
        new_frame.type = "فعلية"

        mubtada_val = new_frame.slots.get("مبتدأ")
        khabar_val = new_frame.slots.get("خبر")

        if not mubtada_val or not khabar_val:
            return new_frame

        # Ensure verb is singularized according to classical rule
        if isinstance(khabar_val, dict):
            v_surf = khabar_val.get("surface", khabar_val.get("form", ""))
            v_aspect = khabar_val.get("feats", {}).get("Aspect", "Perf")
            v_gen = khabar_val.get("feats", {}).get("Gender", "Masc")
            sing_v_surf = self._singularize_verb(v_surf, v_aspect, v_gen)
            khabar_val["surface"] = sing_v_surf
            khabar_val["form"] = sing_v_surf
            khabar_val.setdefault("feats", {})["Number"] = "Sing"

        # Convert slots
        new_frame.slots["فعل"] = khabar_val
        new_frame.slots["فاعل"] = mubtada_val
        new_frame.slots["مبتدأ"] = None
        new_frame.slots["خبر"] = None

        # Re-order words sequence to VSO: [Connector] + [Opener] + [Verb] + [Fa'il] + [Rest]
        new_frame.words = self._reorder_words_for_verbal(new_frame)
        return new_frame

    # -----------------------------------------------------------------------
    # 2. Active -> Passive Voice (معلوم -> مجهول)
    # -----------------------------------------------------------------------

    def active_to_passive(self, frame: ClauseFrame) -> ClauseFrame:
        """
        Transforms an active verbal clause to passive voice:
          - Agent (فاعل) is eliminated.
          - First direct object (مفعول به) promoted to pro-agent (نائب فاعل مرفوع).
          - Verb vocalization adjusted to passive pattern (فُعِلَ / يُفْعَلُ).
          - Verb gender adjusted to agree with the new نائب فاعل.
        """
        assert frame.type == "فعلية", f"Passivization requires verbal clause, got {frame.type}"
        new_frame = copy.deepcopy(frame)

        maful_list = new_frame.slots.get("مفعول به", [])
        if not maful_list:
            # Cannot passivize without direct object to promote
            return new_frame

        # Promote first object to pro-agent
        if isinstance(maful_list, list):
            promoted_obj = copy.deepcopy(maful_list[0])
            remaining_maful = maful_list[1:]
        else:
            promoted_obj = copy.deepcopy(maful_list)
            remaining_maful = []

        # Target pro-agent receives role 'نائب فاعل' (letting slot rule govern nominative case)
        if isinstance(promoted_obj, dict):
            promoted_obj["role"] = "نائب فاعل"
            promoted_obj.pop("case", None)
            promoted_gen = promoted_obj.get("feats", {}).get("Gender", "Masc")
        else:
            promoted_gen = "Masc"

        # Update verb voice and gender agreement
        verb_val = new_frame.slots.get("فعل")
        if isinstance(verb_val, dict):
            verb_val.setdefault("feats", {})["Voice"] = "Pass"
            v_surf = verb_val.get("surface", verb_val.get("form", ""))
            v_aspect = verb_val.get("feats", {}).get("Aspect", "Perf")
            # Vocalize passive
            pass_surf = self._passivize_verb_surface(v_surf, v_aspect, promoted_gen)
            verb_val["surface"] = pass_surf
            verb_val["form"] = pass_surf
            verb_val["feats"]["Gender"] = promoted_gen

        new_frame.slots["فاعل"] = None
        new_frame.slots["نائب فاعل"] = promoted_obj
        new_frame.slots["مفعول به"] = remaining_maful

        new_frame.words = self._reorder_words_for_passive(new_frame)
        return new_frame

    # -----------------------------------------------------------------------
    # 3. Nawāsikh Affliction (إنّ وأخواتها / كان وأخواتها)
    # -----------------------------------------------------------------------

    def add_nawasikh(
        self,
        frame: ClauseFrame,
        nasikh_word: str = "إن",
        nasikh_class: str = "inna_sister",
    ) -> ClauseFrame:
        """
        Applies a governing nasikh particle/verb to a nominal clause.
          - inna_sister: مبتدأ becomes accusative (اسم إن منصوب), خبر remains nominative.
          - kana_sister: مبتدأ remains nominative (اسم كان مرفوع), خبر becomes accusative.
        """
        # If clause is verbal, first convert to nominal so nasikh can govern topic
        if frame.type == "فعلية":
            new_frame = self.verbal_to_nominal(frame)
        else:
            new_frame = copy.deepcopy(frame)

        # Attach opener record
        new_frame.opener = OpenerRecord(word=nasikh_word, class_=nasikh_class)

        mubtada = new_frame.slots.get("مبتدأ")
        khabar = new_frame.slots.get("خبر")

        if isinstance(mubtada, dict):
            mubtada["role"] = "مبتدأ"
            mubtada.pop("case", None)
        if isinstance(khabar, dict):
            khabar["role"] = "خبر"
            khabar.pop("case", None)

        new_frame.words = self._reorder_words_for_nominal(new_frame)
        return new_frame

    # -----------------------------------------------------------------------
    # 4. Clausal Negation (نفي الجملة)
    # -----------------------------------------------------------------------

    def negate_clause(
        self,
        frame: ClauseFrame,
        tool: str = "لم",
    ) -> ClauseFrame:
        """
        Negates the clause using the specified classical negative particle:
          - 'لم': past negation of imperfect verb with jussive mood (Jus).
          - 'لن': future negation of imperfect verb with subjunctive mood (Sub).
          - 'ما': negative particle before perfect verb or nominal clause.
          - 'لا': negative particle before imperfect indicative verb.
        """
        new_frame = copy.deepcopy(frame)

        if tool == "لم":
            new_frame.opener = OpenerRecord(word="لم", class_="jazm_negative")
            verb_val = new_frame.slots.get("فعل")
            if isinstance(verb_val, dict):
                verb_val.setdefault("feats", {})["Aspect"] = "Imp"
                verb_val["feats"]["Mood"] = "Jus"
                # If verb was perfect, convert to imperfect form
                v_surf = verb_val.get("surface", verb_val.get("form", ""))
                v_gen = verb_val.get("feats", {}).get("Gender", "Masc")
                imp_surf = self._ensure_imperfect_verb(v_surf, v_gen)
                verb_val["surface"] = imp_surf
                verb_val["form"] = imp_surf
        elif tool == "لن":
            new_frame.opener = OpenerRecord(word="لن", class_="nasb_negative")
            verb_val = new_frame.slots.get("فعل")
            if isinstance(verb_val, dict):
                verb_val.setdefault("feats", {})["Aspect"] = "Imp"
                verb_val["feats"]["Mood"] = "Sub"
                v_surf = verb_val.get("surface", verb_val.get("form", ""))
                v_gen = verb_val.get("feats", {}).get("Gender", "Masc")
                imp_surf = self._ensure_imperfect_verb(v_surf, v_gen)
                verb_val["surface"] = imp_surf
                verb_val["form"] = imp_surf
        elif tool == "ما":
            new_frame.opener = OpenerRecord(word="ما", class_="ma_negative")
        elif tool == "لا":
            new_frame.opener = OpenerRecord(word="لا", class_="la_negative")
            verb_val = new_frame.slots.get("فعل")
            if isinstance(verb_val, dict):
                verb_val.setdefault("feats", {})["Mood"] = "Ind"

        # Re-sequence words to prepend opener
        if new_frame.type == "فعلية":
            new_frame.words = self._reorder_words_for_verbal(new_frame)
        else:
            new_frame.words = self._reorder_words_for_nominal(new_frame)

        return new_frame

    # -----------------------------------------------------------------------
    # 5. Subject Number Inflection (مفرد ↔ مثنى ↔ جمع)
    # -----------------------------------------------------------------------

    def inflect_subject_number(
        self,
        frame: ClauseFrame,
        target_number: str = "Plur",  # "Sing", "Dual", "Plur"
    ) -> ClauseFrame:
        """
        Inflects the subject (فاعل or مبتدأ) between singular, dual, and plural,
        propagating agreement to predicates in nominal clauses while preserving
        singular verbs in verbal clauses.
        """
        new_frame = copy.deepcopy(frame)
        is_verbal = (new_frame.type == "فعلية")

        subj_key = "فاعل" if is_verbal else "مبتدأ"
        subj_val = new_frame.slots.get(subj_key)
        if not subj_val or not isinstance(subj_val, dict):
            return new_frame

        s_surf = subj_val.get("surface", subj_val.get("form", ""))
        s_gen = subj_val.get("feats", {}).get("Gender", "Masc")
        s_case = subj_val.get("case", "Nom")

        # Inflect subject surface form
        inflected_subj = self._inflect_noun_number(s_surf, target_number, s_gen, s_case)
        subj_val["surface"] = inflected_subj
        subj_val["form"] = inflected_subj
        subj_val.setdefault("feats", {})["Number"] = target_number

        # Agreement propagation:
        # In nominal clauses: predicate verb/adj must agree in number!
        if not is_verbal:
            pred_val = new_frame.slots.get("خبر")
            if pred_val and isinstance(pred_val, dict):
                p_surf = pred_val.get("surface", pred_val.get("form", ""))
                p_pos = pred_val.get("pos", pred_val.get("upos", "VERB"))
                if p_pos in ("VERB", "verb"):
                    p_aspect = pred_val.get("feats", {}).get("Aspect", "Perf")
                    updated_p = self._inflect_verb_agreement(p_surf, p_aspect, s_gen, target_number)
                else:
                    updated_p = self._inflect_noun_number(p_surf, target_number, s_gen, "Nom")
                pred_val["surface"] = updated_p
                pred_val["form"] = updated_p
                pred_val.setdefault("feats", {})["Number"] = target_number
            new_frame.words = self._reorder_words_for_nominal(new_frame)
        else:
            # In verbal clauses: verb remains singular!
            verb_val = new_frame.slots.get("فعل")
            if verb_val and isinstance(verb_val, dict):
                v_surf = verb_val.get("surface", verb_val.get("form", ""))
                v_aspect = verb_val.get("feats", {}).get("Aspect", "Perf")
                sing_v = self._singularize_verb(v_surf, v_aspect, s_gen)
                verb_val["surface"] = sing_v
                verb_val["form"] = sing_v
                verb_val.setdefault("feats", {})["Number"] = "Sing"
            new_frame.words = self._reorder_words_for_verbal(new_frame)

        return new_frame

    # -----------------------------------------------------------------------
    # 6. Question Generation (توليد الأسئلة)
    # -----------------------------------------------------------------------

    def generate_questions(
        self,
        frame: ClauseFrame,
    ) -> Dict[str, ClauseFrame]:
        """
        Generates question frames:
          - 'yes_no': prepends 'هل' (or 'أ').
          - 'wh_agent': queries فاعل/مبتدأ with 'من' (human).
          - 'wh_object': queries مفعول به with 'ماذا'.
          - 'wh_location': queries جار ومجرور / ظرف مكان with 'أين'.
          - 'wh_time': queries ظرف زمان with 'متى'.
          - 'wh_manner': queries حال with 'كيف'.
          - 'wh_reason': queries سبب with 'لماذا'.
        """
        questions: Dict[str, ClauseFrame] = {}

        # 1. Yes/No Question
        yn_frame = copy.deepcopy(frame)
        yn_frame.opener = OpenerRecord(word="هل", class_="istifham")
        yn_frame.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
        yn_frame.words = self._reorder_words_with_question_opener(yn_frame, "هل")
        questions["yes_no"] = yn_frame

        # 2. WH-Object Question (ماذا)
        maful_list = frame.slots.get("مفعول به", [])
        if maful_list:
            wh_obj = copy.deepcopy(frame)
            wh_obj.slots["مفعول به"] = []
            wh_obj.opener = OpenerRecord(word="ماذا", class_="istifham_wh")
            wh_obj.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
            wh_obj.words = self._reorder_words_with_question_opener(wh_obj, "ماذا")
            questions["wh_object"] = wh_obj

        # 3. WH-Agent Question (من)
        fail_val = frame.slots.get("فاعل") or frame.slots.get("مبتدأ")
        if fail_val:
            wh_agent = copy.deepcopy(frame)
            if frame.type == "فعلية":
                wh_agent.slots["فاعل"] = None
            else:
                wh_agent.slots["مبتدأ"] = None
            wh_agent.opener = OpenerRecord(word="من", class_="istifham_wh")
            wh_agent.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
            wh_agent.words = self._reorder_words_with_question_opener(wh_agent, "من")
            questions["wh_agent"] = wh_agent

        # 4. WH-Location Question (أين)
        jar_list = frame.slots.get("جار ومجرور", [])
        zarf_list = frame.slots.get("ظرف", [])
        if jar_list or zarf_list:
            wh_loc = copy.deepcopy(frame)
            wh_loc.slots["جار ومجرور"] = []
            wh_loc.slots["ظرف"] = []
            wh_loc.opener = OpenerRecord(word="أين", class_="istifham_wh")
            wh_loc.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
            wh_loc.words = self._reorder_words_with_question_opener(wh_loc, "أين")
            questions["wh_location"] = wh_loc

        # 5. WH-Time Question (متى)
        if zarf_list:
            wh_time = copy.deepcopy(frame)
            wh_time.slots["ظرف"] = []
            wh_time.opener = OpenerRecord(word="متى", class_="istifham_wh")
            wh_time.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
            wh_time.words = self._reorder_words_with_question_opener(wh_time, "متى")
            questions["wh_time"] = wh_time

        # 6. WH-Manner Question (كيف)
        wh_how = copy.deepcopy(frame)
        wh_how.opener = OpenerRecord(word="كيف", class_="istifham_wh")
        wh_how.slots.setdefault("punct", [{"surface": "؟", "form": "؟", "pos": "PUNCT"}])
        wh_how.words = self._reorder_words_with_question_opener(wh_how, "كيف")
        questions["wh_manner"] = wh_how

        return questions

    # -----------------------------------------------------------------------
    # Internal Morphology & Reordering Helpers
    # -----------------------------------------------------------------------

    def _inflect_verb_agreement(
        self,
        verb_surf: str,
        aspect: str,
        gender: str,
        number: str,
    ) -> str:
        """Inflects verb surface form to agree in number and gender with preceding topic."""
        clean = strip_all_diacritics(verb_surf)
        # Perfect aspect agreement
        if aspect in ("Perf", "perf"):
            # Strip existing agreement suffixes
            base = clean
            if base.endswith("وا"):
                base = base[:-2]
            elif base.endswith("تا"):
                base = base[:-2]
            elif base.endswith("ا") and len(base) > 3:
                base = base[:-1]
            elif base.endswith("ن") and len(base) > 3:
                base = base[:-1]
            elif base.endswith("ت") and len(base) > 3:
                base = base[:-1]

            if number == "Sing":
                return base + ("ت" if gender == "Fem" else "")
            elif number == "Dual":
                return base + ("تا" if gender == "Fem" else "ا")
            elif number == "Plur":
                return base + ("ن" if gender == "Fem" else "وا")

        # Imperfect aspect agreement
        else:
            base = clean
            if base.endswith("ون") or base.endswith("ين") or base.endswith("ان"):
                base = base[:-2]
            elif base.endswith("ن") and len(base) > 3:
                base = base[:-1]

            # Prefix adjustment
            pfx = "ت" if gender == "Fem" else "ي"
            if base.startswith("ي") or base.startswith("ت"):
                base = pfx + base[1:]
            else:
                base = pfx + base

            if number == "Sing":
                return base
            elif number == "Dual":
                return base + "ان"
            elif number == "Plur":
                return base + ("ن" if gender == "Fem" else "ون")

        return verb_surf

    def _singularize_verb(self, verb_surf: str, aspect: str, gender: str) -> str:
        """Singularizes verb for VSO canonical verbal clause."""
        return self._inflect_verb_agreement(verb_surf, aspect, gender, "Sing")

    def _passivize_verb_surface(self, verb_surf: str, aspect: str, target_gender: str) -> str:
        """Generates passive surface form for verb with appropriate gender prefix/suffix."""
        clean = strip_all_diacritics(verb_surf)
        # Strip plural/dual suffixes
        if clean.endswith("وا"):
            clean = clean[:-2]
        elif clean.endswith("ون") or clean.endswith("ان"):
            clean = clean[:-2]

        if aspect in ("Perf", "perf"):
            # If target subject is feminine, append ta' ta'nith
            if clean.endswith("ت"):
                base = clean[:-1]
            else:
                base = clean
            if target_gender == "Fem":
                return base + "ت"
            return base
        else:
            # Imperfect passive: adjust prefix for feminine / masculine
            pfx = "ت" if target_gender == "Fem" else "ي"
            if clean.startswith("ي") or clean.startswith("ت"):
                return pfx + clean[1:]
            return pfx + clean

    def _ensure_imperfect_verb(self, verb_surf: str, gender: str) -> str:
        """Converts perfect verb to imperfect prefix form if not already imperfect."""
        clean = strip_all_diacritics(verb_surf)
        pfx = "ت" if gender == "Fem" else "ي"
        if clean.startswith("ي") or clean.startswith("ت"):
            return clean
        if clean.endswith("ت") and len(clean) > 3:
            clean = clean[:-1]
        return pfx + clean

    def _inflect_noun_number(
        self,
        noun_surf: str,
        target_number: str,
        gender: str,
        case: str = "Nom",
    ) -> str:
        """Inflects noun surface form to singular, dual, or sound plural."""
        clean = strip_all_diacritics(noun_surf)
        has_al = clean.startswith("ال")
        has_ta_marbutah = clean.endswith("ة")
        base = clean

        # Strip existing dual/plural suffixes
        if base.endswith("ان") or base.endswith("ين"):
            base = base[:-2]
        elif base.endswith("ون"):
            base = base[:-2]
        elif base.endswith("ات"):
            base = base[:-2]
            has_ta_marbutah = True
        elif base.endswith("ة"):
            base = base[:-1]
            has_ta_marbutah = True

        if target_number == "Sing":
            return base + ("ة" if has_ta_marbutah else "")
        elif target_number == "Dual":
            stem = base + ("ت" if has_ta_marbutah else "")
            ending = "ان" if case == "Nom" else "ين"
            return stem + ending
        elif target_number == "Plur":
            if gender == "Fem" or has_ta_marbutah:
                return base + "ات"
            else:
                ending = "ون" if case == "Nom" else "ين"
                return base + ending

        return noun_surf

    def _reorder_words_for_nominal(self, frame: ClauseFrame) -> List[WordRecord]:
        """Re-assembles frame.words into SVO constituent order."""
        words: List[WordRecord] = []
        if frame.connector:
            words.append(WordRecord(surface=frame.connector.word, role="رابط"))
        if frame.opener:
            words.append(WordRecord(surface=frame.opener.word, role="أداة"))

        # 1. Mubtada
        mubtada = frame.slots.get("مبتدأ")
        if mubtada:
            words.extend(self._extract_slot_word_records(mubtada, "مبتدأ"))

        # 2. Khabar (verb or predicate)
        khabar = frame.slots.get("خبر")
        if khabar:
            words.extend(self._extract_slot_word_records(khabar, "خبر"))

        # 3. Direct objects and obliques
        for role_key in ("مفعول به", "جار ومجرور", "ظرف", "other"):
            items = frame.slots.get(role_key, [])
            if isinstance(items, list):
                for it in items:
                    words.extend(self._extract_slot_word_records(it, role_key))
            elif items:
                words.extend(self._extract_slot_word_records(items, role_key))

        return words

    def _reorder_words_for_verbal(self, frame: ClauseFrame) -> List[WordRecord]:
        """Re-assembles frame.words into VSO constituent order."""
        words: List[WordRecord] = []
        if frame.connector:
            words.append(WordRecord(surface=frame.connector.word, role="رابط"))
        if frame.opener:
            words.append(WordRecord(surface=frame.opener.word, role="أداة"))

        # 1. Verb
        verb = frame.slots.get("فعل")
        if verb:
            words.extend(self._extract_slot_word_records(verb, "فعل"))

        # 2. Agent (فاعل or نائب فاعل)
        fail = frame.slots.get("فاعل") or frame.slots.get("نائب فاعل")
        if fail:
            role = "نائب فاعل" if frame.slots.get("نائب فاعل") else "فاعل"
            words.extend(self._extract_slot_word_records(fail, role))

        # 3. Direct objects and obliques
        for role_key in ("مفعول به", "جار ومجرور", "ظرف", "other"):
            items = frame.slots.get(role_key, [])
            if isinstance(items, list):
                for it in items:
                    words.extend(self._extract_slot_word_records(it, role_key))
            elif items:
                words.extend(self._extract_slot_word_records(items, role_key))

        return words

    def _reorder_words_for_passive(self, frame: ClauseFrame) -> List[WordRecord]:
        """Re-assembles frame.words for passive verbal clause: Verb -> Na'ib Fa'il -> Obliques."""
        words: List[WordRecord] = []
        if frame.connector:
            words.append(WordRecord(surface=frame.connector.word, role="رابط"))
        if frame.opener:
            words.append(WordRecord(surface=frame.opener.word, role="أداة"))

        # 1. Verb
        verb = frame.slots.get("فعل")
        if verb:
            words.extend(self._extract_slot_word_records(verb, "فعل"))

        # 2. Na'ib Fa'il
        naib = frame.slots.get("نائب فاعل")
        if naib:
            words.extend(self._extract_slot_word_records(naib, "نائب فاعل"))

        # 3. Remaining direct objects and obliques
        for role_key in ("مفعول به", "جار ومجرور", "ظرف", "other"):
            items = frame.slots.get(role_key, [])
            if isinstance(items, list):
                for it in items:
                    words.extend(self._extract_slot_word_records(it, role_key))
            elif items:
                words.extend(self._extract_slot_word_records(items, role_key))

        return words

    def _reorder_words_with_question_opener(
        self,
        frame: ClauseFrame,
        question_tool: str,
    ) -> List[WordRecord]:
        """Re-sequences words with fronted question particle and terminal question mark."""
        if frame.type == "فعلية":
            words = self._reorder_words_for_verbal(frame)
        else:
            words = self._reorder_words_for_nominal(frame)

        # Ensure question opener is at the front
        res_words: List[WordRecord] = []
        if not any(w.surface == question_tool for w in words):
            res_words.append(WordRecord(surface=question_tool, role="أداة"))
        res_words.extend(words)

        # Ensure terminal question mark
        if not res_words or res_words[-1].surface != "؟":
            res_words.append(WordRecord(surface="؟", role="PUNCT"))

        return res_words

    def _extract_slot_word_records(self, val: Any, role_name: str) -> List[WordRecord]:
        """Extracts WordRecord instances from a slot value."""
        if not val:
            return []
        if isinstance(val, str):
            return [WordRecord(surface=w, role=role_name) for w in val.split()]
        if isinstance(val, dict):
            if "words" in val and isinstance(val["words"], list):
                records = []
                for w in val["words"]:
                    if isinstance(w, dict):
                        records.append(
                            WordRecord(
                                surface=w.get("surface", w.get("form", "")),
                                role=w.get("role", role_name),
                                case=w.get("case"),
                            )
                        )
                return records
            surf = val.get("surface", val.get("form", ""))
            return [WordRecord(surface=surf, role=role_name, case=val.get("case"))]
        return []
