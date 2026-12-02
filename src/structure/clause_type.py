"""
Rule-based Arabic Clause Type Determination and Division (Task 12 Step P3).

Implements Steps 2 & 3 of Ismail's sentence reader procedure:
  - Step 2: Find the verb (disregarding copula كان and sisters as openers).
  - Step 3: Decide clause type (فعلية vs اسمية) and divide constituent spans:
      - Verb first (after openers and connectors) → فعلية.
      - Noun or pronoun first → اسمية; if an agreeing verb follows,
        that verb starts an embedded جملة فعلية as the خبر.
      - Fronted جار ومجرور / ظرف + verb → فعلية (fronted modifier).
      - Fronted جار ومجرور / ظرف + noun (no verb) → اسمية (خبر مقدم + مبتدأ مؤخر).
      - No verb → اسمية (مفرد or شبه جملة خبر).
      - Inna / Kana openers → اسمية (منسوخة), with embedded verbal predicate if verb follows.

All rules are codified in `rules/clause_types.yaml` with classical sources.
Supports both Setting G (gold UD features) and Setting C (CAMeL morphological analyses).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.frame import ClauseFrame, ConnectorRecord, OpenerRecord
from structure.openers import INNA_LEMMAS, KADA_LEMMAS, KANA_LEMMAS, REL_PRONOUNS
from structure.segmenter import strip_diacritics

# Expanded copula lemmas (unvowelled)
COPULA_LEMMAS: Set[str] = KANA_LEMMAS | {
    "كان", "يكون", "كن", "كانت", "كانوا", "كنا",
    "أصبح", "يصبح", "أمسى", "يمسي", "أضحى", "يضحي",
    "ظل", "يظل", "بات", "يبيت", "صار", "يصير", "ليس", "ليست", "ليسوا",
    "مازال", "ما زال", "لازال", "لا زال",
}

PREPOSITION_WORDS: Set[str] = {
    "في", "من", "إلى", "على", "عن", "مع", "بين", "لدى", "عند", "نحو",
    "حتى", "مذ", "منذ", "خلف", "أمام", "فوق", "تحت", "قبل", "بعد",
    "حول", "دون", "ضد", "تجاه", "خلال", "عبر",
}

PRONOUN_LEMMAS: Set[str] = {
    "هو", "هي", "هما", "هم", "هن",
    "أنا", "نحن", "أنت", "أنتِ", "أنتما", "أنتم", "أنتن",
    "إياه", "إياها", "إياهم", "إياك", "إياي", "إيانا",
}

DEMONSTRATIVE_LEMMAS: Set[str] = {
    "هذا", "هذه", "هذان", "هاتان", "هؤلاء",
    "ذلك", "تلك", "أولئك", "ذاك", "هنالك", "هنا",
}


@dataclass
class VerbRecord:
    index: int
    surface: str
    lemma: str
    aspect: str = "na"  # "ماض", "مضارع", "أمر", "na"
    voice: str = "active"  # "active", "passive", "na"
    gender: str = "na"  # "m", "f", "na"
    number: str = "na"  # "s", "d", "p", "na"
    person: str = "na"  # "1", "2", "3", "na"
    is_copula: bool = False
    rule_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "surface": self.surface,
            "lemma": self.lemma,
            "aspect": self.aspect,
            "voice": self.voice,
            "gender": self.gender,
            "number": self.number,
            "person": self.person,
            "is_copula": self.is_copula,
            "rule_id": self.rule_id,
        }


@dataclass
class ClauseDivision:
    opener_span: Optional[Tuple[int, int]] = None
    verb_span: Optional[Tuple[int, int]] = None
    mubtada_span: Optional[Tuple[int, int]] = None
    khabar_span: Optional[Tuple[int, int]] = None
    post_verbal_span: Optional[Tuple[int, int]] = None
    fronted_phrase_span: Optional[Tuple[int, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "opener_span": list(self.opener_span) if self.opener_span else None,
            "verb_span": list(self.verb_span) if self.verb_span else None,
            "mubtada_span": list(self.mubtada_span) if self.mubtada_span else None,
            "khabar_span": list(self.khabar_span) if self.khabar_span else None,
            "post_verbal_span": list(self.post_verbal_span) if self.post_verbal_span else None,
            "fronted_phrase_span": list(self.fronted_phrase_span) if self.fronted_phrase_span else None,
        }


@dataclass
class ClauseTypeResult:
    clause_type: str  # "فعلية" or "اسمية"
    rule_id: str
    has_verb: bool
    main_verb: Optional[VerbRecord] = None
    all_verbs: List[VerbRecord] = field(default_factory=list)
    has_embedded_verbal_khabar: bool = False
    division: ClauseDivision = field(default_factory=ClauseDivision)
    mubtada_head: Optional[str] = None
    agreement_ok: Optional[bool] = None
    confidence: float = 1.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clause_type": self.clause_type,
            "rule_id": self.rule_id,
            "has_verb": self.has_verb,
            "main_verb": self.main_verb.to_dict() if self.main_verb else None,
            "all_verbs": [v.to_dict() for v in self.all_verbs],
            "has_embedded_verbal_khabar": self.has_embedded_verbal_khabar,
            "division": self.division.to_dict(),
            "mubtada_head": self.mubtada_head,
            "agreement_ok": self.agreement_ok,
            "confidence": self.confidence,
            "details": self.details,
        }


def check_gender_number_agreement(
    subj_gen: str,
    subj_num: str,
    verb_gen: str,
    verb_num: str,
) -> bool:
    """
    Check classical Arabic subject-verb agreement for pre-verbal subject (SVO).
    
    Rules:
      1. If subject is feminine ('f'), verb must be feminine ('f').
      2. If subject is masculine ('m'), verb must be masculine ('m')
         (unless non-human plural taking feminine singular verb).
      3. Non-human plurals ('p') typically take feminine singular ('f', 's') verb.
      4. Human masculine plurals take masculine plural ('m', 'p') verb.
      5. Dual subjects take dual verb.
      6. If features are unobserved ('na' or empty), agreement is plausible.
    """
    s_gen = subj_gen.lower() if subj_gen else "na"
    s_num = subj_num.lower() if subj_num else "na"
    v_gen = verb_gen.lower() if verb_gen else "na"
    v_num = verb_num.lower() if verb_num else "na"

    # Plural subject with feminine singular verb (canonical for non-human plurals: الكتب كتبت / السيارات مرت)
    if s_num == "p" and v_gen == "f" and v_num in ("s", "na"):
        return True

    # Check gender match if both specified
    if s_gen in ("m", "f") and v_gen in ("m", "f"):
        if s_gen != v_gen:
            # Special case: plural subject can take feminine singular verb in MSA
            if s_num == "p" and v_gen == "f":
                return True
            return False

    # Check number match if both specified
    if s_num in ("s", "d", "p") and v_num in ("s", "d", "p"):
        if s_num == "d" and v_num != "d":
            return False
        if s_num == "p" and v_num not in ("p", "s"):
            return False

    return True


class ClauseTypeDetector:
    """
    Sentence and Clause Type Detector for Ismail's sentence reader.
    
    Implements:
      - Verb detection per clause (distinguishing Kana copulas from main verbs).
      - Sentence and clause type decision (فعلية vs اسمية).
      - SVO embedded verbal predicate detection.
      - Division into logical spans.
    """

    def __init__(self, rules_path: Optional[Path] = None):
        if rules_path is None:
            rules_path = RULES_DIR / "clause_types.yaml"
        self.rules_path = rules_path
        self.rules = self._load_rules()

    def _load_rules(self) -> List[Dict[str, Any]]:
        if not self.rules_path.exists():
            return []
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []

    def _extract_word_features(self, word_entry: Dict[str, Any], setting: str = "G") -> Dict[str, Any]:
        """Extract unified POS, lemma, aspect, voice, gender, number features."""
        surf = word_entry.get("surface", word_entry.get("form", ""))
        surf_clean = strip_diacritics(surf)

        if setting == "G":
            upos = word_entry.get("upos", "X")
            lemma = word_entry.get("lemma", surf_clean)
            feats = word_entry.get("feats", {})
            if isinstance(feats, str):
                feats = {}

            aspect_raw = feats.get("Aspect", "na")
            if aspect_raw == "Perf":
                aspect = "ماض"
            elif aspect_raw == "Imp":
                aspect = "مضارع"
            else:
                aspect = "na"

            voice_raw = feats.get("Voice", "na")
            voice = "passive" if voice_raw == "Pass" else ("active" if voice_raw == "Act" else "na")

            gen_raw = feats.get("Gender", "na")
            gen = "m" if gen_raw == "Masc" else ("f" if gen_raw == "Fem" else "na")

            num_raw = feats.get("Number", "na")
            num = "s" if num_raw == "Sing" else ("d" if num_raw == "Dual" else ("p" if num_raw == "Plur" else "na"))

            person = feats.get("Person", "na")

            is_verb = (upos == "VERB") or (upos == "AUX" and surf_clean in COPULA_LEMMAS)
            is_noun = upos in ("NOUN", "PROPN", "PRON", "ADJ", "NUM", "DET")
            is_adp = (upos == "ADP")
            is_cconj = (upos == "CCONJ")
            is_punct = (upos == "PUNCT")

            return {
                "surface": surf_clean,
                "lemma": strip_diacritics(lemma),
                "upos": upos,
                "is_verb": is_verb,
                "is_noun": is_noun,
                "is_adp": is_adp,
                "is_cconj": is_cconj,
                "is_punct": is_punct,
                "aspect": aspect,
                "voice": voice,
                "gen": gen,
                "num": num,
                "person": person,
            }
        else:
            # Setting C (CAMeL analyses)
            analyses = word_entry.get("analyses", [])
            top = analyses[0] if analyses else {}
            pos = str(top.get("pos", "unk"))
            lemma = str(top.get("lex", surf_clean))

            asp_raw = str(top.get("asp", "na"))
            if asp_raw == "p":
                aspect = "ماض"
            elif asp_raw == "i":
                aspect = "مضارع"
            elif asp_raw == "c":
                aspect = "أمر"
            else:
                aspect = "na"

            vox_raw = str(top.get("vox", "na"))
            voice = "passive" if vox_raw == "p" else ("active" if vox_raw == "a" else "na")

            gen = str(top.get("gen", "na"))
            num = str(top.get("num", "na"))
            person = str(top.get("per", "na"))

            is_verb = pos.startswith("verb")
            is_noun = pos in ("noun", "noun_prop", "pron", "pron_dem", "pron_rel", "adj", "noun_num")
            is_adp = (pos == "prep") or (surf_clean in PREPOSITION_WORDS)
            is_cconj = (pos == "conj") or (surf_clean in ("و", "ف", "ثم", "أو", "بل", "لكن", "أم"))
            is_punct = (pos == "punc") or (surf_clean in "،؛؟!؟.,:;()[]{}<>«»\"'-/\\—–…")

            return {
                "surface": surf_clean,
                "lemma": strip_diacritics(lemma),
                "pos": pos,
                "is_verb": is_verb,
                "is_noun": is_noun,
                "is_adp": is_adp,
                "is_cconj": is_cconj,
                "is_punct": is_punct,
                "aspect": aspect,
                "voice": voice,
                "gen": gen,
                "num": num,
                "person": person,
            }

    def _is_copula(self, feat: Dict[str, Any]) -> bool:
        """Check if verb/token is a copula (كان or sister)."""
        surf = feat["surface"]
        lem = feat["lemma"]
        return (
            surf in COPULA_LEMMAS
            or lem in COPULA_LEMMAS
            or surf in KANA_LEMMAS
            or lem in KANA_LEMMAS
            or surf in KADA_LEMMAS
            or lem in KADA_LEMMAS
        )

    def find_verbs(
        self,
        words: List[Dict[str, Any]],
        opener: Optional[OpenerRecord] = None,
        setting: str = "G",
    ) -> Tuple[Optional[VerbRecord], List[VerbRecord]]:
        """
        Step 2: Find all verbs in the clause.
        
        Distinguishes copula verbs (كان وأخواتها acting as openers) from main lexical verbs.
        Returns (main_verb, all_verbs).
        """
        all_verbs: List[VerbRecord] = []
        main_verb: Optional[VerbRecord] = None

        opener_class = opener.opener_class if opener else ""
        opener_word = opener.word if opener else ""

        for idx, w in enumerate(words):
            feat = self._extract_word_features(w, setting=setting)
            if not feat["is_verb"]:
                continue

            copula_flag = self._is_copula(feat)

            # If this verb matches the opener word and clause opened with a kana/kada sister, it's copula opener
            if idx == 0 and (opener_class in ("kana_sister", "kada_sister") or copula_flag):
                copula_flag = True

            v_rec = VerbRecord(
                index=idx,
                surface=feat["surface"],
                lemma=feat["lemma"],
                aspect=feat["aspect"],
                voice=feat["voice"],
                gender=feat["gen"],
                number=feat["num"],
                person=feat["person"],
                is_copula=copula_flag,
                rule_id="verb_detected",
            )
            all_verbs.append(v_rec)

            if main_verb is None and not copula_flag:
                main_verb = v_rec

        return main_verb, all_verbs

    def decide_type(
        self,
        words: List[Dict[str, Any]],
        opener: Optional[OpenerRecord] = None,
        connector: Optional[ConnectorRecord] = None,
        next_idx: int = 0,
        setting: str = "G",
    ) -> ClauseTypeResult:
        """
        Step 3: Decide clause type (فعلية vs اسمية) and divide constituent spans.
        
        Procedure:
          1. Find all verbs and the main lexical verb (Step 2).
          2. Skip initial connectors and openers up to next_idx.
          3. Inspect the first substantive constituent after openers/connectors:
             - Verb first → فعلية (VSO).
             - Noun or pronoun first → اسمية:
                 - If an agreeing verb follows → embedded جملة فعلية as خبر!
                 - Otherwise → single word or prepositional phrase خبر.
             - Prepositional phrase (جار ومجرور / ظرف):
                 - If followed by a verb → فعلية (fronted modifier).
                 - If followed by a noun without verb → اسمية (خبر مقدم + مبتدأ مؤخر).
             - Inna / Kana openers → اسمية (منسوخة), with embedded verbal predicate if verb follows.
             - No verb anywhere → اسمية.
        """
        clause_len = len(words)
        if clause_len == 0:
            return ClauseTypeResult(
                clause_type="اسمية",
                rule_id="type_nominal_mufrad_khabar",
                has_verb=False,
            )

        # 1. Find verbs in clause (Step 2)
        main_verb, all_verbs = self.find_verbs(words, opener=opener, setting=setting)
        has_verb = (main_verb is not None)

        opener_span = (0, next_idx) if next_idx > 0 else None
        division = ClauseDivision(opener_span=opener_span)

        # 2. Extract features of words starting from next_idx
        substantive_tokens: List[Tuple[int, Dict[str, Any]]] = []
        for i in range(next_idx, clause_len):
            feat = self._extract_word_features(words[i], setting=setting)
            if feat["is_punct"] or feat["is_cconj"]:
                continue
            # If word is a verbal particle opener like قد / سـ / سوف, note and skip
            if feat["surface"] in ("قد", "س", "سوف", "لقد", "فقد", "لم", "لن", "لا", "ما"):
                continue
            substantive_tokens.append((i, feat))

        # If no substantive tokens remaining after openers
        if not substantive_tokens:
            c_type = "فعلية" if has_verb else "اسمية"
            rule_id = "type_verbal_vso" if has_verb else "type_nominal_mufrad_khabar"
            if main_verb:
                division.verb_span = (main_verb.index, main_verb.index + 1)
                division.post_verbal_span = (main_verb.index + 1, clause_len)
            return ClauseTypeResult(
                clause_type=c_type,
                rule_id=rule_id,
                has_verb=has_verb,
                main_verb=main_verb,
                all_verbs=all_verbs,
                division=division,
            )

        first_sub_idx, first_feat = substantive_tokens[0]

        # 3. Check for Opener influence (Inna sisters & Kana sisters)
        opener_class = opener.opener_class if opener else ""

        # Case A: Opened by Inna or Kana sisters
        if opener_class in ("inna_sister", "kana_sister", "kada_sister"):
            rule_id = "type_inna_nominal" if opener_class == "inna_sister" else "type_kana_nominal"
            mubtada_head = first_feat["surface"]

            if main_verb is not None and main_verb.index > first_sub_idx:
                # Verb follows the ism in the clause -> embedded verbal predicate!
                agrees = check_gender_number_agreement(
                    subj_gen=first_feat["gen"],
                    subj_num=first_feat["num"],
                    verb_gen=main_verb.gender,
                    verb_num=main_verb.number,
                )
                division.mubtada_span = (first_sub_idx, main_verb.index)
                division.khabar_span = (main_verb.index, clause_len)
                division.verb_span = (main_verb.index, main_verb.index + 1)
                return ClauseTypeResult(
                    clause_type="اسمية",
                    rule_id=rule_id,
                    has_verb=True,
                    main_verb=main_verb,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=True,
                    division=division,
                    mubtada_head=mubtada_head,
                    agreement_ok=agrees,
                    details={"opener": opener_class, "ism_index": first_sub_idx},
                )
            else:
                # Mufrad or shibh jumla khabar
                split_pt = min(first_sub_idx + 1, clause_len)
                division.mubtada_span = (first_sub_idx, split_pt)
                division.khabar_span = (split_pt, clause_len) if split_pt < clause_len else None
                return ClauseTypeResult(
                    clause_type="اسمية",
                    rule_id=rule_id,
                    has_verb=False,
                    main_verb=None,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=False,
                    division=division,
                    mubtada_head=mubtada_head,
                    details={"opener": opener_class, "ism_index": first_sub_idx},
                )

        # Case B: First substantive element is a Verb -> فعلية (VSO)
        if first_feat["is_verb"] and not self._is_copula(first_feat):
            v_idx = first_sub_idx
            division.verb_span = (v_idx, v_idx + 1)
            division.post_verbal_span = (v_idx + 1, clause_len)
            return ClauseTypeResult(
                clause_type="فعلية",
                rule_id="type_verbal_vso",
                has_verb=True,
                main_verb=main_verb or VerbRecord(
                    index=v_idx,
                    surface=first_feat["surface"],
                    lemma=first_feat["lemma"],
                    aspect=first_feat["aspect"],
                    voice=first_feat["voice"],
                    gender=first_feat["gen"],
                    number=first_feat["num"],
                    person=first_feat["person"],
                ),
                all_verbs=all_verbs,
                has_embedded_verbal_khabar=False,
                division=division,
            )

        # Case C: First substantive element is a Preposition (جار ومجرور) or Adverb (ظرف)
        if first_feat["is_adp"] or first_feat["surface"] in PREPOSITION_WORDS:
            if main_verb is not None and main_verb.index > first_sub_idx:
                # Fronted modifier before the verb: في الصباح سافر زيد
                division.fronted_phrase_span = (first_sub_idx, main_verb.index)
                division.verb_span = (main_verb.index, main_verb.index + 1)
                division.post_verbal_span = (main_verb.index + 1, clause_len)
                return ClauseTypeResult(
                    clause_type="فعلية",
                    rule_id="type_fronted_shibh_jumla_verbal",
                    has_verb=True,
                    main_verb=main_verb,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=False,
                    division=division,
                    details={"fronted": "جار ومجرور"},
                )
            else:
                # Fronted predicate: في الدار رجل
                # Split after prepositional phrase (typically 2 words)
                split_pt = min(first_sub_idx + 2, clause_len)
                division.khabar_span = (first_sub_idx, split_pt)
                division.mubtada_span = (split_pt, clause_len) if split_pt < clause_len else None
                return ClauseTypeResult(
                    clause_type="اسمية",
                    rule_id="type_fronted_shibh_jumla_nominal",
                    has_verb=False,
                    main_verb=None,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=False,
                    division=division,
                    details={"fronted_khabar": "شبه جملة"},
                )

        # Case D: First substantive element is a Noun / Pronoun / Proper Noun
        if first_feat["is_noun"] or first_feat["surface"] in PRONOUN_LEMMAS or first_feat["surface"] in DEMONSTRATIVE_LEMMAS or first_feat["surface"] in REL_PRONOUNS:
            mubtada_head = first_feat["surface"]

            # Check if a non-copula verb follows in this clause
            if main_verb is not None and main_verb.index > first_sub_idx:
                agrees = check_gender_number_agreement(
                    subj_gen=first_feat["gen"],
                    subj_num=first_feat["num"],
                    verb_gen=main_verb.gender,
                    verb_num=main_verb.number,
                )
                division.mubtada_span = (first_sub_idx, main_verb.index)
                division.khabar_span = (main_verb.index, clause_len)
                division.verb_span = (main_verb.index, main_verb.index + 1)

                return ClauseTypeResult(
                    clause_type="اسمية",
                    rule_id="type_nominal_embedded_verbal",
                    has_verb=True,
                    main_verb=main_verb,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=True,
                    division=division,
                    mubtada_head=mubtada_head,
                    agreement_ok=agrees,
                    details={"subject_index": first_sub_idx, "verb_index": main_verb.index},
                )
            else:
                # No following verb -> nominal sentence with mufrad or shibh jumla khabar
                # Simple boundary heuristic: mubtada is the initial noun (or noun+adj), khabar is the rest
                split_pt = min(first_sub_idx + 1, clause_len)
                # If next word is an adjective modifying mubtada, include it in mubtada span
                if split_pt < clause_len:
                    next_feat = self._extract_word_features(words[split_pt], setting=setting)
                    if next_feat.get("upos") == "ADJ" or next_feat.get("pos") == "adj":
                        split_pt = min(split_pt + 1, clause_len)

                division.mubtada_span = (first_sub_idx, split_pt)
                division.khabar_span = (split_pt, clause_len) if split_pt < clause_len else None

                return ClauseTypeResult(
                    clause_type="اسمية",
                    rule_id="type_nominal_mufrad_khabar",
                    has_verb=False,
                    main_verb=None,
                    all_verbs=all_verbs,
                    has_embedded_verbal_khabar=False,
                    division=division,
                    mubtada_head=mubtada_head,
                    details={"subject_index": first_sub_idx},
                )

        # Fallback / Default
        if has_verb and main_verb is not None:
            division.verb_span = (main_verb.index, main_verb.index + 1)
            division.post_verbal_span = (main_verb.index + 1, clause_len)
            return ClauseTypeResult(
                clause_type="فعلية",
                rule_id="type_verbal_vso",
                has_verb=True,
                main_verb=main_verb,
                all_verbs=all_verbs,
                has_embedded_verbal_khabar=False,
                division=division,
            )
        else:
            return ClauseTypeResult(
                clause_type="اسمية",
                rule_id="type_nominal_mufrad_khabar",
                has_verb=False,
                division=division,
            )

    def build_clause_frame(
        self,
        type_res: ClauseTypeResult,
        words: List[Dict[str, Any]],
        opener: Optional[OpenerRecord] = None,
        connector: Optional[ConnectorRecord] = None,
        clause_id: Optional[str] = None,
        clause_text: Optional[str] = None,
    ) -> ClauseFrame:
        """
        Assemble a validated ClauseFrame object from the ClauseTypeResult.
        """
        if clause_text is None:
            clause_text = " ".join(
                w.get("surface", w.get("form", "")) for w in words
            )

        frame = ClauseFrame(
            type=type_res.clause_type,
            id=clause_id,
            text=clause_text,
            opener=opener,
            connector=connector,
        )

        div = type_res.division

        if type_res.clause_type == "فعلية":
            if type_res.main_verb:
                frame.slots["فعل"] = type_res.main_verb.surface
            if div.fronted_phrase_span:
                s, e = div.fronted_phrase_span
                frame.slots["جار ومجرور"].append(" ".join(words[i].get("surface", "") for i in range(s, e)))
        else:
            # اسمية
            if div.mubtada_span:
                s, e = div.mubtada_span
                frame.slots["مبتدأ"] = " ".join(words[i].get("surface", "") for i in range(s, e))

            if type_res.has_embedded_verbal_khabar and type_res.main_verb:
                # Embedded verbal predicate as ClauseFrame
                verb_s, verb_e = div.khabar_span if div.khabar_span else (type_res.main_verb.index, len(words))
                embedded_text = " ".join(words[i].get("surface", "") for i in range(verb_s, verb_e))
                embedded_frame = ClauseFrame(
                    type="فعلية",
                    id=f"{clause_id}_emb_khabar" if clause_id else None,
                    text=embedded_text,
                    embedded_relation="خبر",
                )
                embedded_frame.slots["فعل"] = type_res.main_verb.surface
                frame.slots["خبر"] = embedded_frame
                frame.embedded.append(embedded_frame)
            elif div.khabar_span:
                s, e = div.khabar_span
                frame.slots["خبر"] = " ".join(words[i].get("surface", "") for i in range(s, e))

        return frame
