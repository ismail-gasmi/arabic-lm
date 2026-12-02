"""
Rule-based Arabic Clause Opener and Nawasikh Detector (Task 12 Step P2).

Identifies clause openers, their syntactic classes, and their case/mood effects:
  - إنّ وأخواتها: اسمها منصوب، خبرها مرفوع (inna_sister)
  - كان وأخواتها: اسمها مرفوع، خبرها منصوب (kana_sister)
  - كاد وأخواتها: اسمها مرفوع، خبرها جملة مضارعة في محل نصب (kada_sister)
  - أدوات النفي: لم (جزم)، لن (نصب)، لا (نفي/نهي)، ما، ليس
  - أدوات الاستفهام: هل، الهمزة، من، ما، أين، متى، كيف...
  - أدوات الشرط: إنْ، إذا، إذ، لو، لولا، كلما...
  - أدوات النداء: يا، أيا، هيا
  - أدوات الاستقبال والتوكيد: قد، سوف، السين (سـ)
  - أدوات النصب والجزم للفعل المضارع
  - فض الاشتباه لعائلة أن / إن غير المشكولة (أنْ vs أنّ vs إنْ vs إنّ)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.frame import ConnectorRecord, OpenerRecord
from structure.segmenter import strip_diacritics

# Nawasikh Lemmas
INNA_LEMMAS: Set[str] = {
    "إن", "ان", "أن", "إِنَّ", "أَنَّ", "كأن", "كَأَنَّ",
    "لكن", "لَكِنَّ", "ليت", "لَيْتَ", "لعل", "لَعَلَّ",
}

KANA_LEMMAS: Set[str] = {
    "كان", "أصبح", "اصبح", "أمسى", "امسى", "أضحى", "اضحى",
    "بات", "ظل", "صار", "ليس", "زال", "مازال", "ما زال",
    "برح", "ما برح", "انفك", "ما انفك", "فتئ", "ما فتئ", "دام", "ما دام",
}

KADA_LEMMAS: Set[str] = {
    "كاد", "تكاد", "يكاد", "أوشك", "عسى", "شرع", "بدأ", "طفق", "جعل",
}

NEG_PARTICLES: Set[str] = {"لا", "لم", "لن", "ما", "ليس", "لات"}

QAWL_LEMMAS: Set[str] = {
    "قال", "قالت", "يقول", "تقول", "نقول", "قيل", "أقول", "قائل", "قائلا", "صرح", "أكد",
}

COORDINATING_CONNECTORS: Set[str] = {"و", "ف", "ثم", "أو", "لكن", "بل", "أم"}

SUBORDINATING_CONNECTORS: Set[str] = {
    "حيث", "حيثما", "عندما", "بينما", "ريثما", "إذا", "إذ", "كلما", "لو", "لولا", "لأن", "لئن",
}

REL_PRONOUNS: Set[str] = {
    "الذي", "التي", "الذين", "اللواتي", "اللاتي", "اللتان", "اللذان", "اللتين", "اللذين",
}


def _word_surf(w: Optional[Dict[str, Any]]) -> str:
    if not w:
        return ""
    return str(w.get("surface") or w.get("form") or "")


def _word_lem(w: Optional[Dict[str, Any]]) -> str:
    if not w:
        return ""
    a = w.get("analyses", [{}])[0] if w.get("analyses") else {}
    return str(a.get("lex") or w.get("lemma") or "")


def _word_pos(w: Optional[Dict[str, Any]]) -> str:
    if not w:
        return ""
    a = w.get("analyses", [{}])[0] if w.get("analyses") else {}
    return str(a.get("pos") or w.get("upos", "").lower() or "")


class OpenerDetector:
    """
    Detector for clause openers, nawasikh, and grammatical tools.
    Integrates classical rules from `rules/openers.yaml`.
    """

    def __init__(self, rules_path: Optional[Path] = None):
        if rules_path is None:
            rules_path = RULES_DIR / "openers.yaml"
        self.rules_path = rules_path
        self.rules = self._load_rules()

    def _load_rules(self) -> List[Dict[str, Any]]:
        if not self.rules_path.exists():
            return []
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []

    def disambiguate_in_an(
        self,
        form: str,
        following_words: List[Dict[str, Any]],
        prev_word: Optional[Dict[str, Any]] = None,
        is_sent_initial: bool = False,
    ) -> Tuple[str, str, str, Dict[str, str]]:
        """
        Disambiguate unvowelled أن / ان / إن.
        Returns (resolved_lemma, opener_class, rule_id, case_effect).
        """
        clean_form = strip_diacritics(form)
        w0 = following_words[0] if following_words else None
        w1 = following_words[1] if len(following_words) > 1 else None

        w0_pos = _word_pos(w0)
        w0_surf = strip_diacritics(_word_surf(w0))
        w1_pos = _word_pos(w1)

        is_following_verb = (
            w0_pos == "verb"
            or (w0_pos in ("part", "aux") and w1_pos == "verb")
            or w0_surf in ("لا", "لم", "لن", "قد")
        )

        prev_lem = strip_diacritics(_word_lem(prev_word))
        prev_surf = strip_diacritics(_word_surf(prev_word))
        is_after_qawl = (prev_lem in QAWL_LEMMAS or prev_surf in ("قال", "قالت", "صرح", "\"", ":", "،", "-"))

        if is_following_verb:
            # Verbal follower -> أنْ (nasb) or إنْ (conditional)
            if form.startswith("إ") or (clean_form == "إن" and is_sent_initial):
                return "إِن", "conditional_jazim", "disambig_in_vs_inna", {"فعل": "مجزوم"}
            return "أَن", "nasb_tool", "disambig_an_vs_anna", {"فعل": "منصوب"}
        else:
            # Nominal follower -> أنّ or إنّ (inna sisters)
            if is_sent_initial or is_after_qawl or form.startswith("إ"):
                return "إِنَّ", "inna_sister", "disambig_in_vs_inna", {"اسم": "منصوب", "خبر": "مرفوع"}
            return "أَنَّ", "inna_sister", "disambig_an_vs_anna", {"اسم": "منصوب", "خبر": "مرفوع"}

    def detect_opener(
        self,
        clause_words: List[Dict[str, Any]],
        prev_context: Optional[Dict[str, Any]] = None,
        is_sent_initial: bool = False,
    ) -> Tuple[Optional[ConnectorRecord], Optional[OpenerRecord], int]:
        """
        Analyze the start of a clause to extract:
          - Optional connector (و، ف، ثم، أو، لكن، بل، أم)
          - Optional opener tool record
          - The token index where the core clause body begins
        """
        if not clause_words:
            return None, None, 0

        idx = 0
        w0 = clause_words[0]
        w0_surf = strip_diacritics(_word_surf(w0))
        w0_a = w0.get("analyses", [{}])[0] if w0.get("analyses") else {}
        w0_pos = _word_pos(w0)
        w0_prc1 = w0_a.get("prc1", "0")
        w0_prc2 = w0_a.get("prc2", "0")

        connector_rec: Optional[ConnectorRecord] = None
        opener_rec: Optional[OpenerRecord] = None

        # 1. Check for standalone coordinating connector at start of clause
        if w0_surf in COORDINATING_CONNECTORS and w0_pos in ("conj", "cconj", "part", "sconj"):
            rule_id = f"rabt_{w0_surf}" if w0_surf in ("ثم", "لكن", "بل", "حتى") else ("rabt_waw" if w0_surf == "و" else "rabt_fa")
            connector_rec = ConnectorRecord(
                word=_word_surf(w0),
                relation="coordinating",
            )
            idx += 1
        elif w0_prc1 in ("wa_conj", "fa_conj") or w0_prc2 in ("wa_conj", "fa_conj"):
            c_char = "و" if "wa" in w0_prc1 or "wa" in w0_prc2 else "ف"
            connector_rec = ConnectorRecord(
                word=c_char,
                relation="proclitic",
            )
        elif len(w0_surf) > 1 and w0_surf[0] in ("و", "ف") and w0_surf[1:] in (
            "لم", "لن", "لا", "ما", "قد", "هل", "إن", "أن", "كان", "كانت", "سوف", "ليس"
        ):
            c_char = w0_surf[0]
            connector_rec = ConnectorRecord(
                word=c_char,
                relation="proclitic",
            )

        # Words available after connector
        avail = clause_words[idx:]
        if not avail:
            return connector_rec, None, idx

        curr_w = avail[0]
        curr_surf = strip_diacritics(_word_surf(curr_w))
        curr_a = curr_w.get("analyses", [{}])[0] if curr_w.get("analyses") else {}
        curr_pos = _word_pos(curr_w)
        curr_lem = strip_diacritics(_word_lem(curr_w))
        curr_prc1 = curr_a.get("prc1", "0")

        # Strip proclitic connector from stem if attached
        stem_surf = curr_surf
        if connector_rec and connector_rec.relation == "proclitic" and curr_surf.startswith(connector_rec.word) and len(curr_surf) > 1:
            stem_surf = curr_surf[len(connector_rec.word):]

        next_avail = avail[1:]

        # 2. Check for unvowelled أن / ان / إن family
        if curr_surf in ("أن", "ان", "إن") or (curr_pos in ("sconj", "conj_sub") and curr_lem in ("أن", "ان", "إن", "أَنَّ", "أَنْ", "إِنَّ")):
            lem, cls, r_id, eff = self.disambiguate_in_an(
                curr_surf,
                next_avail,
                prev_word=clause_words[idx - 1] if idx > 0 else prev_context,
                is_sent_initial=(idx == 0 and is_sent_initial),
            )
            opener_rec = OpenerRecord(
                word=_word_surf(curr_w),
                class_=cls,
                case_effect=eff,
                rule_id=r_id,
                disambiguated_lemma=lem,
            )
            return connector_rec, opener_rec, idx + 1

        # Cliticized complementizers (أنه، بأن، لأن، كأنه...)
        if curr_surf in ("أنه", "أنها", "أنهم", "بأنه", "بأنها", "لأنه", "لأنها", "بأن", "لأن", "فإن", "وأن"):
            opener_rec = OpenerRecord(
                word=_word_surf(curr_w),
                class_="inna_sister",
                case_effect={"اسم": "منصوب", "خبر": "مرفوع"},
                rule_id="opener_anna" if "أن" in curr_surf else "opener_inna",
                disambiguated_lemma="أَنَّ" if "أن" in curr_surf else "إِنَّ",
            )
            return connector_rec, opener_rec, idx + 1

        # 3. Check for Inna sisters: كأن، لكنّ، ليت، لعل
        if curr_lem in INNA_LEMMAS or curr_surf in ("كأن", "كأنه", "لكن", "لكنه", "ليت", "لعل", "لعله"):
            r_map = {
                "كأن": "opener_kaanna", "لكن": "opener_lakinna", "ليت": "opener_layta", "لعل": "opener_laalla"
            }
            r_id = r_map.get(curr_surf[:3], "opener_inna")
            opener_rec = OpenerRecord(
                word=_word_surf(curr_w),
                class_="inna_sister",
                case_effect={"اسم": "منصوب", "خبر": "مرفوع"},
                rule_id=r_id,
                disambiguated_lemma=curr_lem or curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 4. Check for Kana sisters
        if curr_lem in KANA_LEMMAS or curr_surf in ("كان", "كانت", "يكون", "تكون", "أصبح", "صار", "ليس", "مازال", "ما زال"):
            r_id = "opener_kana_istimrar" if "زال" in curr_surf or "برح" in curr_surf else "opener_kana_core"
            opener_rec = OpenerRecord(
                word=_word_surf(curr_w),
                class_="kana_sister",
                case_effect={"اسم": "مرفوع", "خبر": "منصوب"},
                rule_id=r_id,
                disambiguated_lemma=curr_lem or curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 5. Check for Kada sisters (أفعال المقاربة والشروع)
        if curr_lem in KADA_LEMMAS or curr_surf in ("كاد", "تكاد", "يكاد", "أوشك", "عسى", "شرع"):
            opener_rec = OpenerRecord(
                word=_word_surf(curr_w),
                class_="kada_sister",
                case_effect={"اسم": "مرفوع", "خبر": "جملة مضارعة في محل نصب"},
                rule_id="opener_afal_muqaraba",
                disambiguated_lemma=curr_lem or curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 6. Check for Negative tools: لم, لن, لا, ما, ليس
        if curr_surf in ("لم", "لَمْ") or stem_surf in ("لم", "لَمْ"):
            opener_rec = OpenerRecord(
                word="لم",
                class_="jazm_negative",
                case_effect={"فعل": "مجزوم"},
                rule_id="opener_nafy_lam",
                disambiguated_lemma="لَمْ",
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("لن", "لَنْ") or stem_surf in ("لن", "لَنْ"):
            opener_rec = OpenerRecord(
                word="لن",
                class_="nasb_negative",
                case_effect={"فعل": "منصوب"},
                rule_id="opener_nafy_lan",
                disambiguated_lemma="لَنْ",
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("لا", "لَا") or stem_surf in ("لا", "لَا"):
            opener_rec = OpenerRecord(
                word="لا",
                class_="negative_or_prohibitive",
                case_effect={"فعل": "مجزوم (ناهية) أو مرفوع (نافية)"},
                rule_id="opener_nafy_la",
                disambiguated_lemma="لَا",
            )
            return connector_rec, opener_rec, idx + 1
        elif (curr_surf in ("ما", "مَا") or stem_surf in ("ما", "مَا")) and (
            curr_pos in ("part", "adv", "part_neg", "pron_rel")
            or curr_lem in ("مَا", "ما")
            or (next_avail and (_word_pos(next_avail[0]) == "verb" or _word_surf(next_avail[0]).startswith(("ي", "ت", "ن", "أ", "س"))))
        ):
            opener_rec = OpenerRecord(
                word="ما",
                class_="negative",
                case_effect={},
                rule_id="opener_nafy_ma",
                disambiguated_lemma="مَا",
            )
            return connector_rec, opener_rec, idx + 1

        # 7. Check for Verbal particles: قد, سوف, السين (سـ)
        if curr_surf in ("قد", "قَدْ", "لقد", "فقد") or stem_surf in ("قد", "قَدْ"):
            opener_rec = OpenerRecord(
                word="قد",
                class_="verbal_particle",
                case_effect={},
                rule_id="opener_qad",
                disambiguated_lemma="قَدْ",
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("سوف", "سَوْفَ") or stem_surf in ("سوف", "سَوْفَ"):
            opener_rec = OpenerRecord(
                word="سوف",
                class_="verbal_future_particle",
                case_effect={},
                rule_id="opener_seen_sawfa",
                disambiguated_lemma="سَوْفَ",
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("س", "سَـ") or curr_prc1 == "sa_fut" or stem_surf in ("س", "سَـ"):
            opener_rec = OpenerRecord(
                word="س",
                class_="verbal_future_particle",
                case_effect={},
                rule_id="opener_seen_sawfa",
                disambiguated_lemma="سَـ",
            )
            inc = 1 if curr_surf in ("س", "سَـ") else 0
            return connector_rec, opener_rec, idx + inc

        # 8. Check for Interrogative tools: هل, أ
        if curr_surf in ("هل", "هَلْ") or stem_surf in ("هل", "هَلْ"):
            opener_rec = OpenerRecord(
                word="هل",
                class_="interrogative",
                case_effect={},
                rule_id="opener_istifham_hal",
                disambiguated_lemma="هَلْ",
            )
            return connector_rec, opener_rec, idx + 1

        # 9. Check for Conditional tools: إذا, إذ, لو, لولا, كلما
        if curr_surf in ("إذا", "إِذَا", "إذ", "إِذْ", "لو", "لَوْ", "لولا", "لَوْلَا", "كلما"):
            opener_rec = OpenerRecord(
                word=curr_surf,
                class_="conditional_non_jazim",
                case_effect={},
                rule_id="opener_shart_ghayr_jazim",
                disambiguated_lemma=curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 10. Check for Vocative tools: يا, أيا, هيا
        if curr_surf in ("يا", "يَا", "أيا", "هيا"):
            opener_rec = OpenerRecord(
                word=curr_surf,
                class_="vocative",
                case_effect={"منادى": "منصوب أو مبني على الضم في محل نصب"},
                rule_id="opener_nida",
                disambiguated_lemma=curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 11. Check for Relative pronoun openers (صلة الموصول)
        if curr_surf in REL_PRONOUNS or curr_pos == "pron_rel":
            opener_rec = OpenerRecord(
                word=curr_surf,
                class_="relative_pronoun",
                case_effect={},
                rule_id="rabt_mawsool",
                disambiguated_lemma=curr_surf,
            )
            return connector_rec, opener_rec, idx + 1

        # 12. Check for Subordinating connectors: حيث، عندما، بينما، حتى
        if curr_surf in ("حيث", "حَيْثُ", "حيثما"):
            opener_rec = OpenerRecord(
                word=curr_surf,
                class_="subordinator",
                case_effect={},
                rule_id="rabt_haythu",
                disambiguated_lemma="حَيْثُ",
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("عندما", "بينما", "ريثما"):
            opener_rec = OpenerRecord(
                word=curr_surf,
                class_="subordinator",
                case_effect={},
                rule_id="rabt_indama",
                disambiguated_lemma=curr_surf,
            )
            return connector_rec, opener_rec, idx + 1
        elif curr_surf in ("حتى", "حَتَّى") and next_avail and next_avail[0].get("analyses", [{}])[0].get("pos") == "verb":
            opener_rec = OpenerRecord(
                word="حتى",
                class_="nasb_subordinator",
                case_effect={"فعل": "منصوب"},
                rule_id="rabt_hatta",
                disambiguated_lemma="حَتَّى",
            )
            return connector_rec, opener_rec, idx + 1

        # No opener detected
        return connector_rec, None, idx
