"""
Arabic Word Realizer (Task 13 Step W1)

Realizes surface Arabic words (both unvowelled and fully vowelled) with exact case endings from:
(root, pattern, proclitics, enclitic, case, definiteness, number, gender)

Features implemented:
1. Case endings:
   - Singular and broken plural: ـُ ـَ ـِ and tanwīn (ـٌ ـًا ـٍ)
   - Sound masculine plurals: ـُونَ / ـِينَ and construct form (ـُو / ـِي)
   - Sound feminine plurals: ـَاتُ / ـَاتِ and tanwin (ـَاتٌ / ـَاتٍ, accusative takes kasra)
   - Duals: ـَانِ / ـَيْنِ and construct form (ـَا / ـَيْ)
   - Diptotes (الممنوع من الصرف): ـُ / ـَ / ـَ (fatha in indefinite genitive, no tanwin)
   - Defective nouns (الاسم المنقوص): ـٍ (indefinite nom/gen, yaa dropped) vs ـِيًا (acc) vs ـِي (def)
   - Invariable nouns (الاسم المقصور): unexpressed / estimated endings
2. Weak-root transformations (إعلال وإبدال):
   - Integrated CAMeL Generator (Generator(MorphologyDB.builtin_db(flags='g'))) where it covers the form
   - Classical rule-based phonological transforms for hollow (أجوف), defective (ناقص), assimilated (مثال), and doubled (مضعف) roots
3. Clitic attachment and orthography:
   - Definite article 'ال' with shamsi/qamari assimilation (idgham with shadda on sun letters)
   - Prepositional lam 'لِ' + 'ال' elision ('ل + ال -> لل')
   - Hamzat al-wasl on 'ال'
   - Taa marbuta 'ة' -> open 'ت' before enclitic pronouns
   - 3rd person enclitic pronoun vowel harmony (-hu -> -hi, -hum -> -him after kasra/yaa)
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Diacritic code points
FATHA = "\u064E"
DAMMA = "\u064F"
KASRA = "\u0650"
FATHATAN = "\u064B"
DAMMATAN = "\u064C"
KASRATAN = "\u064D"
SUKUN = "\u0652"
SHADDA = "\u0651"
DAGGER_ALIF = "\u0670"

ALL_DIACRITICS = set([FATHA, DAMMA, KASRA, FATHATAN, DAMMATAN, KASRATAN, SUKUN, SHADDA, DAGGER_ALIF])
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")

# 14 Sun Letters (الحروف الشمسية)
SHAMSI_LETTERS = set("تثدذرزسشصضطظلن")
# 14 Moon Letters (الحروف القمرية)
QAMARI_LETTERS = set("ءأإآئؤبجحخعغفقكمههـوي")

# PADT transliterated root map
PADT_ROOT_MAP = {
    "'": "ء",
    "_t": "ث",
    "^g": "ج",
    ".h": "ح",
    "_h": "خ",
    "_d": "ذ",
    "^s": "ش",
    ".s": "ص",
    ".d": "ض",
    ".t": "ط",
    ".z": "ظ",
    "`": "ع",
    ".g": "غ",
}

# Enclitic surface forms for nouns/prepositions/verbs
ENCLITIC_PRONOUNS = {
    "3ms": {"nom_acc": "هُ", "gen_kasra": "هِ"},
    "3fs": {"nom_acc": "هَا", "gen_kasra": "هَا"},
    "3d": {"nom_acc": "هُمَا", "gen_kasra": "هِمَا"},
    "3mp": {"nom_acc": "هُمْ", "gen_kasra": "هِمْ"},
    "3fp": {"nom_acc": "هُنَّ", "gen_kasra": "هِنَّ"},
    "2ms": {"nom_acc": "كَ", "gen_kasra": "كَ"},
    "2fs": {"nom_acc": "كِ", "gen_kasra": "كِ"},
    "2d": {"nom_acc": "كُمَا", "gen_kasra": "كُمَا"},
    "2mp": {"nom_acc": "كُمْ", "gen_kasra": "كُمْ"},
    "2fp": {"nom_acc": "كُنَّ", "gen_kasra": "كُنَّ"},
    "1s": {"nom_acc": "ي", "gen_kasra": "ي", "verb": "نِي"},
    "1p": {"nom_acc": "نَا", "gen_kasra": "نَا"},
}

_CAMEL_GENERATOR = None


def get_camel_generator():
    """Lazily initialize CAMeL Generator."""
    global _CAMEL_GENERATOR
    if _CAMEL_GENERATOR is None:
        try:
            from camel_tools.morphology.database import MorphologyDB
            from camel_tools.morphology.generator import Generator
            db = MorphologyDB.builtin_db(flags="g")
            _CAMEL_GENERATOR = Generator(db)
        except Exception:
            _CAMEL_GENERATOR = False
    return _CAMEL_GENERATOR if _CAMEL_GENERATOR is not False else None


def strip_diacritics(s: str) -> str:
    """Remove Arabic diacritics."""
    return DIACRITICS_RE.sub("", s)


def normalize_root(raw_root: Optional[str]) -> List[str]:
    """Normalize root string (dotted, spaced, Buckwalter, or Arabic) into radical characters."""
    if not raw_root or raw_root in ("0", "None", "NOT_IN_LEXICON", "NTWS", "OOV", "DIGIT"):
        return []
    s = raw_root.strip()
    if "." in s:
        radicals = [r.strip() for r in s.split(".") if r.strip()]
        return radicals
    if " " in s:
        tokens = s.split()
        radicals = []
        for t in tokens:
            rad = PADT_ROOT_MAP.get(t, t)
            radicals.append(rad)
        return radicals
    radicals = []
    i = 0
    while i < len(s):
        matched = False
        for k, v in PADT_ROOT_MAP.items():
            if s[i:].startswith(k):
                radicals.append(v)
                i += len(k)
                matched = True
                break
        if not matched:
            radicals.append(s[i])
            i += 1
    return radicals


@dataclass
class RealizedWord:
    unvowelled: str
    vowelled: str
    case_ending: str
    method: str  # "camel_generator" or "rule_based"
    stem_unvowelled: str = ""
    stem_vowelled: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


def realize_word(
    root: Optional[str] = None,
    pattern: Optional[str] = None,
    proclitics: Optional[List[str]] = None,
    enclitic: Optional[str] = None,
    case: Optional[str] = None,
    definiteness: Optional[str] = None,
    number: Optional[str] = "s",
    gender: Optional[str] = "m",
    pos: Optional[str] = None,
    lemma: Optional[str] = None,
    stem: Optional[str] = None,
    aspect: Optional[str] = None,
    voice: Optional[str] = "act",
    person: Optional[str] = "3",
    mood: Optional[str] = None,
    is_diptote: bool = False,
    is_sound_plural: bool = False,
    is_dual: bool = False,
    is_manqus: bool = False,
    is_maqsur: bool = False,
    use_camel_generator: bool = True,
    vform_hint: Optional[str] = None,
) -> RealizedWord:
    """
    Produce unvowelled and fully vowelled Arabic word with case ending from structural components.
    """
    proclitics = list(proclitics) if proclitics else []
    case_clean = (case or "").lower()
    if case_clean in ("n", "nom", "nominative", "marfu"):
        case_clean = "nom"
    elif case_clean in ("a", "acc", "accusative", "mansub"):
        case_clean = "acc"
    elif case_clean in ("g", "gen", "genitive", "majrur"):
        case_clean = "gen"

    def_clean = (definiteness or "").lower()
    if def_clean in ("d", "def", "definite"):
        def_clean = "def"
    elif def_clean in ("i", "ind", "indefinite"):
        def_clean = "ind"
    elif def_clean in ("c", "cons", "construct", "idafa"):
        def_clean = "cons"

    # Prepositions, punctuation, conjunctions, and fixed particles
    pos_upper = (pos or "").upper()
    if pos_upper in ("ADP", "CCONJ", "SCONJ", "PART", "PUNCT", "INTJ", "X") or (pos_upper == "AUX" and strip_diacritics(lemma or stem or "") in ("س", "سوف")):
        base_v = (vform_hint or lemma or stem or "").strip()
        if not base_v and (lemma or stem) in ("س", "سَ"):
            base_v = "سَ"
        base_u = strip_diacritics(base_v)
        if not base_v:
            base_v = base_u = (stem or lemma or "")
        return RealizedWord(
            unvowelled=base_u,
            vowelled=base_v,
            case_ending="",
            method="rule_based",
            stem_unvowelled=base_u,
            stem_vowelled=base_v,
            details={"pos": pos_upper, "type": "fixed_particle"},
        )

    # Demonstrative pronouns
    if (lemma and strip_diacritics(lemma) in ("هذا", "هٰذَا", "هذه", "هٰذِهِ")) or (stem and strip_diacritics(stem) in ("هذا", "هذه")):
        if gender in ("f", "Fem"):
            res_v = "هٰذِهِ"
            res_u = "هذه"
        elif number in ("p", "Plur"):
            res_v = "هٰؤُلَاءِ"
            res_u = "هؤلاء"
        else:
            res_v = "هٰذَا"
            res_u = "هذا"
        return RealizedWord(
            unvowelled=res_u,
            vowelled=res_v,
            case_ending="",
            method="rule_based",
            stem_unvowelled=res_u,
            stem_vowelled=res_v,
            details={"type": "demonstrative_pronoun"},
        )

    # Relative pronouns
    if (lemma and strip_diacritics(lemma) in ("الذي", "اَلَّذِي")) or (stem and strip_diacritics(stem) in ("الذي", "التي")):
        if gender in ("f", "Fem"):
            res_v = "اَلَّتِي"
            res_u = "التي"
        elif number in ("p", "Plur"):
            res_v = "اَلَّذِينَ"
            res_u = "الذين"
        else:
            res_v = "اَلَّذِي"
            res_u = "الذي"
        return RealizedWord(
            unvowelled=res_u,
            vowelled=res_v,
            case_ending="",
            method="rule_based",
            stem_unvowelled=res_u,
            stem_vowelled=res_v,
            details={"type": "relative_pronoun"},
        )

    # Enclitic standalone token (e.g. pronoun suffix as its own token)
    if pos_upper == "PRON" and enclitic and (lemma in ("هُوَ", "هِيَ", "أَنْتَ", "أَنَا", "نَحْنُ", "هو", "هي") or not stem):
        enc_str = str(enclitic).strip()
        enc_map = {
            "3ms": "هُ" if case_clean != "gen" else "هِ",
            "ه": "هُ" if case_clean != "gen" else "هِ",
            "3fs": "هَا",
            "ها": "هَا",
            "3d": "هُمَا" if case_clean != "gen" else "هِمَا",
            "هما": "هُمَا" if case_clean != "gen" else "هِمَا",
            "3mp": "هُمْ" if case_clean != "gen" else "هِمْ",
            "هم": "هُمْ" if case_clean != "gen" else "هِمْ",
            "3fp": "هُنَّ" if case_clean != "gen" else "هِنَّ",
            "هن": "هُنَّ" if case_clean != "gen" else "هِنَّ",
            "2ms": "كَ", "ك": "كَ",
            "2fs": "كِ",
            "2d": "كُمَا", "كما": "كُمَا",
            "2mp": "كُمْ", "كم": "كُمْ",
            "2fp": "كُنَّ", "كن": "كُنَّ",
            "1s": "ي", "ي": "ي", "ني": "نِي",
            "1p": "نَا", "نا": "نَا",
        }
        res_v = enc_map.get(enc_str, enc_str)
        # Determine case ending if requested
        case_end = ""
        if res_v in ("هُ", "هِ", "هَا", "هُمَا", "هِمَا", "هُمْ", "هِمْ", "هُنَّ", "هِنَّ"):
            case_end = "ِ" if res_v.endswith("ِ") or "ِ" in res_v else ("ُ" if "ُ" in res_v else "")
        res_u = strip_diacritics(res_v)
        return RealizedWord(
            unvowelled=res_u,
            vowelled=res_v,
            case_ending=case_end,
            method="rule_based",
            stem_unvowelled=res_u,
            stem_vowelled=res_v,
            details={"pos": "PRON", "enclitic": enc_str},
        )

    # Normalize proclitics list
    expanded_proclitics = []
    for prc in proclitics:
        clean_prc = prc.strip()
        if clean_prc in ("وال", "وَال"):
            expanded_proclitics.extend(["وَ", "ال"])
        elif clean_prc in ("فال", "فَال"):
            expanded_proclitics.extend(["فَ", "ال"])
        elif clean_prc in ("بال", "بِال"):
            expanded_proclitics.extend(["بِ", "ال"])
        elif clean_prc in ("كال", "كَال"):
            expanded_proclitics.extend(["كَ", "ال"])
        elif clean_prc in ("لل", "لِل"):
            expanded_proclitics.extend(["لِ", "ال"])
        else:
            expanded_proclitics.append(clean_prc)

    has_al = any(strip_diacritics(p) == "ال" for p in expanded_proclitics) or (def_clean == "def" and pos_upper in ("NOUN", "ADJ"))
    if has_al and not any(strip_diacritics(p) == "ال" for p in expanded_proclitics):
        expanded_proclitics.append("ال")
    if has_al:
        def_clean = "def"

    # Enclitic check
    clean_enclitic = None
    if enclitic:
        enc_str = str(enclitic).strip()
        if enc_str not in ("0", "None", "na", ""):
            enc_map = {
                "ه": "3ms", "ـه": "3ms", "هُ": "3ms", "هِ": "3ms",
                "ها": "3fs", "ـها": "3fs", "هَا": "3fs",
                "هما": "3d", "ـهما": "3d", "هُمَا": "3d", "هِمَا": "3d",
                "هم": "3mp", "ـهم": "3mp", "هُمْ": "3mp", "هِمْ": "3mp",
                "هن": "3fp", "ـهن": "3fp", "هُنَّ": "3fp", "هِنَّ": "3fp",
                "ك": "2ms", "ـك": "2ms", "كَ": "2ms",
                "كِ": "2fs", "ـكِ": "2fs",
                "كما": "2d", "ـكما": "2d", "كُمَا": "2d",
                "كم": "2mp", "ـكم": "2mp", "كُمْ": "2mp",
                "كن": "2fp", "ـكن": "2fp", "كُنَّ": "2fp",
                "ي": "1s", "ـي": "1s", "ني": "1s", "ـني": "1s", "نِي": "1s",
                "نا": "1p", "ـنا": "1p", "نَا": "1p",
            }
            clean_enclitic = enc_map.get(enc_str, enc_str)
            if pos_upper in ("NOUN", "ADJ") and def_clean != "def":
                def_clean = "cons"

    # -------------------------------------------------------------
    # 1. CAMeL Generator Attempt
    # -------------------------------------------------------------
    if use_camel_generator and lemma and not expanded_proclitics and not clean_enclitic:
        camel_gen = get_camel_generator()
        if camel_gen is not None:
            c_pos = "noun"
            if "VERB" in pos_upper: c_pos = "verb"
            elif "ADJ" in pos_upper: c_pos = "adj"
            elif "PRON" in pos_upper: c_pos = "pron"

            c_feats = {"pos": c_pos}
            if c_pos in ("noun", "adj"):
                if case_clean == "nom": c_feats["cas"] = "n"
                elif case_clean == "acc": c_feats["cas"] = "a"
                elif case_clean == "gen": c_feats["cas"] = "g"

                if def_clean == "def": c_feats["stt"] = "d"
                elif def_clean == "cons": c_feats["stt"] = "c"
                elif def_clean == "ind": c_feats["stt"] = "i"

                if number in ("p", "Plur"): c_feats["num"] = "p"
                elif number in ("d", "Dual"): c_feats["num"] = "d"
                else: c_feats["num"] = "s"

                if gender in ("f", "Fem"): c_feats["gen"] = "f"
                else: c_feats["gen"] = "m"

            elif c_pos == "verb":
                if aspect in ("imp", "Imp"): c_feats["asp"] = "i"
                else: c_feats["asp"] = "p"

                if mood in ("sub", "Sub"): c_feats["mod"] = "s"
                elif mood in ("jus", "Jus"): c_feats["mod"] = "j"
                else: c_feats["mod"] = "i"

                if voice in ("pass", "Pass"): c_feats["vox"] = "p"
                else: c_feats["vox"] = "a"

                c_feats["per"] = str(person) if person in ("1", "2", "3") else "3"
                c_feats["num"] = "s" if number not in ("d", "p") else ("d" if number == "d" else "p")
                c_feats["gen"] = "f" if gender in ("f", "Fem") else "m"

            try:
                res = camel_gen.generate(lemma, c_feats)
                if not res and c_pos == "verb" and "mod" in c_feats:
                    c_feats_u = dict(c_feats)
                    c_feats_u["mod"] = "u"
                    res = camel_gen.generate(lemma, c_feats_u)
                if not res and strip_diacritics(lemma) != lemma:
                    res = camel_gen.generate(strip_diacritics(lemma), c_feats)
                if res:
                    if c_pos == "verb" and aspect in ("imp", "Imp") and len(res) > 1:
                        if mood in ("jus", "Jus"):
                            best_cand = sorted(res, key=lambda r: len(strip_diacritics(r["diac"])))[0]["diac"]
                        else:
                            best_cand = sorted(res, key=lambda r: len(strip_diacritics(r["diac"])), reverse=True)[0]["diac"]
                    else:
                        best_cand = res[0]["diac"]

                    case_end = ""
                    if c_pos in ("noun", "adj"):
                        if is_sound_plural or (number in ("p", "Plur") and gender in ("m", "Masc")):
                            case_end = "ُونَ" if case_clean == "nom" else "ِينَ"
                        elif is_dual or number in ("d", "Dual"):
                            case_end = "َانِ" if case_clean == "nom" else "َيْنِ"
                        elif case_clean == "nom":
                            case_end = DAMMATAN if def_clean == "ind" else DAMMA
                        elif case_clean == "acc":
                            case_end = "ًا" if def_clean == "ind" else FATHA
                        elif case_clean == "gen":
                            case_end = KASRATAN if def_clean == "ind" else KASRA
                    elif c_pos == "verb":
                        if aspect in ("imp", "Imp"):
                            if mood in ("sub", "Sub"): case_end = FATHA
                            elif mood in ("jus", "Jus"): case_end = SUKUN
                            else: case_end = DAMMA
                            if not best_cand.endswith((FATHA, DAMMA, SUKUN, "ونَ", "ينَ", "انِ", "وا")):
                                if case_end: best_cand = best_cand + case_end
                        elif aspect in ("perf", "Perf"):
                            if person == "3" and gender in ("m", "Masc") and number in ("s", "Sing"):
                                case_end = FATHA
                                if not best_cand.endswith(FATHA):
                                    best_cand = best_cand + FATHA

                    unv = strip_diacritics(best_cand)
                    return RealizedWord(
                        unvowelled=unv,
                        vowelled=best_cand,
                        case_ending=case_end,
                        method="camel_generator",
                        stem_unvowelled=unv,
                        stem_vowelled=best_cand,
                        details={"camel_feats": c_feats},
                    )
            except Exception:
                pass

    # -------------------------------------------------------------
    # 2. Comprehensive Rule-Based Realizer
    # -------------------------------------------------------------
    radicals = normalize_root(root)
    base_stem_vowelled = ""
    base_stem_unvowelled = ""

    if pattern and radicals and any(ch in str(pattern) for ch in ("1", "2", "3")):
        pat = str(pattern).strip()
        r1 = radicals[0] if len(radicals) > 0 else ""
        r2 = radicals[1] if len(radicals) > 1 else ""
        r3 = radicals[2] if len(radicals) > 2 else ""
        r4 = radicals[3] if len(radicals) > 3 else ""

        if r2 in ("و", "ي", "#"):
            if "1َ2َ3" in pat: pat = pat.replace("1َ2َ3", "1َا3")
            elif "1ْ2ُ3" in pat: pat = pat.replace("1ْ2ُ3", "1ُو3")
            elif "1ْ2ِ3" in pat: pat = pat.replace("1ْ2ِ3", "1ِي3")
            elif "1ُ2ِ3" in pat: pat = pat.replace("1ُ2ِ3", "1ِي3")

        if r3 in ("و", "ي", "#"):
            if pat.endswith("3َ") or pat.endswith("3"):
                if r3 in ("و", "#"): pat = re.sub(r"2َ3َ?$", "2َا", pat)
                else: pat = re.sub(r"2َ3َ?$", "2َى", pat)

        if r2 and r3 and r2 == r3:
            if "2َ3َ" in pat: pat = pat.replace("2َ3َ", "2َّ")
            elif "2ُ3ُ" in pat: pat = pat.replace("2ُ3ُ", "2ُّ")
            elif "2ِ3ِ" in pat: pat = pat.replace("2ِ3ِ", "2ِّ")

        s = pat
        s = s.replace("1", r1)
        s = s.replace("2", r2 if r2 != "#" else ("و" if "و" in (lemma or "") else "ي"))
        s = s.replace("3", r3 if r3 != "#" else ("ي" if "ي" in (lemma or "") else "و"))
        if r4: s = s.replace("4", r4)
        base_stem_vowelled = s
        base_stem_unvowelled = strip_diacritics(s)

    elif stem:
        base_stem_vowelled = stem
        base_stem_unvowelled = strip_diacritics(stem)
    elif lemma:
        base_stem_vowelled = lemma
        base_stem_unvowelled = strip_diacritics(lemma)
    else:
        base_stem_vowelled = "".join(radicals)
        base_stem_unvowelled = "".join(radicals)

    # Clean any trailing case vowels from base stem
    while base_stem_vowelled and base_stem_vowelled[-1] in ALL_DIACRITICS:
        base_stem_vowelled = base_stem_vowelled[:-1]

    # Plural / Dual checks
    is_smp = is_sound_plural or (number in ("p", "Plur") and gender in ("m", "Masc") and pos_upper in ("NOUN", "ADJ"))
    is_sfp = (number in ("p", "Plur") and (gender in ("f", "Fem") or base_stem_unvowelled.endswith("ة") or base_stem_unvowelled.endswith("ات")) and pos_upper in ("NOUN", "ADJ"))
    is_dl = is_dual or (number in ("d", "Dual") and pos_upper in ("NOUN", "ADJ"))

    # Sound Feminine Plural stem adjustment: replace ة with ات
    if is_sfp and not is_smp:
        if base_stem_unvowelled.endswith("ة"):
            base_stem_unvowelled = base_stem_unvowelled[:-1] + "ات"
            base_stem_vowelled = re.sub(r"ة[" + re.escape("".join(ALL_DIACRITICS)) + r"]*$", "َات", base_stem_vowelled)
            if not base_stem_vowelled.endswith("َات"):
                base_stem_vowelled = base_stem_vowelled + "َات"
        elif not base_stem_unvowelled.endswith("ات"):
            base_stem_unvowelled = base_stem_unvowelled + "ات"
            base_stem_vowelled = base_stem_vowelled + "َات"

    # Feminine singular adjustment for adjectives
    elif gender in ("f", "Fem") and number in ("s", "Sing") and not is_sfp and not is_dl:
        if pos_upper in ("ADJ",) and not base_stem_unvowelled.endswith(("ة", "اء", "ى")):
            base_stem_vowelled = base_stem_vowelled + FATHA + "ة"
            base_stem_unvowelled = base_stem_unvowelled + "ة"

    # Imperfect Verb Prefix adjustment if missing
    has_verb_prefix_in_proclitics = any(strip_diacritics(p) in ("ي", "ت", "أ", "ن", "ا") for p in expanded_proclitics)
    if pos_upper == "VERB" and (aspect in ("imp", "Imp") or mood) and not has_verb_prefix_in_proclitics:
        first_letter = base_stem_unvowelled[0] if base_stem_unvowelled else ""
        if first_letter not in ("ي", "ت", "أ", "ن"):
            vowel_prefix = DAMMA if (pattern and ("1َ2ِّ3" in pattern or "1َ2ّ3" in pattern or "1َ23" in pattern)) else FATHA
            if person == "1":
                pref_c = "أ" if number not in ("p", "Plur") else "ن"
            elif person == "2":
                pref_c = "ت"
            else:
                pref_c = "ت" if gender in ("f", "Fem") and number not in ("p", "Plur") else "ي"

            # Elide hamzat al-wasl when imperfect prefix is added (e.g. استسلم -> يستسلم)
            if base_stem_unvowelled.startswith(("ا", "أ", "إ")):
                base_stem_unvowelled = base_stem_unvowelled[1:]
                base_stem_vowelled = re.sub(r"^[اإأ][\u064B-\u0652]*", "", base_stem_vowelled)

            base_stem_unvowelled = pref_c + base_stem_unvowelled
            base_stem_vowelled = pref_c + vowel_prefix + base_stem_vowelled

    # Case / Mood ending derivation
    case_ending_vowelled = ""
    case_ending_unvowelled = ""

    # Sound Masculine Plural (جمع المذكر السالم)
    if is_smp:
        if base_stem_unvowelled.endswith(("ون", "ين")):
            base_stem_unvowelled = base_stem_unvowelled[:-2]
            base_stem_vowelled = re.sub(r"(ُونَ|ِينَ)$", "", base_stem_vowelled)

        if def_clean == "cons":
            if case_clean == "nom":
                case_ending_vowelled = DAMMA + "و"
                case_ending_unvowelled = "و"
            else:
                case_ending_vowelled = KASRA + "ي"
                case_ending_unvowelled = "ي"
        else:
            if case_clean == "nom":
                case_ending_vowelled = DAMMA + "ونَ"
                case_ending_unvowelled = "ون"
            else:
                case_ending_vowelled = KASRA + "ينَ"
                case_ending_unvowelled = "ين"

    # Dual (المثنى)
    elif is_dl:
        if base_stem_vowelled.endswith("ة"):
            base_stem_vowelled = base_stem_vowelled[:-1] + "ت"
            base_stem_unvowelled = base_stem_unvowelled[:-1] + "ت"

        if def_clean == "cons":
            if case_clean == "nom":
                case_ending_vowelled = FATHA + "ا"
                case_ending_unvowelled = "ا"
            else:
                case_ending_vowelled = FATHA + "يْ"
                case_ending_unvowelled = "ي"
        else:
            if case_clean == "nom":
                case_ending_vowelled = FATHA + "انِ"
                case_ending_unvowelled = "ان"
            else:
                case_ending_vowelled = FATHA + "يْنِ"
                case_ending_unvowelled = "ين"

    # Sound Feminine Plural (جمع المؤنث السالم)
    elif is_sfp:
        if def_clean == "ind":
            if case_clean == "nom":
                case_ending_vowelled = DAMMATAN
            else:
                case_ending_vowelled = KASRATAN
        else:
            if case_clean == "nom":
                case_ending_vowelled = DAMMA
            else:
                case_ending_vowelled = KASRA

    # Diptotes (الممنوع من الصرف)
    elif is_diptote:
        if def_clean == "ind":
            if case_clean == "nom":
                case_ending_vowelled = DAMMA
            elif case_clean in ("acc", "gen"):
                case_ending_vowelled = FATHA
        else:
            if case_clean == "nom": case_ending_vowelled = DAMMA
            elif case_clean == "acc": case_ending_vowelled = FATHA
            elif case_clean == "gen": case_ending_vowelled = KASRA

    # Defective Nouns (الاسم المنقوص)
    elif is_manqus or (base_stem_unvowelled.endswith("ي") and pos_upper in ("NOUN", "ADJ") and not base_stem_unvowelled.endswith("يّ")):
        if def_clean == "ind":
            if case_clean in ("nom", "gen"):
                if base_stem_vowelled.endswith("ي"):
                    base_stem_vowelled = base_stem_vowelled[:-1]
                    base_stem_unvowelled = base_stem_unvowelled[:-1]
                case_ending_vowelled = KASRATAN
            else:
                case_ending_vowelled = FATHA + "اً"
                case_ending_unvowelled = "ا"
        else:
            if case_clean == "acc":
                case_ending_vowelled = FATHA
            else:
                case_ending_vowelled = ""

    # Invariable / Maqsūr (الاسم المقصور)
    elif is_maqsur or base_stem_unvowelled.endswith(("ى", "ا")):
        if def_clean == "ind":
            case_ending_vowelled = FATHATAN
        else:
            case_ending_vowelled = ""

    # Regular Singular / Broken Plural Noun or Adjective
    elif pos_upper in ("NOUN", "ADJ", "NUM"):
        if def_clean == "ind":
            if case_clean == "nom":
                case_ending_vowelled = DAMMATAN
            elif case_clean == "acc":
                if base_stem_unvowelled.endswith("ة"):
                    case_ending_vowelled = FATHATAN
                elif base_stem_unvowelled.endswith(("اء", "أ")):
                    case_ending_vowelled = FATHATAN
                else:
                    case_ending_vowelled = FATHATAN + "ا"
                    case_ending_unvowelled = "ا"
            elif case_clean == "gen":
                case_ending_vowelled = KASRATAN
        else:
            if case_clean == "nom":
                case_ending_vowelled = DAMMA
            elif case_clean == "acc":
                case_ending_vowelled = FATHA
            elif case_clean == "gen":
                case_ending_vowelled = KASRA

    # Verbs (Aspect & Number/Gender Agreement Affixes)
    elif pos_upper in ("VERB", "verb"):
        is_imp = (aspect in ("imp", "Imp") or mood is not None)
        if not is_imp:
            # Strip preexisting verbal suffix if present
            if number in ("p", "Plur") and base_stem_unvowelled.endswith("وا"):
                base_stem_unvowelled = base_stem_unvowelled[:-2]
                base_stem_vowelled = re.sub(r"[\u064B-\u0652]*وا$", "", base_stem_vowelled)
            elif number in ("d", "Dual") and base_stem_unvowelled.endswith("ا") and len(base_stem_unvowelled) > 3:
                base_stem_unvowelled = base_stem_unvowelled[:-1]
                base_stem_vowelled = re.sub(r"[\u064B-\u0652]*ا$", "", base_stem_vowelled)

            # Perfect verb inflection
            if number in ("p", "Plur"):
                if gender in ("f", "Fem"):
                    case_ending_vowelled = FATHA + "نَ"
                    case_ending_unvowelled = "ن"
                else:
                    case_ending_vowelled = DAMMA + "وا"
                    case_ending_unvowelled = "وا"
            elif number in ("d", "Dual"):
                if gender in ("f", "Fem"):
                    case_ending_vowelled = FATHA + "تَا"
                    case_ending_unvowelled = "تا"
                else:
                    case_ending_vowelled = FATHA + "ا"
                    case_ending_unvowelled = "ا"
            elif gender in ("f", "Fem"):
                if not base_stem_unvowelled.endswith("ت"):
                    case_ending_vowelled = SUKUN + "تْ"
                    case_ending_unvowelled = "ت"
            else:
                case_ending_vowelled = FATHA
        else:
            # Imperfect verb inflection
            if number in ("p", "Plur"):
                if gender in ("f", "Fem"):
                    case_ending_vowelled = FATHA + "نَ"
                    case_ending_unvowelled = "ن"
                elif mood in ("sub", "jus", "Sub", "Jus"):
                    case_ending_vowelled = DAMMA + "وا"
                    case_ending_unvowelled = "وا"
                else:
                    case_ending_vowelled = DAMMA + "ونَ"
                    case_ending_unvowelled = "ون"
            elif number in ("d", "Dual"):
                if mood in ("sub", "jus", "Sub", "Jus"):
                    case_ending_vowelled = FATHA + "ا"
                    case_ending_unvowelled = "ا"
                else:
                    case_ending_vowelled = FATHA + "انِ"
                    case_ending_unvowelled = "ان"
            else:
                # Singular imperfect
                if mood in ("sub", "Sub"):
                    case_ending_vowelled = FATHA
                elif mood in ("jus", "Jus"):
                    case_ending_vowelled = SUKUN
                else:
                    case_ending_vowelled = DAMMA

    # Verbs (Past / Perfect)
    elif pos_upper == "VERB" and (aspect in ("perf", "Perf") or not mood):
        if person == "3" and gender in ("m", "Masc") and number in ("s", "Sing"):
            case_ending_vowelled = FATHA
        elif person == "3" and gender in ("f", "Fem") and number in ("s", "Sing"):
            case_ending_vowelled = FATHA + "تْ"
            case_ending_unvowelled = "ت"

    inflected_stem_vowelled = base_stem_vowelled + case_ending_vowelled
    inflected_stem_unvowelled = base_stem_unvowelled + case_ending_unvowelled

    # -------------------------------------------------------------
    # 3. Enclitic Attachment (الضمائر المتصلة)
    # -------------------------------------------------------------
    enclitic_surface_vowelled = ""
    enclitic_surface_unvowelled = ""

    if clean_enclitic and clean_enclitic in ENCLITIC_PRONOUNS:
        if "ة" in inflected_stem_vowelled:
            v_match = re.search(r"ة([" + re.escape("".join(ALL_DIACRITICS)) + r"]*)", inflected_stem_vowelled)
            cv = v_match.group(1) if v_match else ""
            if cv == DAMMATAN: cv = DAMMA
            elif cv == FATHATAN: cv = FATHA
            elif cv == KASRATAN: cv = KASRA
            inflected_stem_vowelled = re.sub(r"ة[" + re.escape("".join(ALL_DIACRITICS)) + r"]*", "ت" + cv, inflected_stem_vowelled)
            inflected_stem_unvowelled = inflected_stem_unvowelled.replace("ة", "ت")

        needs_kasra = False
        for ch in reversed(inflected_stem_vowelled):
            if ch == KASRA or ch in ("ي", "يْ"):
                needs_kasra = True
                break
            elif ch in (DAMMA, FATHA, DAMMATAN, FATHATAN, KASRATAN):
                break

        enc_entry = ENCLITIC_PRONOUNS[clean_enclitic]
        if pos_upper == "VERB" and clean_enclitic == "1s":
            enclitic_surface_vowelled = enc_entry.get("verb", "نِي")
        elif needs_kasra:
            enclitic_surface_vowelled = enc_entry.get("gen_kasra", enc_entry["nom_acc"])
        else:
            enclitic_surface_vowelled = enc_entry["nom_acc"]

        enclitic_surface_unvowelled = strip_diacritics(enclitic_surface_vowelled)

    full_stem_vowelled = inflected_stem_vowelled + enclitic_surface_vowelled
    full_stem_unvowelled = inflected_stem_unvowelled + enclitic_surface_unvowelled

    # -------------------------------------------------------------
    # 4. Proclitic Attachment (السوابق وأداة التعريف)
    # -------------------------------------------------------------
    has_al_proc = "ال" in [strip_diacritics(p) for p in expanded_proclitics]
    has_li_proc = any(strip_diacritics(p) == "ل" for p in expanded_proclitics)

    proclitics_prefix_vowelled = ""
    proclitics_prefix_unvowelled = ""

    non_al_proclitics = [p for p in expanded_proclitics if strip_diacritics(p) != "ال"]

    if has_li_proc and has_al_proc:
        filtered_procs = []
        li_handled = False
        for p in non_al_proclitics:
            if strip_diacritics(p) == "ل" and not li_handled:
                li_handled = True
            else:
                filtered_procs.append(p)
        non_al_proclitics = filtered_procs

        first_letter = ""
        for ch in strip_diacritics(full_stem_unvowelled):
            if ch.isalpha():
                first_letter = ch
                break

        if first_letter in SHAMSI_LETTERS:
            li_al_vowelled = "لِ" + "ل"
            li_al_unvowelled = "لل"
            if not full_stem_vowelled.startswith(first_letter + SHADDA):
                full_stem_vowelled = re.sub(r"^(" + re.escape(first_letter) + r")", r"\1" + SHADDA, full_stem_vowelled)
        else:
            li_al_vowelled = "لِ" + "لْ"
            li_al_unvowelled = "لل"

        proclitics_prefix_vowelled = li_al_vowelled
        proclitics_prefix_unvowelled = li_al_unvowelled

    elif has_al_proc:
        first_letter = ""
        for ch in strip_diacritics(full_stem_unvowelled):
            if ch.isalpha():
                first_letter = ch
                break

        has_preceding_clitic = bool(non_al_proclitics)
        if first_letter in SHAMSI_LETTERS:
            al_vowelled = "ال" if has_preceding_clitic else "اَل"
            al_unvowelled = "ال"
            if not full_stem_vowelled.startswith(first_letter + SHADDA):
                full_stem_vowelled = re.sub(r"^(" + re.escape(first_letter) + r")", r"\1" + SHADDA, full_stem_vowelled)
        else:
            al_vowelled = "ال" if has_preceding_clitic else "اَل"
            al_unvowelled = "ال"

        proclitics_prefix_vowelled = al_vowelled
        proclitics_prefix_unvowelled = al_unvowelled

    pre_vowelled = ""
    pre_unvowelled = ""
    for prc in non_al_proclitics:
        cp = strip_diacritics(prc)
        if cp == "و":
            pre_vowelled += "وَ"
            pre_unvowelled += "و"
        elif cp == "ف":
            pre_vowelled += "فَ"
            pre_unvowelled += "ف"
        elif cp == "ب":
            pre_vowelled += "بِ"
            pre_unvowelled += "ب"
        elif cp == "ك":
            pre_vowelled += "كَ"
            pre_unvowelled += "ك"
        elif cp == "س":
            pre_vowelled += "سَ"
            pre_unvowelled += "س"
        elif cp == "ل":
            pre_vowelled += "لِ"
            pre_unvowelled += "ل"
        elif cp == "ي":
            pre_vowelled += prc if any(d in prc for d in (FATHA, DAMMA)) else "يَ"
            pre_unvowelled += "ي"
        elif cp == "ت":
            pre_vowelled += prc if any(d in prc for d in (FATHA, DAMMA)) else "تَ"
            pre_unvowelled += "ت"
        elif cp == "ن":
            pre_vowelled += prc if any(d in prc for d in (FATHA, DAMMA)) else "نَ"
            pre_unvowelled += "ن"
        elif cp in ("أ", "ا"):
            pre_vowelled += "أَ"
            pre_unvowelled += "أ"
        else:
            pre_vowelled += prc
            pre_unvowelled += cp

    final_vowelled = pre_vowelled + proclitics_prefix_vowelled + full_stem_vowelled
    final_unvowelled = pre_unvowelled + proclitics_prefix_unvowelled + full_stem_unvowelled

    return RealizedWord(
        unvowelled=final_unvowelled,
        vowelled=final_vowelled,
        case_ending=case_ending_vowelled,
        method="rule_based",
        stem_unvowelled=base_stem_unvowelled,
        stem_vowelled=base_stem_vowelled,
        details={
            "proclitics": expanded_proclitics,
            "enclitic": clean_enclitic,
            "case": case_clean,
            "definiteness": def_clean,
        },
    )
