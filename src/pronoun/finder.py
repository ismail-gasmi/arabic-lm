"""
Pronoun Finder for Arabic Paragraph Stores (Task 20 Step L1).

Detects three categories of pronouns across paragraph stores:
  1. Attached pronouns (ضمائر متصلة: ـه، ـها، ـهما، ـهم، ـهن، ـك…)
  2. Separate pronouns (ضمائر منفصلة: هو، هي، هما، هم، هن، أنت، أنا، نحن…)
  3. Hidden verbal subjects (ضمير مستتر: inferred from verb agreement when no overt doer exists)

Enriches PronounMention with grammatical agreement features:
  - person: 1, 2, 3
  - gender: m, f, any
  - number: s, d, p
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar
from store.schema import ParagraphStore, EventRecord

logger = logging.getLogger("pronoun_finder")

SEPARATE_PRONOUNS_MAP: Dict[str, Dict[str, str]] = {
    # 3rd person
    "هو": {"person": "3", "gender": "m", "number": "s"},
    "وهو": {"person": "3", "gender": "m", "number": "s"},
    "فهو": {"person": "3", "gender": "m", "number": "s"},
    "هي": {"person": "3", "gender": "f", "number": "s"},
    "وهي": {"person": "3", "gender": "f", "number": "s"},
    "فهي": {"person": "3", "gender": "f", "number": "s"},
    "هما": {"person": "3", "gender": "any", "number": "d"},
    "وهما": {"person": "3", "gender": "any", "number": "d"},
    "فهما": {"person": "3", "gender": "any", "number": "d"},
    "هم": {"person": "3", "gender": "m", "number": "p"},
    "وهم": {"person": "3", "gender": "m", "number": "p"},
    "فهم": {"person": "3", "gender": "m", "number": "p"},
    "هن": {"person": "3", "gender": "f", "number": "p"},
    "وهن": {"person": "3", "gender": "f", "number": "p"},
    "فهن": {"person": "3", "gender": "f", "number": "p"},
    # 2nd person
    "أنت": {"person": "2", "gender": "m", "number": "s"},
    "وأنت": {"person": "2", "gender": "m", "number": "s"},
    "فأنت": {"person": "2", "gender": "m", "number": "s"},
    "أنتِ": {"person": "2", "gender": "f", "number": "s"},
    "أنتما": {"person": "2", "gender": "any", "number": "d"},
    "أنتم": {"person": "2", "gender": "m", "number": "p"},
    "وأنتم": {"person": "2", "gender": "m", "number": "p"},
    "فأنتم": {"person": "2", "gender": "m", "number": "p"},
    "أنتن": {"person": "2", "gender": "f", "number": "p"},
    # 1st person
    "أنا": {"person": "1", "gender": "any", "number": "s"},
    "وأنا": {"person": "1", "gender": "any", "number": "s"},
    "فأنا": {"person": "1", "gender": "any", "number": "s"},
    "نحن": {"person": "1", "gender": "any", "number": "p"},
    "ونحن": {"person": "1", "gender": "any", "number": "p"},
    "فنحن": {"person": "1", "gender": "any", "number": "p"},
    # Object forms (إياك، إياه...)
    "إياه": {"person": "3", "gender": "m", "number": "s"},
    "إياها": {"person": "3", "gender": "f", "number": "s"},
    "إياهما": {"person": "3", "gender": "any", "number": "d"},
    "إياهم": {"person": "3", "gender": "m", "number": "p"},
    "إياهن": {"person": "3", "gender": "f", "number": "p"},
    "إياك": {"person": "2", "gender": "m", "number": "s"},
    "إياكم": {"person": "2", "gender": "m", "number": "p"},
    "إياي": {"person": "1", "gender": "any", "number": "s"},
    "إيانا": {"person": "1", "gender": "any", "number": "p"},
}

ENCLITIC_TAG_FEATURES: Dict[str, Dict[str, str]] = {
    "3ms": {"person": "3", "gender": "m", "number": "s", "surface": "ـه"},
    "3fs": {"person": "3", "gender": "f", "number": "s", "surface": "ـها"},
    "3md": {"person": "3", "gender": "any", "number": "d", "surface": "ـهما"},
    "3fd": {"person": "3", "gender": "any", "number": "d", "surface": "ـهما"},
    "3d": {"person": "3", "gender": "any", "number": "d", "surface": "ـهما"},
    "3mp": {"person": "3", "gender": "m", "number": "p", "surface": "ـهم"},
    "3fp": {"person": "3", "gender": "f", "number": "p", "surface": "ـهن"},
    "2ms": {"person": "2", "gender": "m", "number": "s", "surface": "ـك"},
    "2fs": {"person": "2", "gender": "f", "number": "s", "surface": "ـك"},
    "2d": {"person": "2", "gender": "any", "number": "d", "surface": "ـكما"},
    "2mp": {"person": "2", "gender": "m", "number": "p", "surface": "ـكم"},
    "2fp": {"person": "2", "gender": "f", "number": "p", "surface": "ـكن"},
    "1s": {"person": "1", "gender": "any", "number": "s", "surface": "ـي"},
    "1p": {"person": "1", "gender": "any", "number": "p", "surface": "ـنا"},
}

ATTACHED_SUFFIX_PATTERNS: List[Tuple[str, str, Dict[str, str]]] = [
    ("ـهما", "هما", {"person": "3", "gender": "any", "number": "d"}),
    ("ـكما", "كما", {"person": "2", "gender": "any", "number": "d"}),
    ("ـهم", "هم", {"person": "3", "gender": "m", "number": "p"}),
    ("ـهن", "هن", {"person": "3", "gender": "f", "number": "p"}),
    ("ـكم", "كم", {"person": "2", "gender": "m", "number": "p"}),
    ("ـكن", "كن", {"person": "2", "gender": "f", "number": "p"}),
    ("ـنا", "نا", {"person": "1", "gender": "any", "number": "p"}),
    ("ـها", "ها", {"person": "3", "gender": "f", "number": "s"}),
    ("ـني", "ني", {"person": "1", "gender": "any", "number": "s"}),
    ("ـه", "ه", {"person": "3", "gender": "m", "number": "s"}),
    ("ـك", "ك", {"person": "2", "gender": "m", "number": "s"}),
    ("ـي", "ي", {"person": "1", "gender": "any", "number": "s"}),
]


@dataclass
class PronounMention:
    id: str  # e.g. "pron_1"
    pronoun_type: str  # "attached", "separate", "mustatir"
    surface: str  # e.g. "ـه", "هو", "[هو]"
    host_word: str  # the word hosting the pronoun, or verb for mustatir
    sent_id: int
    word_index_in_sent: int
    global_word_index: int
    person: str  # "1", "2", "3"
    gender: str  # "m", "f", "any"
    number: str  # "s", "d", "p"
    clause_id: Optional[str] = None
    role: Optional[str] = None  # "doer", "receiver", "possessor", "object_prep", "topic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PronounFinder:
    """Finds attached, separate, and mustatir pronouns in Arabic paragraphs."""

    def __init__(self, disambiguator: Optional[Any] = None, use_camel: bool = True):
        self.use_camel = use_camel
        self._disambiguator = disambiguator

    @property
    def disambiguator(self) -> Optional[Any]:
        if self._disambiguator is None and self.use_camel:
            try:
                from camel_tools.disambig.mle import MLEDisambiguator
                self._disambiguator = MLEDisambiguator.pretrained()
            except Exception as e:
                logger.warning("Could not load CAMeL MLEDisambiguator: %s", e)
                self._disambiguator = None
        return self._disambiguator

    def find_pronouns(
        self,
        store: ParagraphStore,
        analyses_by_word: Optional[List[Dict[str, Any]]] = None,
    ) -> List[PronounMention]:
        """
        Finds all pronouns in a ParagraphStore:
          1. Hidden subjects (ضمير مستتر) from EventRecords with no overt subject.
          2. Separate pronouns (ضمير منفصل) across the paragraph tokens.
          3. Attached pronouns (ضمير متصل) across nouns, verbs, prepositions, and particles.
        """
        pronouns: List[PronounMention] = []
        words = store.text.split()
        if not words:
            return pronouns

        word_clean_list = [dediac_ar(w) for w in words]

        # -------------------------------------------------------------
        # 1. Hidden Subjects (ضمير مستتر) from EventRecords
        # -------------------------------------------------------------
        for ev in store.events:
            v_surf = ev.verb.surface
            v_clean = dediac_ar(v_surf)
            is_passive = (ev.verb.voice == "passive")

            has_hidden_agent = False
            hidden_role = "doer"

            if not is_passive:
                # Active verb: check if doer is missing or explicitly hidden
                if ev.doer is None or ev.doer.surface.startswith("مستتر") or ev.doer.surface == "none":
                    has_hidden_agent = True
                    hidden_role = "doer"
            else:
                # Passive verb: check if receiver (نائب فاعل) is missing or explicitly hidden
                if ev.receiver is None or ev.receiver.surface.startswith("مستتر") or ev.receiver.surface == "none":
                    has_hidden_agent = True
                    hidden_role = "receiver"

            if has_hidden_agent:
                # Determine agreement features from CAMeL analysis or morphology rules
                per, gen, num, pron_surf = self._infer_mustatir_features(
                    v_clean,
                    verb_tense=ev.verb.tense,
                    verb_meaning=ev.verb.meaning,
                )

                # Find global word index of this verb in paragraph
                v_glob_idx = 0
                for idx, cw in enumerate(word_clean_list):
                    if cw == v_clean or cw.endswith(v_clean) or v_clean.endswith(cw):
                        v_glob_idx = idx
                        break

                pron_id = f"pron_{len(pronouns) + 1}"
                pronouns.append(PronounMention(
                    id=pron_id,
                    pronoun_type="mustatir",
                    surface=pron_surf,
                    host_word=v_surf,
                    sent_id=int(ev.sent_id) if str(ev.sent_id).isdigit() else 1,
                    word_index_in_sent=v_glob_idx,
                    global_word_index=v_glob_idx,
                    person=per,
                    gender=gen,
                    number=num,
                    clause_id=ev.id,
                    role=hidden_role,
                ))

        # -------------------------------------------------------------
        # 2. Token Scan for Separate and Attached Pronouns
        # -------------------------------------------------------------
        disambig_list = None
        if analyses_by_word is not None and len(analyses_by_word) == len(words):
            disambig_list = analyses_by_word
        elif self.disambiguator is not None:
            try:
                dis_res = self.disambiguator.disambiguate(words)
                disambig_list = [d.analyses[0].analysis if d.analyses else {} for d in dis_res]
            except Exception as e:
                logger.debug("Disambiguator failed on words: %s", e)
                disambig_list = None

        for w_idx, (w, clean_w) in enumerate(zip(words, word_clean_list)):
            analysis = disambig_list[w_idx] if disambig_list else {}
            pos = analysis.get("pos", "")
            enc0 = analysis.get("enc0", "0")
            per = analysis.get("per", "na")
            gen = analysis.get("gen", "na")
            num = analysis.get("num", "na")

            # A. Check Separate Pronouns
            if pos == "pron" or clean_w in SEPARATE_PRONOUNS_MAP:
                # Exclude demonstratives / relatives (pos: pron_dem, pron_rel)
                if not (clean_w.startswith("الذي") or clean_w.startswith("التي") or clean_w.startswith("هذا") or clean_w.startswith("هذه")):
                    base_surf = clean_w
                    if base_surf.startswith(("و", "ف")) and len(base_surf) > 2 and base_surf[1:] in SEPARATE_PRONOUNS_MAP:
                        base_surf = base_surf[1:]

                    info = SEPARATE_PRONOUNS_MAP.get(clean_w) or SEPARATE_PRONOUNS_MAP.get(base_surf)
                    p_per = info["person"] if info else (per if per != "na" else "3")
                    p_gen = info["gender"] if info else (gen if gen != "na" else "m")
                    p_num = info["number"] if info else (num if num != "na" else "s")

                    pron_id = f"pron_{len(pronouns) + 1}"
                    pronouns.append(PronounMention(
                        id=pron_id,
                        pronoun_type="separate",
                        surface=base_surf,
                        host_word=w,
                        sent_id=1,
                        word_index_in_sent=w_idx,
                        global_word_index=w_idx,
                        person=p_per,
                        gender=p_gen,
                        number=p_num,
                        role="mubtada_or_standalone",
                    ))
                    continue

            # B. Check Attached Pronouns (Enclitics)
            if enc0 and enc0 not in ("0", "na"):
                # E.g. "3ms_poss", "3fs_dobj", "3mp_pron", "1s_poss", "2ms_dobj"
                prefix_tag = enc0.split("_")[0]  # e.g. "3ms", "3fs", "3mp", "1s"
                feats = ENCLITIC_TAG_FEATURES.get(prefix_tag)
                if feats:
                    role = "possessor"
                    if "_dobj" in enc0:
                        role = "receiver"
                    elif "_pron" in enc0:
                        if pos == "prep":
                            role = "object_prep"
                        elif pos in ("verb_pseudo", "part"):
                            role = "topic"
                        else:
                            role = "object_prep"
                    elif "_poss" in enc0:
                        role = "possessor"

                    pron_id = f"pron_{len(pronouns) + 1}"
                    pronouns.append(PronounMention(
                        id=pron_id,
                        pronoun_type="attached",
                        surface=feats["surface"],
                        host_word=w,
                        sent_id=1,
                        word_index_in_sent=w_idx,
                        global_word_index=w_idx,
                        person=feats["person"],
                        gender=feats["gender"],
                        number=feats["number"],
                        role=role,
                    ))
                    continue

            # C. Fallback Heuristic: Suffix matching if CAMeL unavailable or gave enc0="0"
            if not disambig_list and not clean_w.startswith("ال") and len(clean_w) >= 3:
                for suf_display, suf_clean, feats in ATTACHED_SUFFIX_PATTERNS:
                    if clean_w.endswith(suf_clean):
                        stem = clean_w[:-len(suf_clean)]
                        if len(stem) >= 2 and stem not in ("إل", "عل", "ف", "ك", "وج", "شب", "فق"):
                            role = "possessor"
                            if clean_w.startswith(("ب", "ل", "في", "من", "عن", "على", "إلى")):
                                role = "object_prep"

                            pron_id = f"pron_{len(pronouns) + 1}"
                            pronouns.append(PronounMention(
                                id=pron_id,
                                pronoun_type="attached",
                                surface=suf_display,
                                host_word=w,
                                sent_id=1,
                                word_index_in_sent=w_idx,
                                global_word_index=w_idx,
                                person=feats["person"],
                                gender=feats["gender"],
                                number=feats["number"],
                                role=role,
                            ))
                            break

        return pronouns

    def _infer_mustatir_features(
        self,
        verb_clean: str,
        verb_tense: str = "past",
        verb_meaning: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, str, str]:
        """
        Infers person, gender, number, and surface pronoun tag for hidden subject.
        Uses CAMeL analysis if present, falling back to morphological affixes.
        """
        surf_map = {
            ("3", "m", "s"): "[هو]",
            ("3", "f", "s"): "[هي]",
            ("3", "m", "p"): "[هم]",
            ("3", "f", "p"): "[هن]",
            ("3", "m", "d"): "[هما]",
            ("3", "f", "d"): "[هما]",
            ("3", "any", "d"): "[هما]",
            ("2", "m", "s"): "[أنت]",
            ("2", "f", "s"): "[أنتِ]",
            ("2", "m", "p"): "[أنتم]",
            ("2", "f", "p"): "[أنتن]",
            ("2", "any", "d"): "[أنتما]",
            ("1", "m", "s"): "[أنا]",
            ("1", "f", "s"): "[أنا]",
            ("1", "any", "s"): "[أنا]",
            ("1", "m", "p"): "[نحن]",
            ("1", "f", "p"): "[نحن]",
            ("1", "any", "p"): "[نحن]",
        }

        if verb_meaning and "analysis" in verb_meaning and verb_meaning["analysis"]:
            ana = verb_meaning["analysis"]
            per = ana.get("per", "na")
            gen = ana.get("gen", "na")
            num = ana.get("num", "na")
            if per != "na" and gen != "na" and num != "na":
                surf = surf_map.get((per, gen, num), "[هو]")
                return per, gen, num, surf

        # Check tense-based morphology
        if verb_tense == "past":
            if verb_clean.endswith("ت"):
                return "3", "f", "s", "[هي]"
            if verb_clean.endswith("وا"):
                return "3", "m", "p", "[هم]"
            if verb_clean.endswith("نا"):
                return "1", "any", "p", "[نحن]"
            if verb_clean.endswith("تما"):
                return "2", "any", "d", "[أنتما]"
            if verb_clean.endswith("تم"):
                return "2", "m", "p", "[أنتم]"
            if verb_clean.endswith("تن"):
                return "2", "f", "p", "[أنتن]"
            if verb_clean.endswith("ا"):
                return "3", "any", "d", "[هما]"
            # Default past verb without suffixes (including Form V/VI توجه، تكلم، كتب) is 3ms
            return "3", "m", "s", "[هو]"

        elif verb_tense == "present":
            if verb_clean.startswith("ي"):
                if verb_clean.endswith("ون") or verb_clean.endswith("وا"):
                    return "3", "m", "p", "[هم]"
                if verb_clean.endswith("ان"):
                    return "3", "any", "d", "[هما]"
                if verb_clean.endswith("ن"):
                    return "3", "f", "p", "[هن]"
                return "3", "m", "s", "[هو]"
            if verb_clean.startswith("ت"):
                if verb_clean.endswith("ين"):
                    return "2", "f", "s", "[أنتِ]"
                if verb_clean.endswith("ون"):
                    return "2", "m", "p", "[أنتم]"
                if verb_clean.endswith("ان"):
                    return "2", "any", "d", "[أنتما]"
                if verb_clean.endswith("ن"):
                    return "3", "f", "p", "[هن]"
                return "3", "f", "s", "[هي]"
            if verb_clean.startswith("أ") or verb_clean.startswith("ا"):
                return "1", "any", "s", "[أنا]"
            if verb_clean.startswith("ن"):
                return "1", "any", "p", "[نحن]"

        elif verb_tense == "imperative":
            if verb_clean.endswith("ي"):
                return "2", "f", "s", "[أنتِ]"
            if verb_clean.endswith("وا"):
                return "2", "m", "p", "[أنتم]"
            if verb_clean.endswith("ا"):
                return "2", "any", "d", "[أنتما]"
            if verb_clean.endswith("ن"):
                return "2", "f", "p", "[أنتن]"
            return "2", "m", "s", "[أنت]"

        return "3", "m", "s", "[هو]"
