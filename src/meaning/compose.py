"""
Arabic Word Meaning Composition Module (Task 18 Step M2).

Constructs structured meaning records for every word in an Arabic sentence:
  Word Meaning = Root Primitive + Pattern Template + Attachments + Sentence Syntactic Role

Components:
1. Root & Basic Gloss:
   The conceptual root primitive and its simplest lexical gloss in CAMeL Tools'
   lexicon. Selected by querying CAMeL's builtin morphology database for Form I
   active past verbs (PV, vox: a, unaugmented pattern 123/12/1ا3), ranked by
   corpus lexical log-probability (lex_logprob), falling back to Form I verbal nouns
   or shortest active lemmas when no Form I verb exists.
2. Pattern & Function:
   The morphological template from `rules/pattern_meanings.yaml` (M1) specifying
   the structural semantics (e.g. active participle / doer, passive participle /
   thing done, place noun, verbal noun, causative Form II/IV, reflexive Form VII, etc.).
3. Attachments & Functions:
   Proclitics (و = and, فـ = so/then, الـ = definite/the, بـ = with/by, لـ = for/to,
   سـ = future will) and enclitics (ـه = his/its, ـها = her/its, ـي = my/me, etc.).
4. Sentence Role & Case:
   The syntactic position in the sentence frame (Task 12 SentenceParser + Task 14
   Hybrid Case Assigner), e.g. doer (فاعل), direct object (مفعول به), topic (مبتدأ),
   predicate (خبر), prepositional object (مجرور), adjectival modifier (نعت), etc.
5. One-Line Rendering:
   Synthesizes the complete meaning, e.g.:
   "الكاتبُ → writing (root ك.ت.ب) + the one who does it (فاعل) + definite (ال) + doer of this sentence (فاعل, nominative)"
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.morphology.database import MorphologyDB
from camel_tools.utils.dediac import dediac_ar

from stem_pattern import extract_stem_pattern
from structure.parse_frames import SentenceParser

logger = logging.getLogger("meaning_compose")

YAML_PATTERN_MEANINGS = PROJECT_DIR / "rules" / "pattern_meanings.yaml"


@dataclass
class WordMeaningRecord:
    surface: str
    clean_surface: str
    root: Optional[str] = None
    root_meaning: Optional[str] = None
    pattern: Optional[str] = None
    pattern_unvowelled: Optional[str] = None
    pattern_name_ar: Optional[str] = None
    pattern_function: Optional[str] = None
    attachments: List[Dict[str, str]] = field(default_factory=list)
    sentence_role: str = "other"
    case: Optional[str] = None
    one_line: str = ""
    analysis: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "surface": self.surface,
            "clean_surface": self.clean_surface,
            "root": self.root,
            "root_meaning": self.root_meaning,
            "pattern": self.pattern,
            "pattern_unvowelled": self.pattern_unvowelled,
            "pattern_name_ar": self.pattern_name_ar,
            "pattern_function": self.pattern_function,
            "attachments": self.attachments,
            "sentence_role": self.sentence_role,
            "case": self.case,
            "one_line": self.one_line,
            "analysis": self.analysis,
        }


def clean_gloss(gloss: str) -> str:
    """Extract the primary English sense from a CAMeL lexical gloss string."""
    if not gloss:
        return ""
    # Strip morph tags like +he;it_<verb> or [def.nom.]
    g = gloss.split(";")[0].split("+")[0].split("[")[0].strip()
    return g.replace("_", " ")


def is_form1_verb_pattern(pattern: str) -> bool:
    """Check if a morphological pattern corresponds to an unaugmented Form I verb."""
    if not pattern:
        return False
    unv = dediac_ar(pattern)
    # Geminate Form I: 12 (e.g. 1َ2ّ)
    if unv == "12":
        return True
    # If 3 radicals: must NOT have shaddah on radical 2 (which marks Form II فَعَّل)
    if "\u0651" in pattern:
        return False
    # Unaugmented trilateral stem (radical 1 can be 1, or initial hamza أ, or weak و / ي)
    if len(unv) == 3 and unv[0] in ("1", "أ", "و", "ي", "ا"):
        if unv[1] in ("2", "ا") and not unv.startswith("1ت"):
            return True
    return False


class RootGlossResolver:
    """
    Resolves an Arabic root to its simplest lexical meaning in CAMeL's database.

    Selection Algorithm:
    1. Filter entries with entry['root'] == root.
    2. Rank Form I active past verbs (PV, vox: a, pattern in 123/12/1ا3) by lex_logprob.
       Form I verbs represent the unaugmented lexical citation form in Arabic lexicography.
    3. If no Form I PV exists, check Form I active imperfect verbs (IV).
    4. If no Form I verb exists, check any active verb ranked by shortest lemma and lex_logprob.
    5. If no verb exists, check Form I verbal nouns/nouns (pattern 123/12ا3/12ة/12و3).
    6. Fall back to shortest active noun or primary entry.
    """

    def __init__(self, db: Optional[MorphologyDB] = None):
        if db is None:
            logger.info("Loading CAMeL MorphologyDB for RootGlossResolver...")
            db = MorphologyDB.builtin_db()
        self.db = db
        self._cache: Dict[str, str] = {}
        self._index_roots()

    def _index_roots(self) -> None:
        self.root_to_entries: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for stem, entries in self.db.stem_hash.items():
            for cat, entry in entries:
                r = entry.get("root")
                if r and r != "NTWS":
                    self.root_to_entries.setdefault(r, []).append((cat, entry))

    def resolve(self, root: Optional[str]) -> Optional[str]:
        if not root or root in ("0", "None", "NOT_IN_LEXICON", "NTWS", "PUNC"):
            return None
        if root in self._cache:
            return self._cache[root]

        entries = self.root_to_entries.get(root)
        if not entries:
            # Try normalizing hamza variations in root
            alt_r = root.replace("ء", "#").replace("أ", "#").replace("إ", "#").replace("ؤ", "#").replace("ئ", "#")
            entries = self.root_to_entries.get(alt_r)
            if not entries:
                return None

        # Priority 1: Form I active past verb (PV)
        p1 = []
        for cat, e in entries:
            if e.get("pos") == "verb" and e.get("vox") == "a":
                pat = e.get("pattern", "")
                if is_form1_verb_pattern(pat):
                    if "PV" in cat:
                        p1.append(e)
        if p1:
            p1.sort(key=lambda e: float(e.get("lex_logprob", "-99")), reverse=True)
            res = clean_gloss(p1[0].get("gloss", ""))
            self._cache[root] = res
            return res

        # Priority 2: Form I active imperfect verb (IV)
        p2 = []
        for cat, e in entries:
            if e.get("pos") == "verb" and e.get("vox") == "a":
                pat = e.get("pattern", "")
                if is_form1_verb_pattern(pat):
                    p2.append(e)
        if p2:
            p2.sort(key=lambda e: float(e.get("lex_logprob", "-99")), reverse=True)
            res = clean_gloss(p2[0].get("gloss", ""))
            self._cache[root] = res
            return res

        # Priority 3: Any active past verb
        p3 = [e for cat, e in entries if e.get("pos") == "verb" and e.get("vox") == "a"]
        if p3:
            p3.sort(key=lambda e: (float(e.get("lex_logprob", "-99")), -len(dediac_ar(e.get("lex", "")))), reverse=True)
            res = clean_gloss(p3[0].get("gloss", ""))
            self._cache[root] = res
            return res

        # Priority 4: Form I noun / verbal noun
        p4 = []
        for cat, e in entries:
            if e.get("pos") in ("noun", "adj"):
                pat = dediac_ar(e.get("pattern", ""))
                if pat in ("123", "12ا3", "12ة", "12", "12و3"):
                    p4.append(e)
        if p4:
            p4.sort(key=lambda e: float(e.get("lex_logprob", "-99")), reverse=True)
            res = clean_gloss(p4[0].get("gloss", ""))
            self._cache[root] = res
            return res

        # Priority 5: Shortest noun / entry
        entries_only = [e for cat, e in entries]
        entries_only.sort(key=lambda e: (float(e.get("lex_logprob", "-99")), -len(dediac_ar(e.get("lex", "")))), reverse=True)
        res = clean_gloss(entries_only[0].get("gloss", ""))
        self._cache[root] = res
        return res


class PatternMeaningResolver:
    """Resolves stem patterns against rules/pattern_meanings.yaml (M1)."""

    def __init__(self, yaml_path: Path = YAML_PATTERN_MEANINGS):
        self.yaml_path = yaml_path
        self.by_unvowelled: Dict[str, Dict[str, Any]] = {}
        self.by_vowelled: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.yaml_path.exists():
            logger.warning("Pattern meanings YAML not found at %s", self.yaml_path)
            return
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or []
        for item in data:
            unv = item.get("unvowelled")
            if unv:
                self.by_unvowelled[str(unv)] = item
            for vp in item.get("vowelled_patterns", []):
                self.by_vowelled[vp] = item

    def resolve(self, stem_pattern: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Returns (unvowelled_pattern, pattern_name_ar, function_description).
        """
        if not stem_pattern:
            return None, None, None

        unv = dediac_ar(stem_pattern)
        # 1. Exact unvowelled match
        if unv in self.by_unvowelled:
            item = self.by_unvowelled[unv]
            return unv, item.get("name_ar"), item.get("function")

        # 2. Vowelled match
        if stem_pattern in self.by_vowelled:
            item = self.by_vowelled[stem_pattern]
            return unv, item.get("name_ar"), item.get("function")

        # 3. Fallback heuristic for common verbal prefixes (e.g. Form X است123 / ست123)
        if unv.startswith("ست") and ("ست" + unv[2:]) in self.by_unvowelled:
            item = self.by_unvowelled["ست" + unv[2:]]
            return unv, item.get("name_ar"), item.get("function")

        return unv, None, "unregistered pattern"


class AttachmentResolver:
    """Resolves proclitics and enclitics to clean English functional descriptions."""

    CLITIC_MAP: Dict[str, Dict[str, str]] = {
        # Proclitics
        "ال": {"meaning": "definite (the)", "type": "article"},
        "و": {"meaning": "and", "type": "conjunction"},
        "ف": {"meaning": "so/then", "type": "conjunction"},
        "ب": {"meaning": "with/by/in", "type": "preposition"},
        "ل": {"meaning": "for/to", "type": "preposition"},
        "ك": {"meaning": "as/like", "type": "preposition"},
        "س": {"meaning": "future (will)", "type": "future_particle"},
        "أ": {"meaning": "question (is/whether?)", "type": "question_particle"},
        "ما": {"meaning": "what/relative", "type": "relative_particle"},
        # Enclitics
        "ه": {"meaning": "his/its", "type": "possessive_3ms"},
        "ها": {"meaning": "her/its", "type": "possessive_3fs"},
        "هم": {"meaning": "their (m.pl)", "type": "possessive_3mp"},
        "هن": {"meaning": "their (f.pl)", "type": "possessive_3fp"},
        "هما": {"meaning": "their (dual)", "type": "possessive_3d"},
        "ك": {"meaning": "your (m.sg)", "type": "possessive_2ms"},
        "كي": {"meaning": "your (f.sg)", "type": "possessive_2fs"},
        "كم": {"meaning": "your (m.pl)", "type": "possessive_2mp"},
        "كن": {"meaning": "your (f.pl)", "type": "possessive_2fp"},
        "كما": {"meaning": "your (dual)", "type": "possessive_2d"},
        "ي": {"meaning": "my", "type": "possessive_1s"},
        "ني": {"meaning": "me", "type": "object_1s"},
        "نا": {"meaning": "our/us", "type": "pronoun_1p"},
    }

    ENCLITIC_TAG_MAP: Dict[str, str] = {
        "1s_poss": "my (ـي)",
        "1s_pron": "me (ـني)",
        "1p_poss": "our (ـنا)",
        "1p_pron": "us (ـنا)",
        "2ms_poss": "your (ـكَ)",
        "2ms_pron": "you (ـكَ)",
        "2fs_poss": "your (ـكِ)",
        "2fs_pron": "you (ـكِ)",
        "2d_poss": "your dual (ـكما)",
        "2d_pron": "you dual (ـكما)",
        "2mp_poss": "your (ـكم)",
        "2mp_pron": "you (ـكم)",
        "2fp_poss": "your (ـكن)",
        "2fp_pron": "you (ـكن)",
        "3ms_poss": "his/its (ـهُ)",
        "3ms_pron": "him/it (ـهُ)",
        "3fs_poss": "her/its (ـها)",
        "3fs_pron": "her/it (ـها)",
        "3d_poss": "their dual (ـهما)",
        "3d_pron": "them dual (ـهما)",
        "3mp_poss": "their (ـهم)",
        "3mp_pron": "them (ـهم)",
        "3fp_poss": "their (ـهن)",
        "3fp_pron": "them (ـهن)",
    }

    def resolve(self, proclitics: List[str], enclitic: Optional[str], analysis: Dict[str, Any]) -> List[Dict[str, str]]:
        attachments: List[Dict[str, str]] = []

        # 1. Proclitics
        pos = analysis.get("pos", "")
        for p in proclitics:
            clean_p = dediac_ar(p)
            # If verb imperfect prefix (يـ / تـ / نـ / أـ)
            if pos == "verb" and clean_p in ("ي", "ت", "ن"):
                p_map = {"ي": "3rd person subject (he/it)", "ت": "imperfect subject (she/you)", "ن": "1st person plural (we)"}
                attachments.append({"surface": p, "meaning": p_map[clean_p], "type": "verb_prefix"})
            elif clean_p in self.CLITIC_MAP:
                info = self.CLITIC_MAP[clean_p]
                attachments.append({"surface": p, "meaning": info["meaning"], "type": info["type"]})
            else:
                attachments.append({"surface": p, "meaning": f"attached prefix ({p})", "type": "prefix"})

        # 2. Check prc tags in analysis if proclitics list was empty
        if not proclitics:
            if analysis.get("prc2") in ("wa_conj", "fa_conj", "fa_rc"):
                s = "و" if "wa" in analysis["prc2"] else "ف"
                attachments.append({"surface": s, "meaning": self.CLITIC_MAP[s]["meaning"], "type": "conjunction"})
            if analysis.get("prc1") in ("bi_prep", "li_prep", "ka_prep", "sa_fut"):
                tag = analysis["prc1"]
                s = "ب" if "bi" in tag else ("ل" if "li" in tag else ("ك" if "ka" in tag else "س"))
                attachments.append({"surface": s, "meaning": self.CLITIC_MAP[s]["meaning"], "type": "preposition_or_future"})
            if analysis.get("prc0") == "Al_det":
                attachments.append({"surface": "ال", "meaning": "definite (the)", "type": "article"})

        # 3. Enclitic
        enc_tag = analysis.get("enc0")
        if enc_tag and enc_tag != "0":
            meaning = self.ENCLITIC_TAG_MAP.get(enc_tag, enc_tag)
            attachments.append({"surface": enc_tag, "meaning": meaning, "type": "enclitic_pronoun"})
        elif enclitic:
            clean_enc = dediac_ar(enclitic)
            meaning = self.CLITIC_MAP.get(clean_enc, {}).get("meaning", enclitic)
            attachments.append({"surface": enclitic, "meaning": meaning, "type": "enclitic"})

        return attachments


class MeaningComposer:
    """
    Unified Arabic Word Meaning Composer.
    Integrates Root Primitive, Pattern Semantics, Clitic Attachments, and Sentence Frame Role.
    """

    ROLE_MAP: Dict[str, str] = {
        "فاعل": "doer of this sentence (فاعل)",
        "نائب فاعل": "passive subject of this sentence (نائب فاعل)",
        "مفعول به": "direct object of this sentence (مفعول به)",
        "مبتدأ": "topic / subject of nominal sentence (مبتدأ)",
        "خبر": "predicate of this sentence (خبر)",
        "اسم إنّ": "subject of inna (اسم إنّ)",
        "خبر إنّ": "predicate of inna (خبر إنّ)",
        "اسم كان": "subject of kana (اسم كان)",
        "خبر كان": "predicate of kana (خبر كان)",
        "مجرور بحرف": "prepositional object (مجرور بحرف)",
        "مضاف إليه": "genitive possessor / annex (مضاف إليه)",
        "نعت": "adjectival modifier (نعت)",
        "معطوف": "coordinated noun (معطوف)",
        "ظرف": "adverbial of time/place (ظرف)",
        "فعل": "main action / verb (فعل)",
        "أداة": "grammatical tool / connector (أداة)",
        "other": "contextual constituent (other)",
    }

    CASE_MAP: Dict[str, str] = {
        "nom": "nominative / مرفوع",
        "acc": "accusative / منصوب",
        "gen": "genitive / مجرور",
    }

    def __init__(
        self,
        mle: Optional[MLEDisambiguator] = None,
        parser: Optional[SentenceParser] = None,
        db: Optional[MorphologyDB] = None,
    ):
        logger.info("Initializing MeaningComposer components...")
        self.mle = mle if mle is not None else MLEDisambiguator.pretrained()
        self.parser = parser if parser is not None else SentenceParser()
        self.root_resolver = RootGlossResolver(db=db)
        self.pattern_resolver = PatternMeaningResolver()
        self.attachment_resolver = AttachmentResolver()
        logger.info("MeaningComposer ready.")

    def compose_sentence(
        self,
        sentence: Any,
        is_ud: bool = False,
    ) -> List[WordMeaningRecord]:
        """
        Compose structured meaning records for all words in a sentence.
        """
        # 1. Parse sentence structure and syntactic roles (Task 12 + 14)
        frames = self.parser.parse_sentence(sentence, is_ud=is_ud)

        # Collect word records from all clause frames
        word_records = []
        for frame in frames:
            word_records.extend(frame.words)

        # 2. Extract surface tokens
        if is_ud:
            raw_tokens = [w.surface for w in word_records]
        else:
            if isinstance(sentence, str):
                from structure.analyze import tokenize_sentence
                raw_tokens = tokenize_sentence(sentence)
            else:
                raw_tokens = [w.surface for w in word_records]

        # 3. Disambiguate with CAMeL MLE
        disambig_res = self.mle.disambiguate(raw_tokens)

        # 4. Compose meaning record for each word
        records: List[WordMeaningRecord] = []
        for idx, d in enumerate(disambig_res):
            surf = d.word
            clean_surf = dediac_ar(surf)
            analysis = d.analyses[0].analysis if d.analyses else {}

            # Alignment with reader word records
            w_rec = word_records[idx] if idx < len(word_records) else None
            role = w_rec.role if w_rec else "other"
            case = w_rec.case if w_rec else None

            # Extract root, stem pattern, proclitics, enclitic
            root, stem_pat, proclitics, enclitic = extract_stem_pattern(analysis)

            # If stem_pattern returned no root, check raw analysis root
            if not root:
                raw_r = analysis.get("root")
                if raw_r and raw_r not in ("0", "None", "NOT_IN_LEXICON", "NTWS", "PUNC"):
                    root = raw_r

            # Resolve root gloss
            root_gloss = self.root_resolver.resolve(root)

            # Resolve pattern semantics
            unv_pat, pat_name, pat_fn = self.pattern_resolver.resolve(stem_pat)

            # Resolve attachments
            attachments = self.attachment_resolver.resolve(proclitics, enclitic, analysis)

            # Build One-Line English Rendering
            one_line = self._build_rendering(
                surf=surf,
                pos=analysis.get("pos", "noun"),
                root=root,
                root_gloss=root_gloss,
                stem_pat=stem_pat,
                pat_name=pat_name,
                pat_fn=pat_fn,
                attachments=attachments,
                role=role,
                case=case,
                raw_gloss=clean_gloss(analysis.get("gloss", "")),
            )

            rec = WordMeaningRecord(
                surface=surf,
                clean_surface=clean_surf,
                root=root,
                root_meaning=root_gloss,
                pattern=stem_pat,
                pattern_unvowelled=unv_pat,
                pattern_name_ar=pat_name,
                pattern_function=pat_fn,
                attachments=attachments,
                sentence_role=role,
                case=case,
                one_line=one_line,
                analysis=analysis,
            )
            records.append(rec)

        return records

    def _build_rendering(
        self,
        surf: str,
        pos: str,
        root: Optional[str],
        root_gloss: Optional[str],
        stem_pat: Optional[str],
        pat_name: Optional[str],
        pat_fn: Optional[str],
        attachments: List[Dict[str, str]],
        role: str,
        case: Optional[str],
        raw_gloss: str,
    ) -> str:
        """
        Builds the synthesized one-line English rendering.
        Example: "الكاتبُ → writing (root ك.ت.ب) + the one who does it (فاعل) + definite (ال) + doer of this sentence (فاعل, nominative)"
        """
        parts: List[str] = []

        # 1. Punctuation
        if pos in ("punc", "PUNC") or surf in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "«", "»"):
            return f"{surf} → [punctuation]"

        # 2. Particles / Stopwords without root
        if not root or root in ("0", "None", "NOT_IN_LEXICON", "NTWS", "PUNC"):
            meaning = raw_gloss if raw_gloss else surf
            role_desc = self.ROLE_MAP.get(role, role)
            return f"{surf} → {meaning} ({pos}) + {role_desc}"

        # 3. Root Primitive
        r_str = root_gloss if root_gloss else raw_gloss
        parts.append(f"{r_str} (root {root})")

        # 4. Pattern Template
        if pat_fn and pat_fn != "unregistered pattern":
            pat_label = f"{pat_fn}"
            if pat_name:
                pat_label += f" ({pat_name})"
            parts.append(pat_label)
        elif pat_name:
            parts.append(f"pattern {pat_name}")
        elif stem_pat:
            parts.append(f"pattern {stem_pat}")

        # 5. Clitic Attachments
        if attachments:
            att_strs = [f"{a['meaning']}" for a in attachments]
            parts.append(" + ".join(att_strs))

        # 6. Sentence Syntactic Role & Case
        role_desc = self.ROLE_MAP.get(role, role)
        if case and case in self.CASE_MAP:
            case_desc = self.CASE_MAP[case].split(" / ")[0]
            parts.append(f"{role_desc} [{case_desc}]")
        else:
            parts.append(role_desc)

        return f"{surf} → " + " + ".join(parts)


def print_meaning_records(records: List[WordMeaningRecord]) -> None:
    """Print readable renderings for a sentence."""
    for r in records:
        print(f"  {r.one_line}")
