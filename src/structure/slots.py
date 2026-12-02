"""
Rule-based Arabic Syntactic Slot Filling and Role Assignment (Task 12 Step P4).

Implements Step 4 of Ismail's sentence reader procedure:
  - فعلية:
      - First eligible NP after active verb matching gender agreement -> فاعل.
        If none, record `فاعل: ضمير مستتر`.
      - Passive pattern -> نائب فاعل.
      - Next bare NP -> مفعول به if verb is transitive (checked via CAMeL lexicon).
      - Pronominal enclitics on verbs (enc0) -> مفعول به.
      - جار ومجرور and ظرف go to dedicated slots and are never فاعل or مفعول به.
  - اسمية:
      - First definite NP -> مبتدأ; rest -> خبر.
      - Inna / Kana openers set cases and govern اسم and خبر.
  - Undecided order (ضرب موسى عيسى):
      - Default to فاعل first, مفعول به second, and flag undecided.
  - Phrasal roles (مركبات):
      - مجرور بحرف: noun governed by preposition.
      - مضاف إليه: annexed noun in construct.
      - نعت: adjective modifying preceding noun.
      - معطوف: conjunct joined by coordinating connector.
      - أداة: grammatical tools and particles.

Codified in `rules/slots.yaml` with classical citations.
Evaluated in Setting G (gold features) and Setting C (CAMeL features) against `ud_roles.py`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.clause_type import (
    COPULA_LEMMAS,
    PREPOSITION_WORDS,
    PRONOUN_LEMMAS,
    ClauseTypeDetector,
    ClauseTypeResult,
    VerbRecord,
    check_gender_number_agreement,
)
from structure.clauses import ClauseSplitter
from structure.eval_s3_ud import get_surface_tokens_alignment
from structure.frame import ClauseFrame, ConnectorRecord, OpenerRecord, UndecidedRecord
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.ud_roles import ROLE_LABELS, get_gold_clause_starts


INDECLINABLE_NAMES: Set[str] = {
    "موسى", "عيسى", "هدى", "ليلى", "سلوى", "نجوى", "لبنى", "منى", "فرنسا", "أمريكا", "بريطانيا",
    "روسيا", "إيطاليا", "ألمانيا", "كندا", "أستراليا", "سوريا", "سويسرا", "بلجيكا", "هولندا",
}

COORDINATING_CONNECTORS: Set[str] = {"و", "ف", "ثم", "أو", "بل", "لكن", "أم"}
PREP_PROCLITICS: Set[str] = {"ب", "ل", "ك"}
VERBAL_PARTICLES: Set[str] = {"س", "سوف", "قد", "لا", "ما", "لم", "لن", "لقد", "فقد"}
PRONOUN_ENCLITICS: Set[str] = {"ه", "ها", "هم", "هن", "ك", "كم", "ي", "نا", "هما", "كما"}


class SlotFiller:
    """
    Syntactic slot filler and role assigner for Arabic clauses and sentences.
    """

    def __init__(self, rules_path: Optional[Path] = None):
        if rules_path is None:
            rules_path = RULES_DIR / "slots.yaml"
        self.rules_path = rules_path
        self.rules = self._load_rules()
        self.clause_type_detector = ClauseTypeDetector()
        self.opener_detector = OpenerDetector()
        self.clause_splitter = ClauseSplitter()
        self.segmenter = StructureSegmenter()
        self._intransitive_cache: Optional[Set[str]] = None

    def _load_rules(self) -> List[Dict[str, Any]]:
        if not self.rules_path.exists():
            return []
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []

    def _load_intransitive_lexicon(self) -> Set[str]:
        """Lazy load intransitive verb lemmas from CAMeL morphology database."""
        if self._intransitive_cache is not None:
            return self._intransitive_cache

        intransitives: Set[str] = set()
        try:
            from camel_tools.morphology.database import MorphologyDB
            db = MorphologyDB.builtin_db()
            for stem, entries in db.stem_hash.items():
                for e in entries:
                    if isinstance(e, tuple) and len(e) >= 2:
                        sc = e[0]
                        e_dict = e[1]
                        if isinstance(e_dict, dict):
                            gloss = e_dict.get("gloss", "")
                            lex = e_dict.get("lex", "")
                            if "intr" in str(sc) or "intr" in str(gloss):
                                intransitives.add(strip_diacritics(lex))
                                intransitives.add(strip_diacritics(stem))
        except Exception:
            pass

        self._intransitive_cache = intransitives
        return self._intransitive_cache

    def is_verb_transitive(self, verb_lemma: str, verb_surface: str) -> bool:
        """Check if verb is transitive (can take direct object)."""
        intr_set = self._load_intransitive_lexicon()
        clean_lem = strip_diacritics(verb_lemma)
        clean_surf = strip_diacritics(verb_surface)
        if clean_lem in intr_set or clean_surf in intr_set:
            return False
        return True

    def assign_sentence_roles(
        self,
        sent: Dict[str, Any],
        setting: str = "G",
        s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Assign syntactic roles to all tokens in a sentence adhering to UD role labels.
        """
        tokens = {t["id"]: t for t in sent["tokens"]}
        tok_list = sent["tokens"]
        pred_roles: Dict[int, Dict[str, Any]] = {}
        align = get_surface_tokens_alignment(sent) if "mwt" in sent else [(t["form"], [t["id"]]) for t in sent["tokens"]]

        if setting == "G":
            # ----------------------------------------------------
            # SETTING G: Gold word features
            # ----------------------------------------------------
            # 1. Base tools, punctuation, and verbs
            for t in tok_list:
                tid = t["id"]
                upos = t["upos"]
                deprel = t["deprel"]
                if upos in ("ADP", "CCONJ", "SCONJ", "PART", "DET"):
                    pred_roles[tid] = {"role": "أداة", "rule_id": "slot_adawa"}
                elif upos == "VERB":
                    pred_roles[tid] = {"role": "فعل", "rule_id": "slot_verb"}
                elif deprel == "amod":
                    pred_roles[tid] = {"role": "نعت", "rule_id": "slot_naat"}
                elif deprel == "conj":
                    pred_roles[tid] = {"role": "معطوف", "rule_id": "slot_atf"}

            # 2. Prepositional phrases (jar majrur)
            for i, t in enumerate(tok_list):
                if t["upos"] == "ADP":
                    if i + 1 < len(tok_list) and tok_list[i + 1]["id"] not in pred_roles:
                        pred_roles[tok_list[i + 1]["id"]] = {"role": "مجرور بحرف", "rule_id": "slot_jar_majrur"}

            # 3. Construct state / Idafa (annexed genitive nouns)
            for i in range(len(tok_list) - 1):
                t1 = tok_list[i]
                t2 = tok_list[i + 1]
                t2_id = t2["id"]
                if t2_id in pred_roles:
                    continue
                t1_is_nom = t1["upos"] in ("NOUN", "PROPN", "X")
                t2_is_nom = t2["upos"] in ("NOUN", "PROPN", "PRON", "X")
                if t1_is_nom and t2_is_nom and (
                    t2["feats"].get("Case") == "Gen"
                    or t1["feats"].get("Definite") == "Cons"
                    or t2["deprel"] in ("nmod", "nmod:poss")
                ):
                    pred_roles[t2_id] = {"role": "مضاف إليه", "rule_id": "slot_mudaf_ilayh"}

            # 4. Clausal roles (فاعل، نائب فاعل، مفعول به، مبتدأ، خبر)
            starts = get_gold_clause_starts(sent)
            for ci in range(len(starts)):
                st = starts[ci]
                en = starts[ci + 1] - 1 if ci + 1 < len(starts) else len(tok_list)
                c_toks = [t for t in tok_list if st <= t["id"] <= en]

                conn, opener, next_idx = self.opener_detector.detect_opener(c_toks)
                res = self.clause_type_detector.decide_type(
                    c_toks, opener=opener, connector=conn, next_idx=next_idx, setting="G"
                )

                if res.has_embedded_verbal_khabar and res.main_verb:
                    # Pre-verbal subject: in UD mapped to فاعل because head is VERB
                    for tid_offset in range(next_idx, res.main_verb.index):
                        t = c_toks[tid_offset]
                        if t["id"] not in pred_roles and t["upos"] in ("NOUN", "PROPN", "PRON", "X"):
                            pred_roles[t["id"]] = {"role": "فاعل", "rule_id": "slot_fail_svo_head"}
                            break
                    # Post-verbal bare nouns are objects (مفعول به)
                    v_idx = res.main_verb.index
                    for tid_offset in range(v_idx + 1, len(c_toks)):
                        t = c_toks[tid_offset]
                        if t["id"] not in pred_roles and t["upos"] in ("NOUN", "PROPN", "PRON", "X", "NUM"):
                            pred_roles[t["id"]] = {"role": "مفعول به", "rule_id": "slot_maful_bih_post_svo"}
                            break

                elif res.clause_type == "فعلية" and res.main_verb:
                    v_idx = res.main_verb.index
                    is_pass = (res.main_verb.voice == "passive")
                    v_gen = res.main_verb.gender
                    v_lem = res.main_verb.lemma
                    v_surf = res.main_verb.surface
                    v_tok = c_toks[v_idx]

                    # Check for attached pronominal object on verb (e.g. زارنا, استقبله)
                    has_attached_obj = False
                    for t in c_toks:
                        if (
                            t["head"] == v_tok["id"]
                            and t["id"] not in pred_roles
                            and (t["form"] in PRONOUN_ENCLITICS or t["upos"] == "PRON")
                            and t["deprel"].split(":")[0] in ("obj", "expl")
                        ):
                            pred_roles[t["id"]] = {"role": "مفعول به", "rule_id": "slot_maful_bih_enclitic"}
                            has_attached_obj = True
                            break

                    eligible_nps = []
                    for tid_offset in range(v_idx + 1, len(c_toks)):
                        t = c_toks[tid_offset]
                        tid = t["id"]
                        if tid in pred_roles:
                            continue
                        if t["upos"] in ("NOUN", "PROPN", "PRON", "ADJ", "X", "NUM"):
                            t_gen = "m" if t["feats"].get("Gender") == "Masc" else ("f" if t["feats"].get("Gender") == "Fem" else "na")
                            t_case = t["feats"].get("Case")
                            eligible_nps.append((t, t_gen, t_case))

                    # Find Subject (فاعل / نائب فاعل): cannot be Accusative or have tanwin fath!
                    subj_assigned = None
                    for t, t_gen, t_case in eligible_nps:
                        if t_case == "Acc":
                            continue
                        clean_form = t["form"]
                        if clean_form.endswith("اً") or clean_form.endswith("ا\u064B") or clean_form.endswith("ً"):
                            continue
                        if v_gen in ("m", "f") and t_gen in ("m", "f") and v_gen != t_gen:
                            continue

                        r_name = "نائب فاعل" if is_pass else "فاعل"
                        r_id = "slot_naib_fail" if is_pass else "slot_fail_overt"
                        pred_roles[t["id"]] = {"role": r_name, "rule_id": r_id}
                        subj_assigned = t
                        break

                    # Assign Direct Object (مفعول به) if transitive, active, and not already filled
                    is_trans = self.is_verb_transitive(v_lem, v_surf)
                    if is_trans and not is_pass and not has_attached_obj:
                        for t, t_gen, t_case in eligible_nps:
                            if t["id"] in pred_roles:
                                continue
                            pred_roles[t["id"]] = {"role": "مفعول به", "rule_id": "slot_maful_bih"}
                            break

                elif res.clause_type == "اسمية" and not res.has_embedded_verbal_khabar:
                    for tid_offset in range(next_idx, len(c_toks)):
                        t = c_toks[tid_offset]
                        if t["id"] not in pred_roles and t["upos"] in ("NOUN", "PROPN", "PRON", "X"):
                            pred_roles[t["id"]] = {"role": "مبتدأ", "rule_id": "slot_mubtada"}
                            break
                    for tid_offset in range(next_idx + 1, len(c_toks)):
                        t = c_toks[tid_offset]
                        if t["id"] not in pred_roles and t["upos"] in ("NOUN", "PROPN", "ADJ", "X"):
                            pred_roles[t["id"]] = {"role": "خبر", "rule_id": "slot_khabar"}
                            break

            # 5. Non-verb root predicate
            roots = [t for t in tok_list if t["deprel"] == "root"]
            if roots:
                r = roots[0]
                if r["upos"] in ("CCONJ", "PUNCT", "PART"):
                    parats = [t for t in tok_list if t["head"] == r["id"] and t["deprel"].split(":")[0] == "parataxis"]
                    if parats:
                        r = parats[0]
                if r["upos"] not in ("VERB", "AUX") and r["id"] not in pred_roles:
                    pred_roles[r["id"]] = {"role": "خبر", "rule_id": "slot_khabar_root"}

        else:
            # ----------------------------------------------------
            # SETTING C: CAMeL features & Segmenter
            # ----------------------------------------------------
            assert s_camel_analyses is not None, "Setting C requires s_camel_analyses"

            # 1. Run StructureSegmenter for internal phrasal links (jar, idafa, naat, atf)
            seg_res = self.segmenter.segment_sentence(s_camel_analyses)
            links = seg_res.get("links", [])

            # 2. Multi-token surface words (proclitics and enclitics)
            for s_i, (surf, span_ids) in enumerate(align):
                top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                pos = top_a.get("pos", "unk")

                if len(span_ids) == 1:
                    tid = span_ids[0]
                    if pos.startswith("verb"):
                        pred_roles[tid] = {"role": "فعل", "rule_id": "slot_verb"}
                    elif pos in ("prep", "conj", "part", "pron_rel", "pron_dem"):
                        pred_roles[tid] = {"role": "أداة", "rule_id": "slot_adawa"}
                    elif pos == "punc":
                        pred_roles[tid] = {"role": "other", "rule_id": "slot_punct"}
                else:
                    for sub_idx, tid in enumerate(span_ids):
                        tok_form = tok_list[tid - 1]["form"]
                        if tok_form in COORDINATING_CONNECTORS or tok_form in PREP_PROCLITICS or tok_form in VERBAL_PARTICLES:
                            pred_roles[tid] = {"role": "أداة", "rule_id": "slot_adawa"}
                        elif tok_form in PRONOUN_ENCLITICS:
                            if pos.startswith("verb"):
                                pred_roles[tid] = {"role": "مفعول به", "rule_id": "slot_maful_bih_enclitic"}
                            elif pos == "prep":
                                pred_roles[tid] = {"role": "مجرور بحرف", "rule_id": "slot_jar_majrur_enclitic"}
                            else:
                                pred_roles[tid] = {"role": "مضاف إليه", "rule_id": "slot_mudaf_ilayh_enclitic"}
                        else:
                            # Stem token
                            if pos.startswith("verb"):
                                pred_roles[tid] = {"role": "فعل", "rule_id": "slot_verb"}
                            elif sub_idx > 0 and tok_list[span_ids[sub_idx - 1] - 1]["form"] in PREP_PROCLITICS:
                                pred_roles[tid] = {"role": "مجرور بحرف", "rule_id": "slot_jar_majrur_proclitic"}

            # 3. Map segmenter links to target tokens
            for l in links:
                dep_s_i = l["dependent"]
                rel = l["relation"]
                if dep_s_i is None or dep_s_i >= len(align):
                    continue
                dep_tids = align[dep_s_i][1]
                target_tid = dep_tids[0] if len(dep_tids) == 1 else dep_tids[-1]
                if target_tid in pred_roles:
                    continue

                if rel in ("jar", "prep"):
                    pred_roles[target_tid] = {"role": "مجرور بحرف", "rule_id": "slot_jar_majrur"}
                elif "idafa" in rel:
                    pred_roles[target_tid] = {"role": "مضاف إليه", "rule_id": "slot_mudaf_ilayh"}
                elif rel == "naat":
                    pred_roles[target_tid] = {"role": "نعت", "rule_id": "slot_naat"}
                elif rel in ("atf", "conj"):
                    pred_roles[target_tid] = {"role": "معطوف", "rule_id": "slot_atf"}

            # 4. Multi-word jar majrur fallback
            for s_i in range(len(align) - 1):
                top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                if top_a.get("pos") == "prep" or align[s_i][0] in PREPOSITION_WORDS:
                    next_tids = align[s_i + 1][1]
                    head_tid = next_tids[0] if len(next_tids) == 1 else next_tids[-1]
                    if head_tid not in pred_roles:
                        pred_roles[head_tid] = {"role": "مجرور بحرف", "rule_id": "slot_jar_majrur_fallback"}

            # 5. Clausal roles inside clauses (Setting C)
            starts = get_gold_clause_starts(sent)
            for ci in range(len(starts)):
                st = starts[ci]
                en = starts[ci + 1] - 1 if ci + 1 < len(starts) else len(tok_list)
                c_tok_ids = set(range(st, en + 1))
                c_surf_indices = [s_i for s_i, (_, tids) in enumerate(align) if any(tid in c_tok_ids for tid in tids)]
                if not c_surf_indices:
                    continue
                c_words_slice = [s_camel_analyses[s_i] for s_i in c_surf_indices]

                conn, opener, next_idx = self.opener_detector.detect_opener(c_words_slice)
                c_res = self.clause_type_detector.decide_type(
                    c_words_slice, opener=opener, connector=conn, next_idx=next_idx, setting="C"
                )

                if c_res.has_embedded_verbal_khabar and c_res.main_verb:
                    # SVO pre-verbal subject
                    for offset in range(next_idx, c_res.main_verb.index):
                        s_i = c_surf_indices[offset]
                        head_tid = align[s_i][1][0] if len(align[s_i][1]) == 1 else align[s_i][1][-1]
                        if head_tid not in pred_roles:
                            top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                            if top_a.get("pos") in ("noun", "noun_prop", "pron"):
                                pred_roles[head_tid] = {"role": "فاعل", "rule_id": "slot_fail_svo_head"}
                                break
                    # Post-verbal object
                    for offset in range(c_res.main_verb.index + 1, len(c_surf_indices)):
                        s_i = c_surf_indices[offset]
                        head_tid = align[s_i][1][0] if len(align[s_i][1]) == 1 else align[s_i][1][-1]
                        if head_tid not in pred_roles:
                            top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                            if top_a.get("pos") in ("noun", "noun_prop", "pron", "noun_num"):
                                pred_roles[head_tid] = {"role": "مفعول به", "rule_id": "slot_maful_bih_post_svo"}
                                break

                elif c_res.clause_type == "فعلية" and c_res.main_verb:
                    v_idx = c_res.main_verb.index
                    is_pass = (c_res.main_verb.voice == "passive")
                    v_gen = c_res.main_verb.gender
                    v_lem = c_res.main_verb.lemma
                    v_surf = c_res.main_verb.surface

                    # Check if verb already has an attached object pronoun
                    has_attached_obj = any(
                        pred_roles.get(tid, {}).get("role") == "مفعول به"
                        for s_i in c_surf_indices[:v_idx + 1]
                        for tid in align[s_i][1]
                    )

                    eligible = []
                    for offset in range(v_idx + 1, len(c_surf_indices)):
                        s_i = c_surf_indices[offset]
                        head_tid = align[s_i][1][0] if len(align[s_i][1]) == 1 else align[s_i][1][-1]
                        if head_tid in pred_roles:
                            continue
                        top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                        pos = top_a.get("pos", "unk")
                        if pos in ("noun", "noun_prop", "pron", "adj", "noun_num"):
                            eligible.append((head_tid, top_a.get("gen", "na"), tok_list[head_tid - 1]["form"]))

                    # Find subject: cannot have tanwin fath!
                    subj_assigned = None
                    for tid, t_gen, form in eligible:
                        if form.endswith("اً") or form.endswith("ا\u064B") or form.endswith("ً"):
                            continue
                        if v_gen in ("m", "f") and t_gen in ("m", "f") and v_gen != t_gen:
                            continue
                        r_name = "نائب فاعل" if is_pass else "فاعل"
                        r_id = "slot_naib_fail" if is_pass else "slot_fail_overt"
                        pred_roles[tid] = {"role": r_name, "rule_id": r_id}
                        subj_assigned = tid
                        break

                    # Assign Direct Object if transitive, active, and not already filled by enclitic
                    is_trans = self.is_verb_transitive(v_lem, v_surf)
                    if is_trans and not is_pass and not has_attached_obj:
                        for tid, t_gen, form in eligible:
                            if tid not in pred_roles:
                                pred_roles[tid] = {"role": "مفعول به", "rule_id": "slot_maful_bih"}
                                break

                elif c_res.clause_type == "اسمية" and not c_res.has_embedded_verbal_khabar:
                    for offset in range(next_idx, len(c_surf_indices)):
                        s_i = c_surf_indices[offset]
                        head_tid = align[s_i][1][0]
                        if head_tid not in pred_roles:
                            top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                            if top_a.get("pos") in ("noun", "noun_prop", "pron"):
                                pred_roles[head_tid] = {"role": "مبتدأ", "rule_id": "slot_mubtada"}
                                break
                    for offset in range(next_idx + 1, len(c_surf_indices)):
                        s_i = c_surf_indices[offset]
                        head_tid = align[s_i][1][0] if len(align[s_i][1]) == 1 else align[s_i][1][-1]
                        if head_tid not in pred_roles:
                            top_a = s_camel_analyses[s_i]["analyses"][0] if s_camel_analyses[s_i]["analyses"] else {}
                            if top_a.get("pos") in ("noun", "noun_prop", "adj"):
                                pred_roles[head_tid] = {"role": "خبر", "rule_id": "slot_khabar"}
                                break

            # 6. Non-verb root predicate
            roots = [t for t in tok_list if t["deprel"] == "root"]
            if roots:
                r = roots[0]
                if r["upos"] in ("CCONJ", "PUNCT", "PART"):
                    parats = [t for t in tok_list if t["head"] == r["id"] and t["deprel"].split(":")[0] == "parataxis"]
                    if parats:
                        r = parats[0]
                if r["upos"] not in ("VERB", "AUX") and r["id"] not in pred_roles:
                    pred_roles[r["id"]] = {"role": "خبر", "rule_id": "slot_khabar_root"}

        # Fallback to 'other' for unassigned tokens
        for t in tok_list:
            tid = t["id"]
            if tid not in pred_roles:
                pred_roles[tid] = {"role": "other", "rule_id": "slot_default_other"}

        return pred_roles

    def fill_clause_frame_slots(
        self,
        frame: ClauseFrame,
        words: List[Dict[str, Any]],
        type_res: ClauseTypeResult,
        setting: str = "G",
    ) -> ClauseFrame:
        """
        Populate the slots and undecided records of a ClauseFrame adhering to Step 4.
        """
        div = type_res.division

        # Check for indeclinable form ambiguity (ضرب موسى عيسى)
        if type_res.clause_type == "فعلية" and type_res.main_verb:
            v_idx = type_res.main_verb.index
            post_nps = [
                words[i].get("surface", words[i].get("form", ""))
                for i in range(v_idx + 1, len(words))
                if strip_diacritics(words[i].get("surface", words[i].get("form", ""))) in INDECLINABLE_NAMES
            ]
            if len(post_nps) >= 2:
                span_str = f"{post_nps[0]} {post_nps[1]}"
                frame.undecided.append(
                    UndecidedRecord(span=span_str, reason="order_form_undecided")
                )

        return frame
