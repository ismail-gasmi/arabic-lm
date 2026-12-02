"""
Syntactic Case Assigner from Sentence Structure (Task 12 Step P5).

Implements Step 5 of Ismail's sentence reader procedure:
  - Run the Task 11 segmenter inside each slot, so the slot's case flows into its مركبات:
      - Head of فاعل slot is مرفوع (nom)
      - Head of نائب فاعل slot is مرفوع (nom)
      - Head of مفعول به slot is منصوب (acc)
      - Head of مبتدأ slot is مرفوع (nom); اسم إنّ is منصوب (acc); اسم كان is مرفوع (nom)
      - Head of خبر slot is مرفوع (nom); خبر كان is منصوب (acc); خبر إنّ is مرفوع (nom)
      - A نعت copies its head case (رفعاً ونصباً وجراً)
      - A مضاف إليه is مجرور (gen)
      - A معطوف copies its governing conjunct case
      - A مجرور بحرف is مجرور (gen)
      - A ظرف is منصوب (acc)
  - When a final haraka is written:
      - Use it to confirm or overturn the role.
      - Count how often a written ending changes a decision.

Codified in `rules/case_assignment.yaml` with classical Arabic citations.
"""

from __future__ import annotations

import re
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

from structure.clause_type import COPULA_LEMMAS, ClauseTypeDetector
from structure.eval_s3_ud import get_surface_tokens_alignment
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts


DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")

MABNI_WORDS: Set[str] = {
    "هذا", "هذه", "هذان", "هاتان", "هؤلاء", "ذلك", "تلك", "أولئك", "ذاك",
    "الذي", "التي", "الذين", "اللاتي", "اللواتي", "اللائي", "ما", "من",
    "هو", "هي", "هما", "هم", "هن", "أنت", "أنتِ", "أنتما", "أنتم", "أنتن",
    "أنا", "نحن", "هنا", "هناك", "هنالك", "حيث", "أين", "كيف", "متى", "كم",
}


@dataclass
class CaseDecision:
    token_id: int
    surface: str
    role: str
    decided_case: str  # "nom", "acc", "gen"
    rule_id: str
    confirmed_by_haraka: bool = False
    overturned_by_haraka: bool = False
    overturned_from_role: Optional[str] = None
    original_rule_id: Optional[str] = None
    reason: str = ""


class CaseAssigner:
    """
    Syntactic Case Assigner propagating slot case to heads and internal murakkabat.
    """

    def __init__(self, rules_path: Optional[Path] = None):
        if rules_path is None:
            rules_path = RULES_DIR / "case_assignment.yaml"
        self.rules_path = rules_path
        self.rules = self._load_rules()
        self.rule_registry = {r["id"]: r for r in self.rules}
        self.slot_filler = SlotFiller()
        self.segmenter = StructureSegmenter()
        self.opener_detector = OpenerDetector()
        self.clause_type_detector = ClauseTypeDetector()

    def _load_rules(self) -> List[Dict[str, Any]]:
        if not self.rules_path.exists():
            return []
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []

    def _verify_rule_id(self, rule_id: str):
        assert rule_id in self.rule_registry, (
            f"CaseAssigner emitted uncataloged rule ID: {rule_id}. "
            f"Every rule must exist in case_assignment.yaml with a source field."
        )

    def extract_final_haraka_type(self, vowelled_word: str) -> Optional[str]:
        """
        Extract the case indicated by the final written haraka or inflectional ending.
        Returns 'nom', 'acc', 'gen', or None if unvocalized / indeclinable.
        """
        # Clean punctuation
        stripped = re.sub(r'^[«\"\'\(\[\{\<\>«»\.\,\:\;\-\/\\\—\–\…]+', '', vowelled_word)
        stripped = re.sub(r'[،؛؟!؟\.\,\:\;\)\]\}\>»\"\'\-\/\\\—\–\…]+$', '', stripped).strip()
        if not stripped:
            return None

        unvowelled = strip_diacritics(stripped)
        if unvowelled in MABNI_WORDS:
            return None

        # Alif maqsura or long alif: indeclinable (muqaddar)
        if unvowelled.endswith("ى") or (unvowelled.endswith("ا") and not unvowelled.endswith("اء")):
            return None

        # Check dual / sound masculine plural suffixes
        if unvowelled.endswith("ون"):
            return "nom"
        if unvowelled.endswith("ين"):
            return "oblique"  # could be gen or acc

        # Extract last consonant and diacritics
        m = re.search(r'([\u0621-\u064A])([\u064B-\u0652\u0670]*)$', stripped)
        if not m:
            return None

        harakat = m.group(2)
        has_damma = ('\u064F' in harakat) or ('\u064C' in harakat)
        has_fatha = ('\u064E' in harakat) or ('\u064B' in harakat)
        has_kasra = ('\u0650' in harakat) or ('\u064D' in harakat)

        if has_damma:
            return "nom"
        if has_fatha:
            return "acc"
        if has_kasra:
            return "gen"

        # Check tanwin alif (e.g. كتاباً)
        if stripped.endswith("اً") or stripped.endswith("ا"):
            if '\u064B' in stripped[-3:]:
                return "acc"

        return None

    def assign_sentence_cases(
        self,
        sent: Dict[str, Any],
        setting: str = "G",
        s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
        use_written_endings: bool = True,
        visible_mask: Optional[List[bool]] = None,
    ) -> Dict[int, CaseDecision]:
        """
        Assign syntactic case to all eligible words in the sentence.
        """
        tokens = {t["id"]: t for t in sent["tokens"]}
        tok_list = sent["tokens"]

        # Step 1: Obtain roles from SlotFiller
        pred_roles = self.slot_filler.assign_sentence_roles(
            sent, setting=setting, s_camel_analyses=s_camel_analyses
        )

        # Identify clause opener types for each clause to distinguish اسم إنّ and خبر كان
        starts = get_gold_clause_starts(sent)
        token_clause_opener: Dict[int, str] = {}
        align = get_surface_tokens_alignment(sent) if "mwt" in sent else [(t["form"], [t["id"]]) for t in sent["tokens"]]

        for ci in range(len(starts)):
            st = starts[ci]
            en = starts[ci + 1] - 1 if ci + 1 < len(starts) else len(tok_list)
            c_toks = [t for t in tok_list if st <= t["id"] <= en]

            if setting == "G":
                conn, opener, next_idx = self.opener_detector.detect_opener(c_toks)
                op_type = opener.class_ if opener else "none"
            else:
                c_surf_indices = [s_i for s_i, (_, tids) in enumerate(align) if any(st <= tid <= en for tid in tids)]
                if c_surf_indices and s_camel_analyses:
                    c_slice = [s_camel_analyses[s_i] for s_i in c_surf_indices]
                    conn, opener, next_idx = self.opener_detector.detect_opener(c_slice)
                    op_type = opener.class_ if opener else "none"
                else:
                    op_type = "none"

            for t in c_toks:
                token_clause_opener[t["id"]] = op_type

        # Step 2: Assign initial cases based on roles and openers
        decisions: Dict[int, CaseDecision] = {}

        for tid, r_info in pred_roles.items():
            t = tokens[tid]
            role = r_info["role"]
            surface = t["form"]
            opener_type = token_clause_opener.get(tid, "none")

            dec_case = None
            rule_id = None

            if role == "فاعل":
                dec_case = "nom"
                rule_id = "case_fail"
            elif role == "نائب فاعل":
                dec_case = "nom"
                rule_id = "case_naib_fail"
            elif role == "مفعول به":
                dec_case = "acc"
                rule_id = "case_maful_bih"
            elif role == "مبتدأ":
                if opener_type in ("inna_sister", "inna", "nasikh_inna"):
                    dec_case = "acc"
                    rule_id = "case_ism_inna"
                elif opener_type in ("kana_sister", "kana", "nasikh_kana"):
                    dec_case = "nom"
                    rule_id = "case_ism_kana"
                else:
                    dec_case = "nom"
                    rule_id = "case_mubtada"
            elif role == "خبر":
                if opener_type in ("kana_sister", "kana", "nasikh_kana"):
                    dec_case = "acc"
                    rule_id = "case_khabar_kana"
                elif opener_type in ("inna_sister", "inna", "nasikh_inna"):
                    dec_case = "nom"
                    rule_id = "case_khabar_inna"
                else:
                    dec_case = "nom"
                    rule_id = "case_khabar"
            elif role == "مجرور بحرف":
                dec_case = "gen"
                rule_id = "case_majrur_harf"
            elif role == "مضاف إليه":
                dec_case = "gen"
                rule_id = "case_mudaf_ilayh"
            elif role == "ظرف":
                dec_case = "acc"
                rule_id = "case_zarf"

            if dec_case and rule_id:
                self._verify_rule_id(rule_id)
                decisions[tid] = CaseDecision(
                    token_id=tid,
                    surface=surface,
                    role=role,
                    decided_case=dec_case,
                    rule_id=rule_id,
                )

        # Step 3: Propagate case to dependents inside slots (مركبات: نعت and معطوف)
        if setting == "G":
            # Pass 1: Propagate to نعت (adjective modifier copies head)
            for t in tok_list:
                tid = t["id"]
                if tid not in decisions and t["deprel"] == "amod":
                    head_id = t["head"]
                    if head_id in decisions:
                        h_case = decisions[head_id].decided_case
                        self._verify_rule_id("case_naat")
                        decisions[tid] = CaseDecision(
                            token_id=tid,
                            surface=t["form"],
                            role="نعت",
                            decided_case=h_case,
                            rule_id="case_naat",
                        )

            # Pass 2: Propagate to معطوف (conjunct copies antecedent)
            for t in tok_list:
                tid = t["id"]
                if tid not in decisions and t["deprel"] == "conj":
                    head_id = t["head"]
                    if head_id in decisions:
                        h_case = decisions[head_id].decided_case
                        self._verify_rule_id("case_matuf")
                        decisions[tid] = CaseDecision(
                            token_id=tid,
                            surface=t["form"],
                            role="معطوف",
                            decided_case=h_case,
                            rule_id="case_matuf",
                        )

            # Pass 3: Second iteration for chained naat / atf
            for t in tok_list:
                tid = t["id"]
                if tid not in decisions and t["deprel"] in ("amod", "conj"):
                    head_id = t["head"]
                    if head_id in decisions:
                        h_case = decisions[head_id].decided_case
                        r_id = "case_naat" if t["deprel"] == "amod" else "case_matuf"
                        self._verify_rule_id(r_id)
                        decisions[tid] = CaseDecision(
                            token_id=tid,
                            surface=t["form"],
                            role="نعت" if t["deprel"] == "amod" else "معطوف",
                            decided_case=h_case,
                            rule_id=r_id,
                        )

        else:
            # Setting C: Propagate through Segmenter links
            assert s_camel_analyses is not None
            seg_res = self.segmenter.segment_sentence(s_camel_analyses)
            links = seg_res.get("links", [])

            for l in links:
                rel = l["relation"]
                dep_s_i = l["dependent"]
                head_s_i = l.get("governor") if "governor" in l else l.get("head")
                if head_s_i is None or dep_s_i is None:
                    continue
                if dep_s_i >= len(align) or head_s_i >= len(align):
                    continue
                dep_tids = align[dep_s_i][1]
                head_tids = align[head_s_i][1]
                target_dep_id = dep_tids[0] if len(dep_tids) == 1 else dep_tids[-1]
                target_head_id = head_tids[0] if len(head_tids) == 1 else head_tids[-1]

                if target_dep_id not in decisions and target_head_id in decisions:
                    h_case = decisions[target_head_id].decided_case
                    if rel == "naat":
                        self._verify_rule_id("case_naat")
                        decisions[target_dep_id] = CaseDecision(
                            token_id=target_dep_id,
                            surface=tok_list[target_dep_id - 1]["form"],
                            role="نعت",
                            decided_case=h_case,
                            rule_id="case_naat",
                        )
                    elif rel in ("atf", "conj"):
                        self._verify_rule_id("case_matuf")
                        decisions[target_dep_id] = CaseDecision(
                            token_id=target_dep_id,
                            surface=tok_list[target_dep_id - 1]["form"],
                            role="معطوف",
                            decided_case=h_case,
                            rule_id="case_matuf",
                        )

        # Step 4: Written harakat check (confirm or overturn)
        if use_written_endings:
            for i, t in enumerate(tok_list):
                tid = t["id"]
                # If a visibility mask is provided, check if ending on this token is visible
                if visible_mask is not None and not visible_mask[i]:
                    continue

                vowelled_word = t["form"]
                written_case = self.extract_final_haraka_type(vowelled_word)
                if not written_case or written_case == "oblique":
                    continue

                if tid in decisions:
                    cur_dec = decisions[tid]
                    pred_case = cur_dec.decided_case

                    if written_case == pred_case:
                        # Confirmed by written ending
                        cur_dec.confirmed_by_haraka = True
                    else:
                        # Overturn logic: written ending contradicts assigned case
                        cur_dec.overturned_by_haraka = True
                        cur_dec.overturned_from_role = cur_dec.role
                        cur_dec.original_rule_id = cur_dec.rule_id

                        if cur_dec.role == "فاعل" and written_case == "gen":
                            # Candidate subject has kasra -> actually majrur / mudaf ilayh
                            cur_dec.role = "مضاف إليه"
                            cur_dec.decided_case = "gen"
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = "fail_with_kasra_overturned_to_gen"

                        elif cur_dec.role == "فاعل" and written_case == "acc":
                            # Fronted object: noun has fatha
                            cur_dec.role = "مفعول به"
                            cur_dec.decided_case = "acc"
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = "fail_with_fatha_overturned_to_acc"

                        elif cur_dec.role == "مفعول به" and written_case == "nom":
                            # Postponed subject: noun has damma
                            cur_dec.role = "فاعل"
                            cur_dec.decided_case = "nom"
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = "maful_with_damma_overturned_to_nom"

                        elif cur_dec.role == "مبتدأ" and written_case == "acc":
                            cur_dec.decided_case = "acc"
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = "mubtada_acc_overturned"

                        elif cur_dec.role == "خبر" and written_case == "acc":
                            cur_dec.decided_case = "acc"
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = "khabar_acc_overturned"
                        else:
                            # Direct adjustment based on explicit vowel
                            cur_dec.decided_case = written_case
                            cur_dec.rule_id = "case_written_haraka_overturn"
                            cur_dec.reason = f"overturned_to_{written_case}"

                        self._verify_rule_id("case_written_haraka_overturn")
                else:
                    # Token was not decided by rules, but has explicit case ending
                    self._verify_rule_id("case_written_haraka_confirm")
                    role_map = {"nom": "فاعل", "acc": "مفعول به", "gen": "مجرور بحرف"}
                    decisions[tid] = CaseDecision(
                        token_id=tid,
                        surface=t["form"],
                        role=role_map.get(written_case, "other"),
                        decided_case=written_case,
                        rule_id="case_written_haraka_confirm",
                        confirmed_by_haraka=True,
                        reason="assigned_from_visible_ending",
                    )

        return decisions
