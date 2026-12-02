"""
UD Role and Link Extraction for Arabic Syntax Analysis.

Implements shared definitions for Task 10:
  - Arabic role labels from UD (فعل، فاعل، نائب فاعل، مفعول به، مبتدأ، خبر، مجرور بحرف، مضاف إليه، نعت، معطوف، أداة، other)
  - Link classes: جر، إضافة، نعت، فعل→فاعل، فعل→مفعول، مبتدأ→خبر، عطف، ناسخ
  - Surface word distance counting multiword clitics once
  - Task 09 segment containment (gold features)
  - Gold clause boundaries from UD subtrees
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import UPOS_MAP, get_surface_tokens_alignment
from structure.segmenter import StructureSegmenter, strip_diacritics

# Nawasikh Lemmas (unvowelled canonical forms)
KANA_LEMMAS: Set[str] = {
    "كان", "أصبح", "اصبح", "أمسى", "امسى", "أضحى", "اضحى",
    "بات", "ظل", "صار", "ليس", "زال", "مازال", "ما زال",
    "برح", "ما برح", "انفك", "ما انفك", "فتئ", "ما فتئ", "دام", "ما دام",
    "كاد", "أوشك", "اوشك", "عسى", "شرع", "طفق", "بدأ",
}

INNA_LEMMAS: Set[str] = {
    "إن", "ان", "أن", "إِنَّ", "أَنَّ", "كأن", "كَأَنَّ",
    "لكن", "لَكِنَّ", "ليت", "لَيْتَ", "لعل", "لَعَلَّ", "لا",
}

ROLE_LABELS = [
    "فعل",
    "فاعل",
    "نائب فاعل",
    "مفعول به",
    "مبتدأ",
    "خبر",
    "مجرور بحرف",
    "مضاف إليه",
    "نعت",
    "معطوف",
    "أداة",
    "other",
]

LINK_CLASSES = [
    "جر",
    "إضافة",
    "نعت",
    "فعل→فاعل",
    "فعل→مفعول",
    "مبتدأ→خبر",
    "عطف",
    "ناسخ",
]


def extract_token_roles(sent: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """
    Assign an Arabic syntactic role label to each token in a UD sentence.
    
    Roles:
      - فعل: UPOS VERB
      - فاعل: nsubj whose head is a VERB
      - نائب فاعل: nsubj:pass whose head is a VERB
      - مفعول به: obj / iobj
      - مبتدأ: nsubj / nsubj:pass whose head is not a VERB
      - خبر: non-verb root, or non-verb head of a clause that has an nsubj
      - مجرور بحرف: nominal with a case child that is an ADP
      - مضاف إليه: nmod with Case=Gen and no ADP child
      - نعت: amod
      - معطوف: conj (records joined_to role)
      - أداة: ADP, CCONJ, SCONJ, PART, DET
      - other: everything else
    """
    tokens = {t["id"]: t for t in sent["tokens"]}
    children_map: Dict[int, List[Dict[str, Any]]] = {}
    for t in sent["tokens"]:
        children_map.setdefault(t["head"], []).append(t)

    roles: Dict[int, Dict[str, Any]] = {}

    for t in sent["tokens"]:
        tid = t["id"]
        upos = t["upos"]
        deprel = t["deprel"]
        feats = t["feats"]
        head = tokens.get(t["head"])
        children = children_map.get(tid, [])

        role = "other"
        joined_to_id = None
        joined_to_role = None

        if upos in ("ADP", "CCONJ", "SCONJ", "PART", "DET"):
            role = "أداة"
        elif upos == "VERB":
            role = "فعل"
        elif deprel == "conj":
            role = "معطوف"
            joined_to_id = t["head"]
        else:
            head_is_verb = (head is not None and head["upos"] == "VERB")
            if deprel == "nsubj":
                role = "فاعل" if head_is_verb else "مبتدأ"
            elif deprel == "nsubj:pass":
                role = "نائب فاعل" if head_is_verb else "مبتدأ"
            elif deprel in ("obj", "iobj"):
                role = "مفعول به"
            elif deprel == "amod":
                role = "نعت"
            else:
                has_adp_case = any(c["deprel"] == "case" and c["upos"] == "ADP" for c in children)
                if has_adp_case:
                    role = "مجرور بحرف"
                elif deprel in ("nmod", "nmod:poss") and feats.get("Case") == "Gen" and not has_adp_case:
                    role = "مضاف إليه"
                else:
                    has_nsubj_child = any(c["deprel"] in ("nsubj", "nsubj:pass") for c in children)
                    if upos != "VERB" and (deprel == "root" or has_nsubj_child):
                        role = "خبر"
                    else:
                        role = "other"

        roles[tid] = {
            "token_id": tid,
            "form": t["form"],
            "lemma": t["lemma"],
            "upos": upos,
            "deprel": deprel,
            "role": role,
            "joined_to_id": joined_to_id,
            "joined_to_role": joined_to_role,
        }

    # Resolve joined_to_role for معطوف
    for tid, r_dict in roles.items():
        if r_dict["role"] == "معطوف" and r_dict["joined_to_id"] in roles:
            target_id = r_dict["joined_to_id"]
            seen = {tid}
            while target_id in roles and roles[target_id]["role"] == "معطوف" and target_id not in seen:
                seen.add(target_id)
                target_id = roles[target_id]["joined_to_id"]
            r_dict["joined_to_role"] = roles.get(target_id, {}).get("role", "other")

    return roles


def get_token_to_surface_mapping(sent: Dict[str, Any]) -> Dict[int, int]:
    """
    Map each syntactic token ID (1-based) to its surface word index (0-based).
    Multiword tokens map their constituent tokens to the same surface index.
    """
    align = get_surface_tokens_alignment(sent)
    tok_to_surf = {}
    for surf_idx, (surf_form, tok_ids) in enumerate(align):
        for tid in tok_ids:
            tok_to_surf[tid] = surf_idx
    return tok_to_surf


def get_subtree(tok_id: int, children_map: Dict[int, List[int]]) -> Set[int]:
    """Recursively collect token IDs of subtree rooted at tok_id."""
    res = {tok_id}
    for c in children_map.get(tok_id, []):
        res |= get_subtree(c, children_map)
    return res


def get_gold_clause_starts(sent: Dict[str, Any]) -> List[int]:
    """
    Compute gold clause starts from UD dependency tree:
    The leftmost word of the subtree of every clause head.

    Clause heads include:
      - Main clause predicate (root, or the parataxis main predicate governed by an initial CCONJ/PUNCT/PART root)
      - Subordinate and embedded clause predicates: conj, parataxis, advcl (including advcl:pred),
        ccomp, acl (including acl:relcl), csubj, xcomp
      - Clausal complements annotated as obj/obl having an explicit `mark` child (أن / ان / إن / ما)
    
    If the clause head has a preceding coordinating connector (و / ف / ثم / أو / بل / لكن / أم)
    attached to it or immediately introducing it, the clause start begins at that connector.
    """
    tokens = {t["id"]: t for t in sent["tokens"]}
    children_map: Dict[int, List[int]] = {}
    for t in sent["tokens"]:
        children_map.setdefault(t["head"], []).append(t["id"])

    root_toks = [t["id"] for t in sent["tokens"] if t["deprel"] == "root"]
    cconj_roots = [r for r in root_toks if tokens[r]["upos"] in ("CCONJ", "PUNCT", "PART")]

    clause_heads = []
    main_pred_of_cconj_root = None
    if cconj_roots:
        r0 = cconj_roots[0]
        for c in children_map.get(r0, []):
            c_tok = tokens[c]
            c_base_dep = c_tok["deprel"].split(":")[0]
            if c_base_dep == "parataxis":
                c_has_subj = any(tokens[gc]["deprel"].split(":")[0] in ("nsubj", "nsubj:pass") for gc in children_map.get(c, []))
                if c_tok["upos"] == "VERB" or c_has_subj:
                    main_pred_of_cconj_root = c
                    break

    for t in sent["tokens"]:
        tid = t["id"]
        is_pred = False
        if t["upos"] == "VERB":
            is_pred = True
        elif t["upos"] in ("NOUN", "PROPN", "ADJ", "PRON", "NUM", "X"):
            c_deps = [tokens[c]["deprel"].split(":")[0] for c in children_map.get(tid, [])]
            if any(d in ("nsubj", "nsubj:pass") for d in c_deps):
                is_pred = True
        elif t["deprel"].split(":")[0] in ("obj", "obl"):
            mark_children = [
                tokens[c] for c in children_map.get(tid, [])
                if tokens[c]["deprel"].split(":")[0] == "mark" and tokens[c]["form"] in ("أن", "ان", "إن", "ما")
            ]
            if mark_children:
                is_pred = True

        if is_pred:
            base_dep = t["deprel"].split(":")[0]
            if base_dep in ("root", "conj", "parataxis", "advcl", "ccomp", "acl", "csubj", "xcomp", "obj", "obl"):
                if tid == main_pred_of_cconj_root:
                    continue
                clause_heads.append(tid)

    # Ensure root token is included if not a cconj root
    for r in root_toks:
        if r not in cconj_roots and r not in clause_heads:
            clause_heads.append(r)

    starts = {1}
    for h in clause_heads:
        sub = get_subtree(h, children_map)
        m = min(sub)
        # If m - 1 is a connector (و, ف, ثم, أو, بل, لكن, أم, أن, ان) preceding this clause, include it
        if m > 1 and tokens.get(m - 1, {}).get("upos") in ("CCONJ", "SCONJ") and tokens.get(m - 1, {}).get("form") in ("و", "ف", "ثم", "أو", "بل", "لكن", "أم", "أن", "ان"):
            m = m - 1
        if m > 1:
            starts.add(m)

    return sorted(starts)


def get_clause_id(tok_id: int, clause_starts: List[int]) -> int:
    """Find 0-based clause index containing tok_id based on sorted clause starts."""
    for i in range(len(clause_starts) - 1, -1, -1):
        if tok_id >= clause_starts[i]:
            return i
    return 0


def get_task09_segments(sent: Dict[str, Any], segmenter: StructureSegmenter) -> List[Tuple[int, int]]:
    """
    Run Task 09 segmenter on UD sentence with gold morphological features.
    Returns list of (start_token_id, end_token_id) spans (1-based, inclusive).
    """
    words_data = []
    for t in sent["tokens"]:
        form = t["form"]
        upos = t["upos"]
        feats = t["feats"]
        pos = UPOS_MAP.get(upos, "unk")
        stt = "def" if feats.get("Definite") == "Def" else ("cons" if feats.get("Definite") == "Cons" else ("indef" if feats.get("Definite") == "Ind" else "na"))
        gen = "m" if feats.get("Gender") == "Masc" else ("f" if feats.get("Gender") == "Fem" else "na")
        num = "s" if feats.get("Number") == "Sing" else ("d" if feats.get("Number") == "Dual" else ("p" if feats.get("Number") == "Plur" else "na"))
        prc0 = "Al_det" if feats.get("Definite") == "Def" and (form.startswith("ال") or form.startswith("لل")) else "0"
        words_data.append({
            "surface": form,
            "analyses": [{
                "pos": pos,
                "prc0": prc0,
                "prc1": "0",
                "prc2": "0",
                "prc3": "0",
                "enc0": "0",
                "stt": stt,
                "gen": gen,
                "num": num,
                "diptote": False,
                "lex": t["lemma"],
                "score": 1.0,
            }],
        })

    res = segmenter.segment_sentence(words_data)
    # segment spans are 0-indexed word indices; convert to 1-based token IDs
    spans = []
    for seg in res.get("segments", []):
        s_idx, e_idx = seg["span"]
        spans.append((s_idx + 1, e_idx + 1))
    return spans


def extract_ud_links(
    sent: Dict[str, Any],
    segmenter: Optional[StructureSegmenter] = None,
) -> List[Dict[str, Any]]:
    """
    Extract all dependency links matching the 8 link classes in Task 10:
      1. جر: ADP -> its noun
      2. إضافة: head noun -> annexed genitive noun
      3. نعت: qualified noun -> adjective
      4. فعل→فاعل: verb -> subject (nsubj / nsubj:pass)
      5. فعل→مفعول: verb -> object (obj / iobj)
      6. مبتدأ→خبر: non-verb predicate <-> subject
      7. عطف: first conjunct -> second conjunct (conj)
      8. ناسخ: inna / kana and sisters -> their ism and khabar
      
    Computes:
      - surface word distance (|surf_idx1 - surf_idx2|)
      - same Task 09 segment (bool)
      - same clause (bool)
    """
    tokens = {t["id"]: t for t in sent["tokens"]}
    tok_to_surf = get_token_to_surface_mapping(sent)
    clause_starts = get_gold_clause_starts(sent)

    seg_spans = []
    if segmenter is not None:
        seg_spans = get_task09_segments(sent, segmenter)

    def in_same_segment(id1: int, id2: int) -> bool:
        for s, e in seg_spans:
            if s <= id1 <= e and s <= id2 <= e:
                return True
        return False

    def in_same_clause(id1: int, id2: int) -> bool:
        return get_clause_id(id1, clause_starts) == get_clause_id(id2, clause_starts)

    def build_link(link_cls: str, gov_id: int, dep_id: int, role_gov: str, role_dep: str) -> Dict[str, Any]:
        s1 = tok_to_surf.get(gov_id, 0)
        s2 = tok_to_surf.get(dep_id, 0)
        surf_dist = abs(s1 - s2)
        return {
            "link_class": link_cls,
            "gov_id": gov_id,
            "dep_id": dep_id,
            "gov_form": tokens[gov_id]["form"] if gov_id in tokens else "",
            "dep_form": tokens[dep_id]["form"] if dep_id in tokens else "",
            "role_gov": role_gov,
            "role_dep": role_dep,
            "surface_dist": surf_dist,
            "within_2": surf_dist <= 1,
            "within_3": surf_dist <= 2,
            "within_4": surf_dist <= 3,
            "within_5": surf_dist <= 4,
            "same_segment": in_same_segment(gov_id, dep_id),
            "same_clause": in_same_clause(gov_id, dep_id),
            "same_sentence": True,
        }

    links: List[Dict[str, Any]] = []

    # 1. جر (ADP -> its noun)
    for t in sent["tokens"]:
        if t["deprel"] == "case" and t["upos"] == "ADP" and t["head"] in tokens:
            links.append(build_link("جر", t["id"], t["head"], "أداة_جر", "مجرور"))

    # 2. إضافة (head noun -> annexed noun)
    for t in sent["tokens"]:
        if t["deprel"] in ("nmod", "nmod:poss") and t["feats"].get("Case") == "Gen":
            children = [c for c in sent["tokens"] if c["head"] == t["id"]]
            has_adp = any(c["deprel"] == "case" and c["upos"] == "ADP" for c in children)
            if not has_adp and t["head"] in tokens:
                links.append(build_link("إضافة", t["head"], t["id"], "مضاف", "مضاف_إليه"))

    # 3. نعت (noun -> adjective)
    for t in sent["tokens"]:
        if t["deprel"] == "amod" and t["head"] in tokens:
            links.append(build_link("نعت", t["head"], t["id"], "منعوت", "نعت"))

    # 4. فعل→فاعل
    for t in sent["tokens"]:
        if t["deprel"] in ("nsubj", "nsubj:pass"):
            head = tokens.get(t["head"])
            if head and head["upos"] == "VERB":
                dep_role = "نائب_فاعل" if t["deprel"] == "nsubj:pass" else "فاعل"
                links.append(build_link("فعل→فاعل", head["id"], t["id"], "فعل", dep_role))

    # 5. فعل→مفعول
    for t in sent["tokens"]:
        if t["deprel"] in ("obj", "iobj"):
            head = tokens.get(t["head"])
            if head and head["upos"] == "VERB":
                links.append(build_link("فعل→مفعول", head["id"], t["id"], "فعل", "مفعول_به"))

    # 6. مبتدأ→خبر
    for t in sent["tokens"]:
        if t["deprel"] in ("nsubj", "nsubj:pass"):
            head = tokens.get(t["head"])
            if head and head["upos"] != "VERB":
                links.append(build_link("مبتدأ→خبر", t["id"], head["id"], "مبتدأ", "خبر"))

    # 7. عطف
    for t in sent["tokens"]:
        if t["deprel"] == "conj" and t["head"] in tokens:
            links.append(build_link("عطف", t["head"], t["id"], "معطوف_عليه", "معطوف"))

    # 8. ناسخ (إنّ/كان and sisters -> their اسم and خبر)
    # Verbal Nawasikh (كان وأخواتها)
    for t in sent["tokens"]:
        lem = strip_diacritics(t["lemma"])
        if lem in KANA_LEMMAS:
            if t["upos"] in ("VERB", "AUX"):
                children = [c for c in sent["tokens"] if c["head"] == t["id"]]
                for c in children:
                    if c["deprel"] in ("nsubj", "nsubj:pass"):
                        links.append(build_link("ناسخ", t["id"], c["id"], "ناسخ_كان", "اسم_كان"))
                    elif c["deprel"] in ("advcl:pred", "xcomp", "ccomp"):
                        links.append(build_link("ناسخ", t["id"], c["id"], "ناسخ_كان", "خبر_كان"))
            if t["deprel"] == "cop" and t["head"] in tokens:
                khabar = tokens[t["head"]]
                links.append(build_link("ناسخ", t["id"], khabar["id"], "ناسخ_كان", "خبر_كان"))
                for c in sent["tokens"]:
                    if c["head"] == khabar["id"] and c["deprel"] in ("nsubj", "nsubj:pass"):
                        links.append(build_link("ناسخ", t["id"], c["id"], "ناسخ_كان", "اسم_كان"))

        elif lem in INNA_LEMMAS and t["upos"] in ("PART", "SCONJ", "CCONJ"):
            khabar = tokens.get(t["head"])
            if khabar:
                links.append(build_link("ناسخ", t["id"], khabar["id"], "ناسخ_إن", "خبر_إن"))
                for c in sent["tokens"]:
                    if c["head"] == khabar["id"] and c["deprel"] in ("nsubj", "nsubj:pass"):
                        links.append(build_link("ناسخ", t["id"], c["id"], "ناسخ_إن", "اسم_إن"))

    return links
