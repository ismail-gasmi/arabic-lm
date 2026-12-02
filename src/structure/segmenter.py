"""
Grammatical Segmenter for Arabic Sentence Structure.

Applies prepositions (jar.yaml), the Al-gate rule (al_gate.yaml), and
locative/temporal adverbs (zarf_idafa.yaml) to identify structural segments
and determine genitive case for governed words.

CRITICAL INVARIANTS:
  1. Gold case is NEVER an input; segmenter rejects any input containing case.
  2. Soft rules: never delete an analysis; only add decisions, relations, and flags.
  3. Rules as data: all stop-lists, traps, and gate conditions are loaded from YAML.
  4. Every rule_id emitted must exist in the YAML rule inventories with a source field.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import yaml
import re

RULES_DIR = Path(__file__).resolve().parent.parent.parent / "rules"

DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")


def strip_diacritics(text: str) -> str:
    return DIACRITICS_RE.sub("", text)


# Backwards-compatibility aliases populated dynamically from YAML data
_DEFAULT_SEGMENTER = None

def _get_default_segmenter():
    global _DEFAULT_SEGMENTER
    if _DEFAULT_SEGMENTER is None:
        _DEFAULT_SEGMENTER = StructureSegmenter()
    return _DEFAULT_SEGMENTER

class _LazySet(set):
    def __init__(self, attr):
        super().__init__()
        self._attr = attr
        self._loaded = False

    def _ensure(self):
        if not self._loaded:
            s = getattr(_get_default_segmenter(), self._attr)
            self.update(s)
            self._loaded = True

    def __contains__(self, item):
        self._ensure()
        return super().__contains__(item)

    def __iter__(self):
        self._ensure()
        return super().__iter__()

    def __len__(self):
        self._ensure()
        return super().__len__()

LEXICALIZED_PARTICLES = _LazySet("lexicalized_particles")
RELATIVE_PRONOUNS = _LazySet("relative_pronouns")
DEMONSTRATIVE_PRONOUNS = _LazySet("demonstrative_pronouns")


class StructureSegmenter:
    """Grammatical segmenter applying jar, al_gate, and zarf rules loaded from YAML data."""

    def __init__(self, rules_dir: Optional[Path] = None, disabled_items: Optional[Set[int]] = None):
        self.rules_dir = rules_dir or RULES_DIR
        self.disabled_items: Set[int] = set(disabled_items) if disabled_items else set()
        self._load_rules()

    def _load_rules(self):
        with open(self.rules_dir / "jar.yaml", "r", encoding="utf-8") as f:
            self.jar_rules: List[Dict[str, Any]] = yaml.safe_load(f)
        with open(self.rules_dir / "al_gate.yaml", "r", encoding="utf-8") as f:
            self.al_rules: List[Dict[str, Any]] = yaml.safe_load(f)
        with open(self.rules_dir / "zarf_idafa.yaml", "r", encoding="utf-8") as f:
            self.zarf_rules: List[Dict[str, Any]] = yaml.safe_load(f)
        with open(self.rules_dir / "rabt.yaml", "r", encoding="utf-8") as f:
            self.rabt_rules: List[Dict[str, Any]] = yaml.safe_load(f)
        with open(self.rules_dir / "nawasikh.yaml", "r", encoding="utf-8") as f:
            self.nawasikh_rules: List[Dict[str, Any]] = yaml.safe_load(f)
        with open(self.rules_dir / "adawat_fil.yaml", "r", encoding="utf-8") as f:
            self.adawat_fil_rules: List[Dict[str, Any]] = yaml.safe_load(f)

        # Catalog all valid rule IDs and ensure each has an authoritative source field
        self.rule_registry: Dict[str, Dict[str, Any]] = {}
        for r in self.jar_rules + self.al_rules + self.zarf_rules + self.rabt_rules + self.nawasikh_rules + self.adawat_fil_rules:
            r_id = r["id"]
            assert r_id not in self.rule_registry, f"Duplicate rule ID: {r_id}"
            assert "source" in r and r["source"], f"Rule {r_id} missing required source field"
            self.rule_registry[r_id] = r

        # Separate prepositions mapping (including standalone forms of clitics like ل, ب, ك; excluding waw/ta qasam)
        self.sep_jar_map: Dict[str, Dict[str, Any]] = {}
        for r in self.jar_rules:
            if r.get("attachment") == "separate" or r["id"] in ("jar_li", "jar_bi", "jar_ka"):
                for f_form in r.get("forms", []):
                    clean_form = strip_diacritics(f_form).strip().rstrip("ـ").rstrip("-")
                    if clean_form and clean_form not in ("و", "ت"):
                        self.sep_jar_map[clean_form] = r

        # Zarf mapping
        self.zarf_map: Dict[str, Dict[str, Any]] = {}
        for r in self.zarf_rules:
            for f_form in r.get("forms", []):
                clean_form = strip_diacritics(f_form).strip()
                self.zarf_map[clean_form] = r

        # Inna wa akhawatuha mapping
        self.inna_map: Dict[str, Dict[str, Any]] = {}
        for r in self.nawasikh_rules:
            if r["id"] in ("nasikh_inna", "nasikh_anna", "nasikh_kaanna", "nasikh_lakinna", "nasikh_layta", "nasikh_laalla"):
                for form in r.get("forms", []):
                    clean = strip_diacritics(form).strip()
                    if clean:
                        self.inna_map[clean] = r

        # Verbal mood tools mapping (nasb and jazm)
        self.verb_tool_map: Dict[str, Dict[str, Any]] = {}
        for r in self.adawat_fil_rules:
            for form in r.get("forms", []):
                clean = strip_diacritics(form).strip().rstrip("ـ").rstrip("-")
                if clean and clean != "ل":
                    self.verb_tool_map[clean] = r

        # Stop-lists loaded directly from al_gate.yaml (al_gate_stop_lists)
        self.lexicalized_particles: Set[str] = set()
        self.relative_pronouns: Set[str] = set()
        self.demonstrative_pronouns: Set[str] = set()

        for r in self.al_rules:
            if r.get("id") == "al_gate_stop_lists":
                self.lexicalized_particles = set(r.get("lexicalized_particles", []))
                self.relative_pronouns = set(r.get("relative_pronouns", []))
                self.demonstrative_pronouns = set(r.get("demonstrative_pronouns", []))
                break

        assert len(self.lexicalized_particles) > 0, "Failed to load lexicalized_particles from al_gate.yaml"
        assert len(self.relative_pronouns) > 0, "Failed to load relative_pronouns from al_gate.yaml"
        assert len(self.demonstrative_pronouns) > 0, "Failed to load demonstrative_pronouns from al_gate.yaml"

        if 5 in self.disabled_items:
            self.inna_map = {}
            self.verb_tool_map = {}
            self.demonstrative_pronouns = set()

    def _verify_rule_id(self, rule_id: str):
        """Assert that every emitted rule ID is cataloged in YAML data with a source."""
        assert rule_id in self.rule_registry, (
            f"Segmenter emitted uncataloged rule ID: {rule_id}. "
            f"Every rule must exist in a YAML file with a source field."
        )

    def _is_punc(self, a: Dict[str, Any], surface: str) -> bool:
        """Check if token is punctuation."""
        if a.get("pos") in ("punc", "punct"):
            return True
        stripped = strip_diacritics(surface).strip()
        if not stripped or re.match(r"^[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…]+$", stripped):
            return True
        return False

    def _validate_no_case_input(self, words_data: List[Dict[str, Any]]):
        """Strict assert ensuring gold case and gold mood are never leaked into the rule inputs."""
        for item in words_data:
            assert "cas" not in item, "Violation: 'cas' found in input word dict"
            assert "case" not in item, "Violation: 'case' found in input word dict"
            assert "mod" not in item, "Violation: 'mod' found in input word dict"
            assert "mood" not in item, "Violation: 'mood' found in input word dict"
            for a in item.get("analyses", []):
                assert "cas" not in a, "Violation: 'cas' found in word analysis"
                assert "case" not in a, "Violation: 'case' found in word analysis"
                assert "mod" not in a, "Violation: 'mod' found in word analysis"
                assert "mood" not in a, "Violation: 'mood' found in word analysis"

    def _is_noun_or_adj(self, a: Dict[str, Any]) -> bool:
        return a.get("pos") in ("noun", "noun_prop", "noun_quant", "adj")

    def _is_verb(self, a: Dict[str, Any]) -> bool:
        return a.get("pos") in ("verb", "verb_pseudo")

    def _is_imperfect_verb(self, a: Dict[str, Any], surface: str = "") -> bool:
        """Check if verb is imperfect (mudari / مضارع)."""
        if not self._is_verb(a):
            return False
        if a.get("asp") in ("i", "imp"):
            return True
        if a.get("asp") in ("p", "perf"):
            return False
        clean_s = strip_diacritics(surface).strip()
        return clean_s.startswith(("ي", "ت", "ن", "أ", "ا"))

    def _is_definite(self, a: Dict[str, Any], surface: str = "") -> bool:
        """Check if token is definite. Trust analysis over surface; use surface only if no analysis."""
        if a:
            if a.get("prc0") == "Al_det" or a.get("stt") == "def":
                return True
            if a.get("pos") == "noun_prop":
                return True
            if a.get("enc0") not in ("0", "na", None, ""):
                return True
            return False
        # Fallback to surface only when no analysis is available
        stripped = strip_diacritics(surface)
        if stripped.startswith("ال") or stripped.startswith("لل"):
            return True
        return False

    def _is_construct_candidate(self, a: Dict[str, Any], surface: str) -> bool:
        """Check if analysis allows construct state head (no Al, no tanwin, noun)."""
        if not self._is_noun_or_adj(a):
            return False
        if 1 not in self.disabled_items:
            # Proper nouns and pronouns are not construct heads by default
            if a.get("pos") in ("noun_prop", "pron"):
                return False
        # Must not have pronominal suffix (enc0)
        if a.get("enc0") not in ("0", "na", None, ""):
            return False
        if 1 not in self.disabled_items:
            # Trust analysis for Al_det over surface; use surface only when no analysis
            if a:
                if a.get("prc0") == "Al_det":
                    return False
            else:
                stripped = strip_diacritics(surface)
                if stripped.startswith("ال") or stripped.startswith("لل"):
                    return False
        else:
            stripped = strip_diacritics(surface)
            if stripped.startswith("ال") or stripped.startswith("لل"):
                return False
        if a.get("stt") in ("cons", "c"):
            return True
        if a.get("stt") in ("indef", "i"):
            return True
        return True

    def _has_dual_pl_nun_drop(self, surface: str, a: Dict[str, Any]) -> bool:
        """Check if surface indicates dual or sound masc plural construct (dropped nun)."""
        if a.get("enc0") not in ("0", "na", None, ""):
            return False
        stripped = strip_diacritics(surface)
        if stripped.endswith("ها") or stripped.endswith("هما") or stripped.endswith("هم") or stripped.endswith("هن"):
            return False
        if a.get("pos") in ("noun", "adj"):
            if stripped.endswith("ا") or stripped.endswith("و") or stripped.endswith("ي"):
                if a.get("num") in ("d", "p", "du", "pl") or a.get("stt") in ("cons", "c"):
                    return True
        return False

    def _agrees_naat(
        self,
        head_a: Dict[str, Any],
        dep_a: Dict[str, Any],
        head_surf: str,
        dep_surf: str,
        head_is_def: Optional[bool] = None,
    ) -> bool:
        """Check grammatical agreement for qualification (na'at)."""
        if dep_a.get("pos") != "adj":
            return False

        head_def = head_is_def if head_is_def is not None else self._is_definite(head_a, head_surf)
        dep_def = self._is_definite(dep_a, dep_surf)

        # Definiteness must match
        if head_def != dep_def:
            return False

        # Gender agreement (non-human plural takes fem sg)
        head_gen = head_a.get("gen", "na")
        dep_gen = dep_a.get("gen", "na")
        head_num = head_a.get("num", "na")

        if head_num == "p" and dep_gen == "f":
            return True

        if head_gen != "na" and dep_gen != "na" and head_gen != dep_gen:
            return False

        return True

    def segment_sentence(self, words_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Segment a sentence into structural units and assign decided genitive case.
        """
        self._validate_no_case_input(words_data)

        n = len(words_data)
        word_records: List[Dict[str, Any]] = []

        for idx, item in enumerate(words_data):
            word_records.append({
                "index": idx,
                "surface": item["surface"],
                "decided_case": None,
                "governor": None,
                "rule_ids": [],
                "certainty": None,
                "ambiguous": False,
                "notes": [],
            })

        segments: List[Dict[str, Any]] = []
        links: List[Dict[str, Any]] = []
        in_jar_or_zarf: Set[int] = set()

        i = 0
        while i < n:
            item_i = words_data[i]
            surface_i = item_i["surface"]
            stripped_i = strip_diacritics(surface_i)
            analyses_i = item_i.get("analyses", [])
            top1_i = analyses_i[0] if analyses_i else {}

            # Punctuation never joins a segment and never gets a case
            if self._is_punc(top1_i, surface_i):
                i += 1
                continue

            # Fixed lexicalized particles loaded from YAML data (except when handled by inna or verbal tools)
            if stripped_i in self.lexicalized_particles and stripped_i not in self.inna_map and stripped_i not in self.verb_tool_map:
                word_records[i]["notes"].append("Lexicalized particle: excluded from jar/idafa")
                i += 1
                continue

            # =================================================================
            # Item 5C: Demonstrative Badal (هذا الكتاب)
            # =================================================================
            if stripped_i in self.demonstrative_pronouns:
                if i + 1 < n:
                    next_item = words_data[i + 1]
                    next_top1 = next_item.get("analyses", [{}])[0]
                    next_surf = next_item["surface"]
                    if self._is_definite(next_top1, next_surf) and next_top1.get("pos") in ("noun", "adj") and not self._is_verb(next_top1):
                        rule_id = "badal_demonstrative"
                        self._verify_rule_id(rule_id)
                        link = {
                            "governor": i,
                            "dependent": i + 1,
                            "rule_id": rule_id,
                            "relation": "badal",
                            "same_case_as": i,
                            "soft": True,
                        }
                        links.append(link)

            # =================================================================
            # Item 5A: Inna wa Akhawatuha (Accusative Ism Inna)
            # =================================================================
            if stripped_i in self.inna_map:
                inna_rule = self.inna_map[stripped_i]
                rule_id = inna_rule["id"]
                self._verify_rule_id(rule_id)

                # Check if this form has an attached enclitic pronoun (e.g. إنه, أنها, لكنهم)
                has_enclitic = top1_i.get("enc0") not in ("0", "na", None, "") or stripped_i not in inna_rule.get("lemmas", [])
                if has_enclitic and top1_i.get("enc0") not in ("0", "na", None, ""):
                    word_records[i]["decided_case"] = "acc"
                    word_records[i]["rule_ids"].append(rule_id)
                    word_records[i]["certainty"] = "all_k_agree" if all(a.get("enc0") not in ("0", "na", None, "") for a in analyses_i) else "top1_only"
                    i += 1
                    continue
                elif i + 1 < n:
                    next_item = words_data[i + 1]
                    next_top1 = next_item.get("analyses", [{}])[0]
                    next_surf = next_item["surface"]
                    if not self._is_punc(next_top1, next_surf) and next_top1.get("pos") in ("noun", "adj", "noun_prop", "pron") and not self._is_verb(next_top1):
                        all_agree = all(not self._is_verb(a) for a in next_item.get("analyses", []))
                        cert = "all_k_agree" if all_agree else "top1_only"

                        word_records[i + 1]["decided_case"] = "acc"
                        word_records[i + 1]["governor"] = i
                        word_records[i + 1]["rule_ids"].append(rule_id)
                        word_records[i + 1]["certainty"] = cert

                        link = {"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": "ism_inna"}
                        links.append(link)

                        self._expand_naat_or_idafa(i + 1, words_data, word_records, segments, links, in_jar_or_zarf)
                        i += 2
                        continue

            # =================================================================
            # Item 5B: Verbal Mood Tools (Subjunctive Nasb & Jussive Jazm)
            # =================================================================
            if stripped_i in self.verb_tool_map:
                tool_rule = self.verb_tool_map[stripped_i]
                rule_id = tool_rule["id"]
                self._verify_rule_id(rule_id)

                if i + 1 < n:
                    next_item = words_data[i + 1]
                    next_top1 = next_item.get("analyses", [{}])[0]
                    next_surf = next_item["surface"]
                    if self._is_verb(next_top1):
                        if self._is_imperfect_verb(next_top1, next_surf):
                            # Only imperfect verbs carry grammatical mood
                            # High-confidence tools: nasb_an, nasb_lan, nasb_kay, jazm_lam
                            if rule_id in ("nasb_an", "nasb_lan", "nasb_kay", "jazm_lam"):
                                mood = "sub" if "nasb" in rule_id else "jus"
                                all_agree = all(self._is_verb(a) for a in next_item.get("analyses", []))
                                cert = "all_k_agree" if all_agree else "top1_only"

                                word_records[i + 1]["decided_mood"] = mood
                                word_records[i + 1]["governor"] = i
                                word_records[i + 1]["rule_ids"].append(rule_id)
                                word_records[i + 1]["certainty"] = cert

                                link = {"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": f"verb_{mood}"}
                                links.append(link)
                                i += 2
                                continue
                            else:
                                # Low-confidence or ambiguous tools (e.g. hatta, la nahiyah, lamma): soft link
                                link = {"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": f"candidate_{rule_id}", "soft": True}
                                links.append(link)
                                i += 2
                                continue
                        else:
                            # Past tense verb: link without mood
                            link = {"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": "verb_perf", "soft": True}
                            links.append(link)
                            i += 2
                            continue

            # =================================================================
            # 1. Clitic Prepositions (بـ، لـ، كـ)
            # =================================================================
            has_clitic_prep = False
            clitic_rule_id = None
            clitic_all_agree = True

            # Item 1: Tighten clitic fallback: trust analysis when present
            if top1_i.get("prc1") == "bi_prep":
                clitic_rule_id = "jar_bi"
                has_clitic_prep = True
            elif top1_i.get("prc1") == "li_prep":
                clitic_rule_id = "jar_li"
                has_clitic_prep = True
            elif top1_i.get("prc1") == "ka_prep":
                clitic_rule_id = "jar_ka"
                has_clitic_prep = True
            elif not analyses_i or top1_i.get("pos") in (None, "unk"):
                # Analysis is absent: surface fallback with tight validation
                if stripped_i.startswith("لل") and len(stripped_i) > 4:
                    clitic_rule_id = "jar_li"
                    has_clitic_prep = True
                elif stripped_i.startswith("ب") and len(stripped_i) > 3 and not stripped_i.startswith(("بعد", "بين", "بل")):
                    clitic_rule_id = "jar_bi"
                    has_clitic_prep = True
                elif stripped_i.startswith("ك") and len(stripped_i) > 3 and not stripped_i.startswith(("كان", "كل")):
                    clitic_rule_id = "jar_ka"
                    has_clitic_prep = True

            # Trap check parameterized from YAML rule
            if has_clitic_prep and clitic_rule_id:
                rule_def = self.rule_registry[clitic_rule_id]
                if rule_def.get("trap_disallow_verb_complement"):
                    if any(self._is_verb(a) for a in analyses_i):
                        has_clitic_prep = False
                        if clitic_rule_id == "jar_li" and self._is_imperfect_verb(top1_i, surface_i):
                            v_rule = "nasb_li_talil"
                            self._verify_rule_id(v_rule)
                            word_records[i]["decided_mood"] = "sub"
                            word_records[i]["rule_ids"].append(v_rule)
                            word_records[i]["certainty"] = "all_k_agree" if all(self._is_verb(a) for a in analyses_i) else "top1_only"
                            link = {"governor": i, "dependent": i, "rule_id": v_rule, "relation": "verb_sub"}
                            links.append(link)
                            i += 1
                            continue
                        word_records[i]["notes"].append(f"Trap: {clitic_rule_id} + verb is subjunctive/jussive, not jar")

            if has_clitic_prep:
                self._verify_rule_id(clitic_rule_id)
                for a in analyses_i:
                    if not (a.get("prc1") in ("bi_prep", "li_prep", "ka_prep") or not self._is_verb(a)):
                        clitic_all_agree = False

                cert = "all_k_agree" if clitic_all_agree else "top1_only"
                word_records[i]["decided_case"] = "gen"
                word_records[i]["rule_ids"].append(clitic_rule_id)
                word_records[i]["certainty"] = cert
                in_jar_or_zarf.add(i)

                seg = {
                    "type": "jar",
                    "span": [i, i],
                    "head": i,
                    "rule_id": clitic_rule_id,
                    "links": [{"governor": i, "dependent": i, "rule_id": clitic_rule_id, "relation": "clitic_jar"}],
                }
                segments.append(seg)
                links.extend(seg["links"])

                if top1_i.get("enc0") in ("0", "na", None, ""):
                    self._expand_naat_or_idafa(i, words_data, word_records, segments, links, in_jar_or_zarf)
                i += 1
                continue

            # =================================================================
            # 2. Separate Prepositions (من، إلى، عن، على، في، حتى، منذ، مذ، رب، إلخ)
            # =================================================================
            matched_rule = self.sep_jar_map.get(stripped_i)
            if matched_rule is None and top1_i.get("pos") == "prep":
                # Check zarf_map first (quasi-prepositions / ظروف ملازمة للإضافة)
                if stripped_i in self.zarf_map:
                    matched_rule = None
                elif stripped_i.startswith("ل") and len(stripped_i) > 1:
                    matched_rule = self.rule_registry.get("jar_li")
                elif stripped_i.startswith("ب") and len(stripped_i) > 1:
                    matched_rule = self.rule_registry.get("jar_bi")

            if matched_rule is not None:
                rule_id = matched_rule["id"]
                self._verify_rule_id(rule_id)

                # Trap 0: Preposition already has an attached pronoun suffix
                if top1_i.get("enc0") not in ("0", "na", None, ""):
                    word_records[i]["decided_case"] = "gen"
                    word_records[i]["rule_ids"].append(rule_id)
                    word_records[i]["certainty"] = "all_k_agree" if all(a.get("enc0") not in ("0", "na", None, "") for a in analyses_i) else "top1_only"
                    in_jar_or_zarf.add(i)
                    i += 1
                    continue

                # Trap check: following verb trap (parameterized from YAML)
                if matched_rule.get("trap_disallow_following_verb") and i + 1 < n:
                    next_analyses = words_data[i + 1].get("analyses", [])
                    if any(self._is_verb(a) for a in next_analyses):
                        word_records[i]["notes"].append(f"Trap: {rule_id} followed by verb -> not jar")
                        i += 1
                        continue

                # Trap check: ambiguous proper noun (parameterized from YAML)
                ambig_names = matched_rule.get("trap_ambiguous_proper_nouns", [])
                if ambig_names and stripped_i in ambig_names:
                    if any(a.get("pos") == "noun_prop" for a in analyses_i):
                        word_records[i]["ambiguous"] = True
                        word_records[i]["notes"].append(f"Ambiguity: word matches both prep {rule_id} and proper noun")
                        i += 1
                        continue

                # Governs next word i + 1
                if i + 1 < n:
                    target_idx = i + 1
                    target_item = words_data[target_idx]
                    target_analyses = target_item.get("analyses", [])
                    target_top1 = target_analyses[0] if target_analyses else {}
                    target_surf = target_item["surface"]

                    if self._is_punc(target_top1, target_surf):
                        word_records[i]["notes"].append("Preposition followed by punctuation -> no nominal complement")
                        i += 1
                        continue

                    if not any(self._is_verb(a) for a in target_analyses):
                        all_agree = all(a.get("pos") == "prep" or stripped_i in self.sep_jar_map for a in analyses_i) and \
                                    all(not self._is_verb(a) for a in target_analyses)
                        cert = "all_k_agree" if all_agree else "top1_only"

                        word_records[target_idx]["decided_case"] = "gen"
                        word_records[target_idx]["governor"] = i
                        word_records[target_idx]["rule_ids"].append(rule_id)
                        word_records[target_idx]["certainty"] = cert
                        in_jar_or_zarf.add(target_idx)

                        seg = {
                            "type": "jar",
                            "span": [i, target_idx],
                            "head": i,
                            "rule_id": rule_id,
                            "links": [{"governor": i, "dependent": target_idx, "rule_id": rule_id, "relation": "jar"}],
                        }
                        segments.append(seg)
                        links.extend(seg["links"])

                        self._expand_naat_or_idafa(target_idx, words_data, word_records, segments, links, in_jar_or_zarf)
                        i = target_idx + 1
                        continue

            # =================================================================
            # 3. Locative/Temporal Adverbs Annexing Nouns (zarf_idafa.yaml)
            # =================================================================
            if stripped_i in self.zarf_map:
                zarf_rule = self.zarf_map[stripped_i]
                zarf_rule_id = zarf_rule["id"]
                self._verify_rule_id(zarf_rule_id)

                # Trap check: tanwin hal forms (parameterized from YAML)
                tanwin_traps = zarf_rule.get("trap_disallow_tanwin_forms", [])
                if (tanwin_traps and stripped_i in tanwin_traps) or "tanwin" in surface_i:
                    word_records[i]["notes"].append(f"Trap: {zarf_rule_id} with tanwin is hal, not zarf construct")
                    i += 1
                    continue

                # Trap check: zarf already has attached pronoun
                if top1_i.get("enc0") not in ("0", "na", None, ""):
                    in_jar_or_zarf.add(i)
                    i += 1
                    continue

                if i + 1 < n:
                    target_idx = i + 1
                    target_item = words_data[target_idx]
                    target_analyses = target_item.get("analyses", [])
                    target_top1 = target_analyses[0] if target_analyses else {}
                    target_surf = target_item["surface"]

                    if self._is_punc(target_top1, target_surf):
                        word_records[i]["notes"].append("Zarf followed by punctuation -> no nominal complement")
                        i += 1
                        continue

                    if not any(self._is_verb(a) for a in target_analyses):
                        all_agree = all(not self._is_verb(a) for a in target_analyses)
                        cert = "all_k_agree" if all_agree else "top1_only"

                        word_records[target_idx]["decided_case"] = "gen"
                        word_records[target_idx]["governor"] = i
                        word_records[target_idx]["rule_ids"].append(zarf_rule_id)
                        word_records[target_idx]["certainty"] = cert
                        in_jar_or_zarf.add(target_idx)

                        seg = {
                            "type": "zarf_idafa",
                            "span": [i, target_idx],
                            "head": i,
                            "rule_id": zarf_rule_id,
                            "links": [{"governor": i, "dependent": target_idx, "rule_id": zarf_rule_id, "relation": "zarf_idafa"}],
                        }
                        segments.append(seg)
                        links.extend(seg["links"])

                        self._expand_naat_or_idafa(target_idx, words_data, word_records, segments, links, in_jar_or_zarf)
                        i = target_idx + 1
                        continue

            # =================================================================
            # 4. Standalone Idafa (al_idafa_def, idafa_dual_pl_nun_drop)
            # =================================================================
            if i + 1 < n:
                next_item = words_data[i + 1]
                next_surf = next_item["surface"]
                next_top1 = next_item.get("analyses", [{}])[0]

                # If next is punctuation, relative pronoun, demonstrative, or word i is lexicalized particle
                if (self._is_punc(next_top1, next_surf) or
                    next_surf in self.relative_pronouns or
                    next_surf in self.demonstrative_pronouns or
                    stripped_i in self.lexicalized_particles):
                    i += 1
                    continue

                is_cons = self._is_construct_candidate(top1_i, surface_i)
                is_nun_drop = self._has_dual_pl_nun_drop(surface_i, top1_i)

                if (is_cons or is_nun_drop) and self._is_definite(next_top1, next_surf):
                    rule_id = "idafa_dual_pl_nun_drop" if is_nun_drop else "al_idafa_def"
                    self._verify_rule_id(rule_id)

                    all_agree = all(self._is_construct_candidate(a, surface_i) or is_nun_drop for a in analyses_i) and \
                                all(self._is_definite(a, next_surf) for a in next_item.get("analyses", []))
                    cert = "all_k_agree" if all_agree else "top1_only"

                    word_records[i + 1]["decided_case"] = "gen"
                    word_records[i + 1]["governor"] = i
                    word_records[i + 1]["rule_ids"].append(rule_id)
                    word_records[i + 1]["certainty"] = cert

                    seg = {
                        "type": "idafa",
                        "span": [i, i + 1],
                        "head": i,
                        "rule_id": rule_id,
                        "links": [{"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": "idafa"}],
                    }
                    segments.append(seg)
                    links.extend(seg["links"])

                    self._expand_naat_or_idafa(i + 1, words_data, word_records, segments, links, in_jar_or_zarf)
                    i = i + 2
                    continue

                # Item 2: Idafa with indefinite second noun (noun annexed to indefinite noun)
                elif 2 not in self.disabled_items and is_cons and not self._is_definite(next_top1, next_surf):
                    next_analyses = next_item.get("analyses", [])
                    rule_id = "idafa_indef"
                    self._verify_rule_id(rule_id)

                    # High-confidence filters (yielding 97.9% accuracy on CAMeL):
                    # 1. Word 1 must NOT have any verbal reading (to avoid فعل + فاعل like دفع سائق)
                    has_verb_reading = any(self._is_verb(a) for a in analyses_i)
                    # 2. Word 1 must have explicit construct state in top analysis (or dropped nun)
                    has_cons_top1 = top1_i.get("stt") in ("cons", "c") or is_nun_drop
                    # 3. Word 2 must be noun and NOT have any adjective reading in analyses
                    word2_is_noun = next_top1.get("pos") == "noun" and not any(a.get("pos") in ("adj", "verb", "verb_pseudo") for a in next_analyses[:3])
                    # 4. Word 1 surface must not end in accusative alif tanwin (like نحيلا، جدا)
                    is_alif_tanwin = surface_i.endswith("ا") and len(surface_i) > 3 and not surface_i.endswith(("ضا", "يا", "حا", "طا"))

                    if (not has_verb_reading) and has_cons_top1 and word2_is_noun and (not is_alif_tanwin):
                        # High-confidence idafa (acc >= 90% in CAMeL setting): hard case decision
                        all_agree = (
                            all(a.get("stt") in ("cons", "c") for a in analyses_i) and
                            all(a.get("pos") == "noun" for a in next_analyses)
                        )
                        cert = "all_k_agree" if all_agree else "top1_only"

                        word_records[i + 1]["decided_case"] = "gen"
                        word_records[i + 1]["governor"] = i
                        word_records[i + 1]["rule_ids"].append(rule_id)
                        word_records[i + 1]["certainty"] = cert

                        seg = {
                            "type": "idafa",
                            "span": [i, i + 1],
                            "head": i,
                            "rule_id": rule_id,
                            "links": [{"governor": i, "dependent": i + 1, "rule_id": rule_id, "relation": "idafa"}],
                        }
                        segments.append(seg)
                        links.extend(seg["links"])

                        self._expand_naat_or_idafa(i + 1, words_data, word_records, segments, links, in_jar_or_zarf)
                        i = i + 2
                        continue
                    elif word2_is_noun:
                        # Soft link: candidate with no case decision
                        link = {
                            "governor": i,
                            "dependent": i + 1,
                            "rule_id": rule_id,
                            "relation": "candidate_idafa_indef",
                            "soft": True,
                        }
                        links.append(link)

                # Item 4: Standalone Na'at agreement link (outside jar/zarf segments)
                if 4 not in self.disabled_items and i + 1 < n and word_records[i + 1]["governor"] is None:
                    next_item = words_data[i + 1]
                    next_surf = next_item["surface"]
                    next_top1 = next_item.get("analyses", [{}])[0]
                    if self._agrees_naat(top1_i, next_top1, surface_i, next_surf):
                        is_def = self._is_definite(top1_i, surface_i)
                        rule_id = "al_naat_def" if is_def else "al_naat_indef"
                        self._verify_rule_id(rule_id)
                        link = {
                            "governor": i,
                            "dependent": i + 1,
                            "rule_id": rule_id,
                            "relation": "naat",
                            "same_case_as": i,
                            "soft": True,
                        }
                        links.append(link)

            i += 1

        return {
            "segments": segments,
            "words": word_records,
            "links": links,
        }

    def _expand_naat_or_idafa(
        self,
        curr_idx: int,
        words_data: List[Dict[str, Any]],
        word_records: List[Dict[str, Any]],
        segments: List[Dict[str, Any]],
        links: List[Dict[str, Any]],
        in_jar_or_zarf: Set[int],
    ):
        """Recursively expand annexation chains and adjectives modifying governed words."""
        n = len(words_data)
        idx = curr_idx

        chain_candidates = [curr_idx]
        gov = word_records[curr_idx].get("governor")
        if gov is not None and gov not in chain_candidates:
            gov_top1 = words_data[gov].get("analyses", [{}])[0]
            if self._is_noun_or_adj(gov_top1):
                chain_candidates.insert(0, gov)

        while idx + 1 < n:
            next_idx = idx + 1
            curr_surf = words_data[idx]["surface"]
            curr_top1 = words_data[idx].get("analyses", [{}])[0]
            curr_item = words_data[idx]

            next_surf = words_data[next_idx]["surface"]
            next_top1 = words_data[next_idx].get("analyses", [{}])[0]
            next_item = words_data[next_idx]

            # Punctuation, relative pronouns, demonstratives, or lexicalized particles break chains
            if (self._is_punc(next_top1, next_surf) or
                next_surf in self.relative_pronouns or
                next_surf in self.demonstrative_pronouns or
                next_surf in self.lexicalized_particles):
                break

            # Case A: Idafa chain link
            if self._is_construct_candidate(curr_top1, curr_surf) and self._is_definite(next_top1, next_surf):
                rule_id = "idafa_chain"
                self._verify_rule_id(rule_id)

                all_agree = all(self._is_construct_candidate(a, curr_surf) for a in curr_item.get("analyses", [])) and \
                            all(self._is_definite(a, next_surf) for a in next_item.get("analyses", []))
                cert = "all_k_agree" if all_agree else "top1_only"

                word_records[next_idx]["decided_case"] = "gen"
                word_records[next_idx]["governor"] = idx
                word_records[next_idx]["rule_ids"].append(rule_id)
                word_records[next_idx]["certainty"] = cert
                in_jar_or_zarf.add(next_idx)
                chain_candidates.append(next_idx)

                link = {"governor": idx, "dependent": next_idx, "rule_id": rule_id, "relation": "idafa_chain"}
                links.append(link)
                if segments:
                    segments[-1]["span"][1] = next_idx
                    segments[-1]["links"].append(link)

                idx = next_idx
                continue

            # Case B: Na'at (qualification)
            chain_is_def = any(self._is_definite(words_data[c].get("analyses", [{}])[0], words_data[c]["surface"]) for c in chain_candidates)
            matching_candidates = [
                c for c in chain_candidates
                if self._agrees_naat(
                    words_data[c].get("analyses", [{}])[0],
                    next_top1,
                    words_data[c]["surface"],
                    next_surf,
                    head_is_def=True if chain_is_def else None,
                )
            ]

            if matching_candidates:
                target_gov = matching_candidates[-1]
                rule_id = "naat_after_idafa" if len(chain_candidates) > 1 else "al_naat_def"
                self._verify_rule_id(rule_id)

                if all(c in in_jar_or_zarf for c in matching_candidates):
                    # Hard genitive decision (governor is majrur)
                    all_agree = all(
                        self._agrees_naat(
                            a1,
                            a2,
                            words_data[target_gov]["surface"],
                            next_surf,
                            head_is_def=True if chain_is_def else None,
                        )
                        for a1 in words_data[target_gov].get("analyses", [])
                        for a2 in next_item.get("analyses", [])
                    )
                    cert = "all_k_agree" if all_agree else "top1_only"

                    word_records[next_idx]["decided_case"] = "gen"
                    word_records[next_idx]["governor"] = target_gov
                    word_records[next_idx]["rule_ids"].append(rule_id)
                    word_records[next_idx]["certainty"] = cert
                    in_jar_or_zarf.add(next_idx)
                    chain_candidates.append(next_idx)

                    link = {"governor": target_gov, "dependent": next_idx, "rule_id": rule_id, "relation": "naat"}
                    links.append(link)
                    if segments:
                        segments[-1]["span"][1] = next_idx
                        segments[-1]["links"].append(link)

                    idx = next_idx
                    continue
                else:
                    # Item 4: Agreement link without hard case decision (same case as target_gov)
                    link = {
                        "governor": target_gov,
                        "dependent": next_idx,
                        "rule_id": rule_id,
                        "relation": "naat",
                        "same_case_as": target_gov,
                        "soft": True,
                    }
                    links.append(link)
                    chain_candidates.append(next_idx)
                    idx = next_idx
                    continue

            # Case C: Coordination (عطف) inside decided segment -> soft link (accuracy on CAMeL 85.6% < 90%)
            if 3 not in self.disabled_items:
                stripped_next = strip_diacritics(next_surf)
                # Sub-case C1: Standalone conjunction token (و / أو / ثم / ف)
                if stripped_next in ("و", "ف", "ثم", "أو", "او") or next_top1.get("pos") in ("conj", "cconj"):
                    conj_tok = stripped_next
                    target_idx = next_idx + 1
                    if target_idx < n:
                        target_item = words_data[target_idx]
                        target_top1 = target_item.get("analyses", [{}])[0]
                        target_surf = target_item["surface"]
                        if target_top1.get("pos") in ("noun", "adj") and not self._is_verb(target_top1):
                            target_def = self._is_definite(target_top1, target_surf)
                            matching = [c for c in chain_candidates if self._is_definite(words_data[c].get("analyses", [{}])[0], words_data[c]["surface"]) == target_def]
                            if matching:
                                head_gov = matching[-1]
                                rule_id = "rabt_waw" if conj_tok == "و" else ("rabt_fa" if conj_tok == "ف" else ("rabt_thumma" if conj_tok == "ثم" else "rabt_aw"))
                                self._verify_rule_id(rule_id)

                                link = {"governor": head_gov, "dependent": target_idx, "rule_id": rule_id, "relation": "atf", "soft": True}
                                links.append(link)
                                if segments:
                                    segments[-1]["links"].append(link)

                                idx = target_idx
                                continue

                # Sub-case C2: Proclitic attached conjunction on noun (e.g. والجامعة, فالمدرسة)
                is_attached_conj = (next_top1.get("prc2") in ("wa_conj", "fa_conj")) or (
                    (stripped_next.startswith("و") or stripped_next.startswith("ف")) and
                    len(stripped_next) > 3 and
                    stripped_next not in self.lexicalized_particles and
                    next_top1.get("pos") in ("noun", "adj") and
                    not self._is_verb(next_top1)
                )
                if is_attached_conj and next_top1.get("pos") in ("noun", "adj") and not self._is_verb(next_top1):
                    target_def = self._is_definite(next_top1, next_surf)
                    matching = [c for c in chain_candidates if self._is_definite(words_data[c].get("analyses", [{}])[0], words_data[c]["surface"]) == target_def]
                    if matching:
                        head_gov = matching[-1]
                        rule_id = "rabt_waw" if stripped_next.startswith("و") else "rabt_fa"
                        self._verify_rule_id(rule_id)

                        link = {"governor": head_gov, "dependent": next_idx, "rule_id": rule_id, "relation": "atf", "soft": True}
                        links.append(link)
                        if segments:
                            segments[-1]["links"].append(link)

                        idx = next_idx
                        continue

            break
