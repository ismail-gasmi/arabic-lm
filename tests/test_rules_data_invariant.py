"""
Test Suite: Rules-as-Data Invariant (Task 11 A2).

Requirements:
1. Run the segmenter over 2,000 dev sentences (PADT dev + dev_wiki).
2. Collect all emitted rule_ids from word records and link records.
3. Assert that every emitted rule_id exists in the YAML rule registry.
4. Assert that every rule in the YAML registry has a non-empty authoritative source field.
"""

from pathlib import Path
import pytest
import yaml

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import parse_ud_conllu
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.analyze import analyze_words, tokenize_sentence


@pytest.fixture(scope="module")
def segmenter():
    return StructureSegmenter()


def test_yaml_rules_all_have_sources():
    """Verify that every rule in all YAML files has an authoritative source field."""
    for yaml_path in [RULES_DIR / "jar.yaml", RULES_DIR / "al_gate.yaml", RULES_DIR / "zarf_idafa.yaml"]:
        assert yaml_path.exists(), f"Missing rule file: {yaml_path}"
        with open(yaml_path, "r", encoding="utf-8") as f:
            rules = yaml.safe_load(f)

        assert isinstance(rules, list)
        for r in rules:
            r_id = r.get("id")
            assert r_id, f"Rule missing ID in {yaml_path.name}"
            assert "source" in r and r["source"], f"Rule {r_id} in {yaml_path.name} missing source citation"
            assert isinstance(r["source"], str) and len(r["source"].strip()) > 0


def test_segmenter_over_2000_dev_sentences(segmenter):
    """
    Run segmenter over 2,000 dev sentences (PADT dev + dev_wiki), collect all
    emitted rule IDs, and assert each exists in the YAML rule registry.
    """
    padt_conllu = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    assert padt_conllu.exists(), f"Missing {padt_conllu}"

    sents = parse_ud_conllu(padt_conllu)
    emitted_rule_ids = set()
    sentences_evaluated = 0

    # 1. Evaluate PADT dev sentences with gold features (Case stripped)
    from structure.eval_s3_ud import UPOS_MAP
    for s in sents:
        tokens = s["tokens"]
        words_data = []
        for t in tokens:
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
                    "pos": pos, "prc0": prc0, "prc1": "0", "prc2": "0", "prc3": "0",
                    "enc0": "0", "stt": stt, "gen": gen, "num": num, "diptote": False,
                    "lex": t["lemma"], "score": 1.0,
                }],
            })

        res = segmenter.segment_sentence(words_data)
        for w in res["words"]:
            for rid in w.get("rule_ids", []):
                emitted_rule_ids.add(rid)
        for link in res["links"]:
            if "rule_id" in link:
                emitted_rule_ids.add(link["rule_id"])

        sentences_evaluated += 1

    # 2. Evaluate dev_wiki lines with CAMeL to reach 2,000 sentences
    dev_wiki = PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"
    if dev_wiki.exists():
        with open(dev_wiki, "r", encoding="utf-8") as f:
            for line in f:
                if sentences_evaluated >= 2000:
                    break
                line = line.strip()
                if not line:
                    continue
                words = line.split()[:40]  # keep sentence manageable
                if not words:
                    continue
                analyzed = analyze_words(words, top_k=2)
                res = segmenter.segment_sentence(analyzed)
                for w in res["words"]:
                    for rid in w.get("rule_ids", []):
                        emitted_rule_ids.add(rid)
                for link in res["links"]:
                    if "rule_id" in link:
                        emitted_rule_ids.add(link["rule_id"])
                sentences_evaluated += 1

    assert sentences_evaluated >= 2000, f"Evaluated only {sentences_evaluated} sentences, expected >= 2000"
    assert len(emitted_rule_ids) > 0, "No rule IDs were emitted by the segmenter"

    # Assert all emitted rule IDs exist in YAML registry with an authoritative source
    unregistered = []
    for rid in emitted_rule_ids:
        if rid not in segmenter.rule_registry:
            unregistered.append(rid)
        else:
            rule_def = segmenter.rule_registry[rid]
            assert "source" in rule_def and rule_def["source"], f"Rule {rid} in registry missing source"

    assert not unregistered, (
        f"Segmenter emitted {len(unregistered)} rule IDs not in YAML registry: {unregistered}"
    )
