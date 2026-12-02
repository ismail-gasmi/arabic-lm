"""
Unit tests for Task 13 Step W3: Frame Transformations.

Tests all 6 core transformations:
  1. verbal_to_nominal & nominal_to_verbal with classical number/gender agreement.
  2. active_to_passive with agent removal, direct object promotion to نائب فاعل, and gender agreement.
  3. add_nawasikh (إن وأخواتها / كان وأخواتها) with classical case flips.
  4. negate_clause (لم, لن, ما, لا) with mood adjustments.
  5. inflect_subject_number (singular <-> dual <-> plural) with agreement propagation.
  6. generate_questions (Yes/No and WH-questions by slot).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest
from generate.realize_frame import FrameRealizer
from generate.transform_frame import FrameTransformer
from structure.frame import ClauseFrame, OpenerRecord


@pytest.fixture
def transformer():
    return FrameTransformer()


@pytest.fixture
def realizer():
    return FrameRealizer()


def test_verbal_to_nominal_and_back(transformer, realizer):
    """Verbal clause VSO -> SVO nominal clause with verb agreement, and reverse SVO -> VSO singularization."""
    # 1. Singular
    v_frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc", "Number": "Sing"}},
            "مفعول به": [{"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def"}}],
        },
    )
    n_frame = transformer.verbal_to_nominal(v_frame)
    assert n_frame.type == "اسمية"
    res_n = realizer.realize_clause(n_frame, canonical=True)
    assert res_n.unvowelled == "الطالب كتب الدرس"

    # Reverse: SVO -> VSO
    back_v = transformer.nominal_to_verbal(n_frame)
    assert back_v.type == "فعلية"
    res_back = realizer.realize_clause(back_v, canonical=True)
    assert res_back.unvowelled == "كتب الطالب الدرس"

    # 2. Plural subject: In SVO verb must take plural suffix (كتبوا), but in VSO verb must stay singular (كتب)
    v_plur_frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
            "فاعل": {"surface": "المعلمون", "lemma": "مُعَلِّم", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc", "Number": "Plur"}},
            "مفعول به": [{"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def"}}],
        },
    )
    n_plur_frame = transformer.verbal_to_nominal(v_plur_frame)
    res_n_plur = realizer.realize_clause(n_plur_frame, canonical=True)
    assert res_n_plur.unvowelled == "المعلمون كتبوا الدرس"

    # Reverse SVO plural -> VSO: verb must become singular!
    back_v_plur = transformer.nominal_to_verbal(n_plur_frame)
    res_back_plur = realizer.realize_clause(back_v_plur, canonical=True)
    assert res_back_plur.unvowelled == "كتب المعلمون الدرس"


def test_active_to_passive(transformer, realizer):
    """Active verbal clause -> passive verbal clause with نائب فاعل and gender agreement."""
    # 1. Masculine direct object: كتب الطالبُ الدرسَ -> كتب الدرسُ
    active_frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc"}},
            "مفعول به": [{"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc"}}],
        },
    )
    pass_frame = transformer.active_to_passive(active_frame)
    assert pass_frame.slots.get("فاعل") is None
    assert pass_frame.slots.get("نائب فاعل") is not None
    assert pass_frame.slots["نائب فاعل"]["role"] == "نائب فاعل"

    res_pass = realizer.realize_clause(pass_frame, canonical=True)
    assert res_pass.unvowelled == "كتب الدرس"
    assert "case_slot_naib_fail" in res_pass.rule_ids

    # 2. Feminine direct object: كتب الطالبُ الرسالةَ -> كتبت الرسالةُ
    active_fem = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc"}},
            "مفعول به": [{"surface": "الرسالة", "lemma": "رِسَالَة", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Fem"}}],
        },
    )
    pass_fem = transformer.active_to_passive(active_fem)
    res_fem = realizer.realize_clause(pass_fem, canonical=True)
    assert res_fem.unvowelled == "كتبت الرسالة"


def test_nawasikh_inna_and_kana(transformer, realizer):
    """Nawasikh affliction: Inna sets ism accusative, Kana sets khabar accusative."""
    nom_frame = ClauseFrame(
        type="اسمية",
        slots={
            "مبتدأ": {"surface": "العلم", "lemma": "عِلْم", "pos": "NOUN", "feats": {"Definite": "Def"}},
            "خبر": {"surface": "نور", "lemma": "نُور", "pos": "NOUN", "feats": {"Definite": "Ind"}},
        },
    )

    # Inna
    inna_frame = transformer.add_nawasikh(nom_frame, nasikh_word="إن", nasikh_class="inna_sister")
    assert inna_frame.opener.word == "إن"
    assert inna_frame.slots["مبتدأ"]["role"] == "مبتدأ"
    assert inna_frame.slots["خبر"]["role"] == "خبر"
    res_inna = realizer.realize_clause(inna_frame, canonical=True)
    assert res_inna.unvowelled == "إن العلم نور"
    assert "case_slot_inna_mubtada" in res_inna.rule_ids
    assert "case_slot_inna_khabar" in res_inna.rule_ids

    # Kana
    kana_frame = transformer.add_nawasikh(nom_frame, nasikh_word="كان", nasikh_class="kana_sister")
    assert kana_frame.opener.word == "كان"
    assert kana_frame.slots["مبتدأ"]["role"] == "مبتدأ"
    assert kana_frame.slots["خبر"]["role"] == "خبر"
    res_kana = realizer.realize_clause(kana_frame, canonical=True)
    assert res_kana.unvowelled == "كان العلم نورا"
    assert "case_slot_kana_mubtada" in res_kana.rule_ids
    assert "case_slot_kana_khabar" in res_kana.rule_ids


def test_clausal_negation(transformer, realizer):
    """Negation with lam (jussive), lan (subjunctive), and ma."""
    perf_frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def"}},
            "مفعول به": [{"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def"}}],
        },
    )

    # Lam + imperfect jussive
    lam_frame = transformer.negate_clause(perf_frame, tool="لم")
    assert lam_frame.opener.word == "لم"
    assert lam_frame.slots["فعل"]["feats"]["Aspect"] == "Imp"
    assert lam_frame.slots["فعل"]["feats"]["Mood"] == "Jus"
    res_lam = realizer.realize_clause(lam_frame, canonical=True)
    assert res_lam.unvowelled == "لم يكتب الطالب الدرس"
    assert "mood_verb_jussive" in res_lam.rule_ids

    # Lan + imperfect subjunctive
    lan_frame = transformer.negate_clause(perf_frame, tool="لن")
    assert lan_frame.opener.word == "لن"
    assert lan_frame.slots["فعل"]["feats"]["Aspect"] == "Imp"
    assert lan_frame.slots["فعل"]["feats"]["Mood"] == "Sub"
    res_lan = realizer.realize_clause(lan_frame, canonical=True)
    assert res_lan.unvowelled == "لن يكتب الطالب الدرس"
    assert "mood_verb_subjunctive" in res_lan.rule_ids

    # Ma + perfect
    ma_frame = transformer.negate_clause(perf_frame, tool="ما")
    assert ma_frame.opener.word == "ما"
    res_ma = realizer.realize_clause(ma_frame, canonical=True)
    assert res_ma.unvowelled == "ما كتب الطالب الدرس"


def test_inflect_subject_number(transformer, realizer):
    """Subject number inflection (singular -> dual -> plural) with agreement propagation."""
    # 1. Verbal clause: verb must stay singular!
    v_frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "حضر", "lemma": "حَضَرَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
            "فاعل": {"surface": "المعلم", "lemma": "مُعَلِّم", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc", "Number": "Sing"}},
        },
    )
    v_dual = transformer.inflect_subject_number(v_frame, target_number="Dual")
    res_v_dual = realizer.realize_clause(v_dual, canonical=True)
    assert res_v_dual.unvowelled == "حضر المعلمان"

    v_plur = transformer.inflect_subject_number(v_frame, target_number="Plur")
    res_v_plur = realizer.realize_clause(v_plur, canonical=True)
    assert res_v_plur.unvowelled == "حضر المعلمون"

    # 2. Nominal clause: predicate verb must agree in number!
    n_frame = ClauseFrame(
        type="اسمية",
        slots={
            "مبتدأ": {"surface": "المعلم", "lemma": "مُعَلِّم", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc", "Number": "Sing"}},
            "خبر": {"surface": "حضر", "lemma": "حَضَرَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
        },
    )
    n_dual = transformer.inflect_subject_number(n_frame, target_number="Dual")
    res_n_dual = realizer.realize_clause(n_dual, canonical=True)
    assert res_n_dual.unvowelled == "المعلمان حضرا"

    n_plur = transformer.inflect_subject_number(n_frame, target_number="Plur")
    res_n_plur = realizer.realize_clause(n_plur, canonical=True)
    assert res_n_plur.unvowelled == "المعلمون حضروا"


def test_generate_questions(transformer, realizer):
    """Question generation: Yes/No (هل) and WH-questions by slot (ماذا, من, أين)."""
    frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "يدرس", "lemma": "دَرَسَ", "pos": "VERB", "feats": {"Aspect": "Imp", "Gender": "Masc"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def", "Gender": "Masc"}},
            "مفعول به": [{"surface": "اللغة", "lemma": "لُغَة", "pos": "NOUN", "feats": {"Definite": "Def"}}],
            "جار ومجرور": [{"surface": "في الجامعة", "lemma": "جَامِعَة", "pos": "NOUN"}],
        },
    )
    questions = transformer.generate_questions(frame)

    # Yes/No
    assert "yes_no" in questions
    res_yn = realizer.realize_clause(questions["yes_no"], canonical=True)
    assert res_yn.unvowelled.startswith("هل يدرس")
    assert res_yn.unvowelled.endswith("؟")

    # WH-Object (ماذا)
    assert "wh_object" in questions
    res_obj = realizer.realize_clause(questions["wh_object"], canonical=True)
    assert "ماذا يدرس الطالب" in res_obj.unvowelled
    assert res_obj.unvowelled.endswith("؟")

    # WH-Agent (من)
    assert "wh_agent" in questions
    res_agent = realizer.realize_clause(questions["wh_agent"], canonical=True)
    assert "من يدرس" in res_agent.unvowelled
    assert res_agent.unvowelled.endswith("؟")

    # WH-Location (أين)
    assert "wh_location" in questions
    res_loc = realizer.realize_clause(questions["wh_location"], canonical=True)
    assert "أين يدرس الطالب" in res_loc.unvowelled
    assert res_loc.unvowelled.endswith("؟")
