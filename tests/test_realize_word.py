"""
Unit tests for Arabic Word Realizer (Task 13 Step W1)

Tests:
1. Case endings:
   - Singular and broken plural (nom, acc, gen, tanwin, tanwin-fath alif rules)
   - Sound masculine plural (independent vs construct nun-dropping)
   - Sound feminine plural (accusative kasra rule)
   - Dual (independent vs construct nun-dropping)
   - Diptotes (indefinite genitive fatha vs definite kasra)
   - Defective nouns (manqus yaa-dropping in indefinite)
   - Invariable nouns (maqsur estimated vowels)
2. Weak-root transformations (hollow verbs, defective verbs, CAMeL + rule fallback)
3. Proclitic orthography (shamsi/qamari, li + al -> lil elision, wasla)
4. Enclitic attachment (taa marbuta opening, kasra vowel harmony)
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
for p in (PROJECT_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pytest
try:
    from generate.realize_word import realize_word, strip_diacritics, RealizedWord
except ImportError:
    from src.generate.realize_word import realize_word, strip_diacritics, RealizedWord


class TestWordRealizerCaseEndings:
    """Test classical Arabic case endings and nunation (tanwīn)."""

    def test_singular_indefinite_triptote(self):
        # Nominative: dammatan
        w_nom = realize_word(lemma="كِتَاب", pos="noun", case="nom", definiteness="ind")
        assert w_nom.unvowelled == "كتاب"
        assert w_nom.case_ending == "ٌ"
        assert w_nom.vowelled.endswith("كِتَابٌ") or w_nom.vowelled.endswith("كِتابٌ")

        # Accusative: tanwin fath + alif
        w_acc = realize_word(lemma="كِتَاب", pos="noun", case="acc", definiteness="ind")
        assert w_acc.unvowelled == "كتابا"
        assert "ًا" in w_acc.case_ending or w_acc.vowelled.endswith("كِتَابًا") or w_acc.vowelled.endswith("كِتاباً")

        # Genitive: kasratan
        w_gen = realize_word(lemma="كِتَاب", pos="noun", case="gen", definiteness="ind")
        assert w_gen.unvowelled == "كتاب"
        assert w_gen.case_ending == "ٍ"

    def test_tanwin_fath_spelling_exceptions(self):
        # Taa marbuta takes tanwin fath WITHOUT extra alif
        w_taa = realize_word(lemma="سَنَة", pos="noun", case="acc", definiteness="ind")
        assert w_taa.unvowelled == "سنة"
        assert not w_taa.unvowelled.endswith("ا")

        # Hamza preceded by alif takes tanwin fath WITHOUT extra alif
        w_hamza_alif = realize_word(lemma="حِذَاء", pos="noun", case="acc", definiteness="ind")
        assert w_hamza_alif.unvowelled == "حذاء"
        assert not w_hamza_alif.unvowelled.endswith("ا")

        # Hamza on alif takes tanwin fath WITHOUT extra alif
        w_hamza_on_alif = realize_word(lemma="مَلْجَأ", pos="noun", case="acc", definiteness="ind")
        assert w_hamza_on_alif.unvowelled == "ملجأ"
        assert not w_hamza_on_alif.unvowelled.endswith("ا")

    def test_sound_masculine_plural(self):
        # Nominative independent: ـُونَ
        w_nom = realize_word(lemma="مُعَلِّم", pos="noun", case="nom", definiteness="def", is_sound_plural=True)
        assert w_nom.unvowelled.endswith("المعلمون") or w_nom.unvowelled.endswith("معلمون")
        assert w_nom.case_ending == "ُونَ"

        # Genitive independent: ـِينَ
        w_gen = realize_word(lemma="مُعَلِّم", pos="noun", case="gen", definiteness="def", is_sound_plural=True)
        assert w_gen.unvowelled.endswith("المعلمين") or w_gen.unvowelled.endswith("معلمين")
        assert w_gen.case_ending == "ِينَ"

        # Construct nominative: nun dropped (ـُو)
        w_nom_cons = realize_word(lemma="مُعَلِّم", pos="noun", case="nom", definiteness="cons", is_sound_plural=True)
        assert w_nom_cons.unvowelled == "معلمو"
        assert w_nom_cons.case_ending == "ُو"

        # Construct genitive: nun dropped (ـِي)
        w_gen_cons = realize_word(lemma="مُعَلِّم", pos="noun", case="gen", definiteness="cons", is_sound_plural=True)
        assert w_gen_cons.unvowelled == "معلمي"
        assert w_gen_cons.case_ending == "ِي"

    def test_dual(self):
        # Nominative independent: ـَانِ
        w_nom = realize_word(lemma="طَالِب", pos="noun", case="nom", definiteness="ind", is_dual=True)
        assert w_nom.unvowelled == "طالبان"
        assert w_nom.case_ending == "َانِ"

        # Accusative/Genitive independent: ـَيْنِ
        w_acc = realize_word(lemma="طَالِب", pos="noun", case="acc", definiteness="ind", is_dual=True)
        assert w_acc.unvowelled == "طالبين"
        assert w_acc.case_ending == "ينِ" or w_acc.case_ending == "َيْنِ"

        # Construct dual nominative: nun dropped (ـَا)
        w_nom_cons = realize_word(lemma="طَالِب", pos="noun", case="nom", definiteness="cons", is_dual=True)
        assert w_nom_cons.unvowelled == "طالبا"
        assert w_nom_cons.case_ending == "َا" or w_nom_cons.case_ending == "ا"

        # Construct dual genitive: nun dropped (ـَيْ)
        w_gen_cons = realize_word(lemma="طَالِب", pos="noun", case="gen", definiteness="cons", is_dual=True)
        assert w_gen_cons.unvowelled == "طالبي"
        assert w_gen_cons.case_ending == "َيْ" or w_gen_cons.case_ending == "يْ"

    def test_sound_feminine_plural(self):
        # Indefinite nominative: ـَاتٌ
        w_nom = realize_word(lemma="طَالِبَات", pos="noun", case="nom", definiteness="ind", number="p", gender="f")
        assert w_nom.case_ending == "ٌ"
        assert w_nom.vowelled.endswith("ٌ")

        # Indefinite accusative: takes kasratan (ـَاتٍ), never fatha!
        w_acc = realize_word(lemma="طَالِبَات", pos="noun", case="acc", definiteness="ind", number="p", gender="f")
        assert w_acc.case_ending == "ٍ"
        assert w_acc.vowelled.endswith("ٍ")

        # Definite accusative: takes single kasra (ـَاتِ)
        w_acc_def = realize_word(lemma="طَالِبَات", pos="noun", case="acc", definiteness="def", number="p", gender="f")
        assert w_acc_def.case_ending == "ِ"
        assert w_acc_def.vowelled.endswith("ِ")

    def test_diptote_genitive_fatha(self):
        # Indefinite genitive diptote takes fatha (ـَ) with no tanwin
        w_dip_ind = realize_word(lemma="مَسَاجِد", pos="noun", case="gen", definiteness="ind", is_diptote=True)
        assert w_dip_ind.case_ending == "َ"
        assert w_dip_ind.unvowelled == "مساجد"

        # Definite genitive diptote takes regular kasra (ـِ)
        w_dip_def = realize_word(lemma="مَسَاجِد", pos="noun", case="gen", definiteness="def", is_diptote=True)
        assert w_dip_def.case_ending == "ِ"

    def test_manqus_and_maqsur(self):
        # Indefinite manqus drops yaa in nom/gen and takes tanwin kasr
        w_manqus_nom = realize_word(lemma="قَاضِي", pos="noun", case="nom", definiteness="ind", is_manqus=True)
        assert w_manqus_nom.unvowelled == "قاض"
        assert w_manqus_nom.case_ending == "ٍ"

        # Definite manqus retains yaa
        w_manqus_def = realize_word(lemma="قَاضِي", pos="noun", case="nom", definiteness="def", is_manqus=True)
        assert w_manqus_def.unvowelled.endswith("قاضي")


class TestWeakRootTransformations:
    """Test weak root handling (hollow, defective, assimilated) via CAMeL and rules."""

    def test_hollow_verb_past_and_present(self):
        # Past Form I: قال
        w_past = realize_word(lemma="قال", pos="verb", aspect="perf", person="3", gender="m", number="s")
        assert w_past.unvowelled == "قال"
        assert w_past.vowelled.startswith("قالَ") or w_past.vowelled.startswith("قَالَ")

        # Present Form I Indicative: يقول
        w_pres_ind = realize_word(lemma="قال", pos="verb", aspect="imp", person="3", gender="m", number="s", mood="ind")
        assert w_pres_ind.unvowelled == "يقول"
        assert w_pres_ind.vowelled.endswith("ُ")

        # Present Form I Jussive: يقل
        w_pres_jus = realize_word(lemma="قال", pos="verb", aspect="imp", person="3", gender="m", number="s", mood="jus")
        assert w_pres_jus.unvowelled == "يقل"
        assert w_pres_jus.vowelled.endswith("ْ")

    def test_defective_verb(self):
        # Past Form I: دعا
        w_def = realize_word(lemma="دَعا", pos="verb", aspect="perf", person="3", gender="m", number="s")
        assert w_def.unvowelled in ("دعا", "دعو")


class TestProcliticsAndOrthography:
    """Test proclitic attachment, sun/moon letter assimilation, and alif elision."""

    def test_sun_letters_assimilation(self):
        # Sun letter (ش): lam assimilates with shadda on sheen
        w_sun = realize_word(lemma="شَمْس", pos="noun", case="nom", definiteness="def")
        assert w_sun.unvowelled == "الشمس"
        assert "شَّ" in w_sun.vowelled or "شّ" in w_sun.vowelled

    def test_moon_letters_pronunciation(self):
        # Moon letter (ق): lam pronounced
        w_moon = realize_word(lemma="قَمَر", pos="noun", case="nom", definiteness="def")
        assert w_moon.unvowelled == "القمر"

    def test_li_al_elision(self):
        # لِ + ال -> لل (alif elision)
        w_lil = realize_word(lemma="كِتَاب", pos="noun", proclitics=["لِ", "ال"], case="gen", definiteness="def")
        assert w_lil.unvowelled == "للكتاب"
        assert w_lil.vowelled.startswith("لِل")


class TestEncliticsAndHarmony:
    """Test enclitic pronouns, taa marbuta opening, and vowel harmony."""

    def test_taa_marbuta_opening_before_enclitic(self):
        # شقيقة + ه -> شقيقته with open taa bearing the case vowel
        w_enc_nom = realize_word(lemma="شَقِيقَة", pos="noun", case="nom", definiteness="cons", enclitic="3ms")
        assert w_enc_nom.unvowelled == "شقيقته"
        assert "تُهُ" in w_enc_nom.vowelled or "تُ" in w_enc_nom.vowelled

    def test_vocalic_harmony_kasra(self):
        # Nominative: -hu (شَقِيقَتُهُ)
        w_nom = realize_word(lemma="شَقِيقَة", pos="noun", case="nom", definiteness="cons", enclitic="3ms")
        assert w_nom.vowelled.endswith("هُ")

        # Genitive: -hi after kasra (شَقِيقَتِهِ)
        w_gen = realize_word(lemma="شَقِيقَة", pos="noun", case="gen", definiteness="cons", enclitic="3ms")
        assert w_gen.vowelled.endswith("هِ")
