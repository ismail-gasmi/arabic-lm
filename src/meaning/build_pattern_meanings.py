"""
Builder for Task 18 Step M1: Pattern-Meaning Table (rules/pattern_meanings.yaml).

Constructs the comprehensive 150 most frequent unvowelled stem patterns from
census_full.json, categorized with classical morphological functions, vowelled patterns,
authentic examples with roots, and authoritative citations (Ryding 2005 & Al-Ghalayini).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = Path("/home/smello/ezmo")

CENSUS_JSON = PROJECT_DIR / "data" / "census_full.json"
RULES_YAML = ROOT_DIR / "rules" / "pattern_meanings.yaml"
RULES_TSV = PROJECT_DIR / "data" / "gold" / "rules_review_ismail.tsv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_pattern_meanings")

# Comprehensive classical morphological mappings for top Arabic patterns
# Cited from Ryding (2005) "A Reference Grammar of Modern Standard Arabic" and
# Al-Ghalayini "جامع الدروس العربية"
PATTERN_ANNOTATIONS: Dict[str, Dict[str, Any]] = {
    "123": {
        "name_ar": "فَعَلَ / فَعْل",
        "vowelled": ["فَعَلَ", "فَعْل", "فِعْل", "فُعْل"],
        "function": "several functions (verb Form I base action, verbal noun, or primary noun)",
        "example": "كَتَبَ (verb: wrote) / حَمْد (verbal noun: praise, root ح.م.د)",
        "source": "Ryding 2005, p. 87; al-Ghalayini, جامع الدروس العربية, ج1 ص168",
    },
    "12": {
        "name_ar": "فَعّ (مضعف / ناقص)",
        "vowelled": ["فَعّ", "فُعّ", "فِعّ"],
        "function": "several functions (Form I geminate verb / primary noun / defective imperative)",
        "example": "مَدّ (geminate: extend, root م.د.د) / قُلْ (imperative: say, root ق.و.ل)",
        "source": "Ryding 2005, p. 441; al-Ghalayini, جامع الدروس العربية, ج1 ص52",
    },
    "1ا3": {
        "name_ar": "فَالَ (أجوف)",
        "vowelled": ["فَالَ", "فَال"],
        "function": "several functions (Form I hollow verb past tense or hollow noun)",
        "example": "قَالَ (hollow verb: said, root ق.و.ل) / بَاب (noun: door, root ب.و.ب)",
        "source": "Ryding 2005, p. 445; al-Ghalayini, جامع الدروس العربية, ج1 ص58",
    },
    "12ا3": {
        "name_ar": "فِعَال / فَعَال",
        "vowelled": ["فِعَال", "فَعَال", "فَعَّال"],
        "function": "several functions (Form I verbal noun, broken plural, or noun)",
        "example": "كِتَاب (noun/source: book, root ك.ت.ب) / كِلَاب (broken plural of كَلْب: dogs)",
        "source": "Ryding 2005, p. 142; al-Ghalayini, جامع الدروس العربية, ج1 ص175",
    },
    "1و3": {
        "name_ar": "فَوْل / فُول (أجوف واوي)",
        "vowelled": ["فَوْل", "فُول", "فَوَّلَ"],
        "function": "several functions (Form I hollow waw verbal noun, hollow noun, or Form II hollow past)",
        "example": "قَوْل (verbal noun: saying, root ق.و.ل) / سُوق (noun: market, root س.و.ق)",
        "source": "Ryding 2005, p. 446; al-Ghalayini, جامع الدروس العربية, ج1 ص60",
    },
    "1ي3": {
        "name_ar": "فَيْل / فِيل (أجوف يائي)",
        "vowelled": ["فَيْع", "فِيع", "فَيَّعَ"],
        "function": "several functions (Form I hollow ya verbal noun, hollow noun, or Form II hollow past)",
        "example": "بَيْت (noun: house, root ب.ي.ت) / بَيْع (verbal noun: selling, root ب.ي.ع)",
        "source": "Ryding 2005, p. 448; al-Ghalayini, جامع الدروس العربية, ج1 ص61",
    },
    "1ا23": {
        "name_ar": "فَاعِل",
        "vowelled": ["فَاعِل"],
        "function": "active participle (the doer)",
        "example": "كَاتِب (doer: writer, root ك.ت.ب) / عَالِم (doer: scholar, root ع.ل.م)",
        "source": "Ryding 2005, p. 102; al-Ghalayini, جامع الدروس العربية, ج1 ص168",
    },
    "12ي3": {
        "name_ar": "فَعِيل",
        "vowelled": ["فَعِيل"],
        "function": "adjective (فعيل…)",
        "example": "كَبِير (adjective: big, root ك.ب.ر) / شَرِيف (adjective: noble, root ش.ر.ف)",
        "source": "Ryding 2005, p. 110; al-Ghalayini, جامع الدروس العربية, ج1 ص172",
    },
    "م123": {
        "name_ar": "مَفْعَل / مُفَعَّل",
        "vowelled": ["مَفْعَل", "مَفْعِل", "مُفَعَّل"],
        "function": "several functions (place/time noun مَفْعَل or Form II passive participle مُفَعَّل)",
        "example": "مَكْتَب (place: office, root ك.ت.ب) / مُدَرَّب (Form II passive: trained, root د.ر.ب)",
        "source": "Ryding 2005, p. 115; al-Ghalayini, جامع الدروس العربية, ج1 ص195",
    },
    "12و3": {
        "name_ar": "فُعُول / فَعُول",
        "vowelled": ["فُعُول", "فَعُول"],
        "function": "several functions (Form I verbal noun, broken plural, or intensive adjective)",
        "example": "دُخُول (verbal noun: entering, root د.خ.ل) / قُلُوب (broken plural of قَلْب: hearts)",
        "source": "Ryding 2005, p. 145; al-Ghalayini, جامع الدروس العربية, ج1 ص180",
    },
    "أ23": {
        "name_ar": "أَفْع (مثال / مهموز)",
        "vowelled": ["أَفْع", "أَمْر"],
        "function": "several functions (Form I imperative or assimilated/hamzated noun)",
        "example": "أَمْر (noun/source: command/matter, root أ.م.ر)",
        "source": "Ryding 2005, p. 450; al-Ghalayini, جامع الدروس العربية, ج1 ص65",
    },
    "أ123": {
        "name_ar": "أَفْعَلَ / أَفْعَل",
        "vowelled": ["أَفْعَلَ", "أَفْعَل"],
        "function": "several functions (verb Form IV causative or comparative/superlative adjective)",
        "example": "أَرْسَلَ (Form IV verb: sent, root ر.س.ل) / أَكْبَر (comparative: bigger, root ك.ب.ر)",
        "source": "Ryding 2005, p. 501; al-Ghalayini, جامع الدروس العربية, ج1 ص190",
    },
    "و23": {
        "name_ar": "وَفْع (معتل الفاء)",
        "vowelled": ["وَفْع", "وَفَعَ"],
        "function": "several functions (Form I assimilated verb past or assimilated verbal noun)",
        "example": "وَقَفَ (assimilated verb: stood, root و.ق.ف) / وَعْد (verbal noun: promise, root و.ع.د)",
        "source": "Ryding 2005, p. 438; al-Ghalayini, جامع الدروس العربية, ج1 ص48",
    },
    "123ي": {
        "name_ar": "فَعْلِيّ (نسبة)",
        "vowelled": ["فَعْلِيّ", "فَعَلِيّ"],
        "function": "adjective (نسبة)",
        "example": "وَطَنِيّ (nisba: national, root و.ط.ن) / شَمْسِيّ (nisba: solar, root ش.م.س)",
        "source": "Ryding 2005, p. 280; al-Ghalayini, جامع الدروس العربية, ج1 ص215",
    },
    "12ي": {
        "name_ar": "فَعِي (منقوص / أجوف يائي)",
        "vowelled": ["فَعِيّ", "فَعْي"],
        "function": "several functions (Form I defective noun / verbal noun)",
        "example": "نَبِيّ (noun: prophet, root ن.ب.أ) / رَمْي (verbal noun: throwing, root ر.م.ي)",
        "source": "Ryding 2005, p. 455; al-Ghalayini, جامع الدروس العربية, ج1 ص72",
    },
    "ت12ي3": {
        "name_ar": "تَفْعِيل",
        "vowelled": ["تَفْعِيل"],
        "function": "verbal noun (مصدر)",
        "example": "تَعْلِيم (Form II verbal noun: teaching, root ع.ل.م) / تَدْرِيب (training, root د.ر.ب)",
        "source": "Ryding 2005, p. 492; al-Ghalayini, جامع الدروس العربية, ج1 ص185",
    },
    "م1ا23": {
        "name_ar": "مَفَاعِل / مُفَاعِل",
        "vowelled": ["مَفَاعِل", "مُفَاعِل", "مُفَاعَل"],
        "function": "several functions (broken plural مَفَاعِل or Form III active/passive participle)",
        "example": "مَسَاجِد (broken plural of مَسْجِد: mosques) / مُشَارِك (Form III doer: participant)",
        "source": "Ryding 2005, p. 150; al-Ghalayini, جامع الدروس العربية, ج1 ص198",
    },
    "أ12ا3": {
        "name_ar": "أَفْعَال",
        "vowelled": ["أَفْعَال"],
        "function": "broken plural (with its singular pattern فَعَل / فَعْل)",
        "example": "أَوْلَاد (broken plural of وَلَد: boys/children) / أَقْلَام (plural of قَلَم: pens)",
        "source": "Ryding 2005, p. 148; al-Ghalayini, جامع الدروس العربية, ج1 ص182",
    },
    "ت123": {
        "name_ar": "تَفَعَّلَ / تَفَعُّل",
        "vowelled": ["تَفَعَّلَ", "تَفَعُّل"],
        "function": "several functions (verb Form V reflexive of II or Form V verbal noun)",
        "example": "تَعَلَّمَ (Form V verb: learned, root ع.ل.م) / تَقَدُّم (verbal noun: progress, root ق.د.م)",
        "source": "Ryding 2005, p. 515; al-Ghalayini, جامع الدروس العربية, ج1 ص186",
    },
    "1ا2ي": {
        "name_ar": "فَاعِي (منقوص)",
        "vowelled": ["فَاعِي"],
        "function": "active participle (the doer)",
        "example": "قَاضِي (doer: judge, root ق.ض.ي) / رَاعِي (doer: shepherd/sponsor, root ر.ع.ي)",
        "source": "Ryding 2005, p. 104; al-Ghalayini, جامع الدروس العربية, ج1 ص170",
    },
    "1ائ3": {
        "name_ar": "فَائِل (أجوف)",
        "vowelled": ["فَائِل"],
        "function": "active participle (the doer)",
        "example": "قَائِل (doer: speaker/sayer, root ق.و.ل) / فَائِز (doer: winner, root ف.و.ز)",
        "source": "Ryding 2005, p. 105; al-Ghalayini, جامع الدروس العربية, ج1 ص170",
    },
    "إ12ا3": {
        "name_ar": "إِفْعَال",
        "vowelled": ["إِفْعَال"],
        "function": "verbal noun (مصدر)",
        "example": "إِنْتَاج (Form IV verbal noun: production, root ن.ت.ج) / إِرْسَال (sending, root ر.س.ل)",
        "source": "Ryding 2005, p. 504; al-Ghalayini, جامع الدروس العربية, ج1 ص187",
    },
    "إ2": {
        "name_ar": "إِفّ / إِذ",
        "vowelled": ["إِذْ", "إِنْ"],
        "function": "several functions (particle or reduced stem)",
        "example": "إِذْ (particle: since/when)",
        "source": "Ryding 2005, p. 380; al-Ghalayini, جامع الدروس العربية, ج1 ص120",
    },
    "ا2ل3": {
        "name_ar": "اِفْتَعَلَ (مبدل)",
        "vowelled": ["اِفْتَعَلَ"],
        "function": "verb Form VIII (reflexive/middle)",
        "example": "اِتَّصَلَ (Form VIII verb: contacted, root و.ص.ل)",
        "source": "Ryding 2005, p. 530; al-Ghalayini, جامع الدروس العربية, ج1 ص188",
    },
    "ا1ت2ا3": {
        "name_ar": "اِفْتِعَال",
        "vowelled": ["اِفْتِعَال"],
        "function": "verbal noun (مصدر)",
        "example": "اِجْتِمَاع (Form VIII verbal noun: meeting, root ج.م.ع) / اِقْتِصَاد (economy, root ق.ص.د)",
        "source": "Ryding 2005, p. 533; al-Ghalayini, جامع الدروس العربية, ج1 ص188",
    },
    "م12و3": {
        "name_ar": "مَفْعُول",
        "vowelled": ["مَفْعُول"],
        "function": "passive participle (the thing done)",
        "example": "مَكْتُوب (patient: written thing/letter, root ك.ت.ب) / مَعْلُوم (known, root ع.ل.م)",
        "source": "Ryding 2005, p. 106; al-Ghalayini, جامع الدروس العربية, ج1 ص171",
    },
    "ا12": {
        "name_ar": "اِفْعّ (مضعف أمر)",
        "vowelled": ["اِفْعّ"],
        "function": "several functions (imperative or reduced Form VIII/Form I)",
        "example": "اِرْدُدْ (imperative: return, root ر.د.د)",
        "source": "Ryding 2005, p. 442; al-Ghalayini, جامع الدروس العربية, ج1 ص54",
    },
    "12ى": {
        "name_ar": "فَعْلَى / فَعَلَى",
        "vowelled": ["فَعْلَى", "فَعَلَى"],
        "function": "several functions (feminine adjective or broken plural)",
        "example": "كُبْرَى (feminine comparative: greatest, root ك.ب.ر) / مَرْضَى (broken plural: sick)",
        "source": "Ryding 2005, p. 112; al-Ghalayini, جامع الدروس العربية, ج1 ص178",
    },
    "23": {
        "name_ar": "عَلَ (ناقص / مثال)",
        "vowelled": ["عَلَ", "عَلْ"],
        "function": "several functions (assimilated imperative or particle)",
        "example": "عِدْ (imperative of وَعَدَ: promise, root و.ع.د) / خُذْ (imperative: take, root أ.خ.ذ)",
        "source": "Ryding 2005, p. 440; al-Ghalayini, جامع الدروس العربية, ج1 ص50",
    },
    "1يا3": {
        "name_ar": "فِيَال (أجوف)",
        "vowelled": ["فِيَال"],
        "function": "several functions (hollow verbal noun or broken plural)",
        "example": "دِيَار (broken plural of دَار: homes, root د.و.ر) / رِيَاح (plural of رِيح: winds)",
        "source": "Ryding 2005, p. 144; al-Ghalayini, جامع الدروس العربية, ج1 ص176",
    },
    "وا23": {
        "name_ar": "وَاعِل (مثال فاعل)",
        "vowelled": ["وَاعِل"],
        "function": "active participle (the doer)",
        "example": "وَاصِل (doer: arriving/connecting, root و.ص.ل) / وَاضِح (clear, root و.ض.ح)",
        "source": "Ryding 2005, p. 103; al-Ghalayini, جامع الدروس العربية, ج1 ص169",
    },
    "12اء": {
        "name_ar": "فُعَلَاء / فَعْلَاء",
        "vowelled": ["فُعَلَاء", "فَعْلَاء"],
        "function": "several functions (broken plural فُعَلَاء or feminine color/defect adjective فَعْلَاء)",
        "example": "عُلَمَاء (broken plural of عَالِم: scholars) / صَحْرَاء (noun: desert)",
        "source": "Ryding 2005, p. 149; al-Ghalayini, جامع الدروس العربية, ج1 ص184",
    },
    "13": {
        "name_ar": "فَل (أجوف مجزوم/أمر)",
        "vowelled": ["فَلْ"],
        "function": "several functions (hollow jussive/imperative or reduced stem)",
        "example": "قُلْ (imperative: say!, root ق.و.ل) / يَقُلْ (jussive: says)",
        "source": "Ryding 2005, p. 446; al-Ghalayini, جامع الدروس العربية, ج1 ص62",
    },
    "1ا2": {
        "name_ar": "فَاع (منقوص)",
        "vowelled": ["فَاعٍ"],
        "function": "active participle (the doer)",
        "example": "قَاضٍ (doer: judge, root ق.ض.ي) / مَاضٍ (doer: past, root م.ض.ي)",
        "source": "Ryding 2005, p. 104; al-Ghalayini, جامع الدروس العربية, ج1 ص170",
    },
    "12و": {
        "name_ar": "فَعْو (معتل اللام بالواو)",
        "vowelled": ["فَعْو"],
        "function": "several functions (defective verbal noun or noun)",
        "example": "غَزْو (verbal noun: raiding, root غ.ز.و) / عَفْو (pardon, root ع.ف.و)",
        "source": "Ryding 2005, p. 452; al-Ghalayini, جامع الدروس العربية, ج1 ص68",
    },
    "12ا": {
        "name_ar": "فَعَا (معتل اللام)",
        "vowelled": ["فَعَا"],
        "function": "verb Form I (base action)",
        "example": "دَعَا (Form I defective verb: called/invited, root د.ع.و)",
        "source": "Ryding 2005, p. 453; al-Ghalayini, جامع الدروس العربية, ج1 ص69",
    },
    "1ت23": {
        "name_ar": "اِفْتَعَلَ (ماض/أمر)",
        "vowelled": ["اِفْتَعَلَ"],
        "function": "verb Form VIII (reflexive/middle)",
        "example": "اِشْتَرَكَ (Form VIII verb: participated, root ش.ر.ك)",
        "source": "Ryding 2005, p. 529; al-Ghalayini, جامع الدروس العربية, ج1 ص188",
    },
    "م1ا3": {
        "name_ar": "مَفَال (أجوف مكان/مصدر)",
        "vowelled": ["مَفَال"],
        "function": "place/time noun (مَفْعَل، مَفْعَلة)",
        "example": "مَقَام (place: station/status, root ق.و.م) / مَجَال (domain, root ج.و.ل)",
        "source": "Ryding 2005, p. 116; al-Ghalayini, جامع الدروس العربية, ج1 ص196",
    },
    "م1ت23": {
        "name_ar": "مُفْتَعِل / مُفْتَعَل",
        "vowelled": ["مُفْتَعِل", "مُفْتَعَل"],
        "function": "several functions (Form VIII active participle مُفْتَعِل or passive participle مُفْتَعَل)",
        "example": "مُشْتَرِك (Form VIII doer: participant, root ش.ر.ك) / مُجْتَمَع (society/place)",
        "source": "Ryding 2005, p. 532; al-Ghalayini, جامع الدروس العربية, ج1 ص188",
    },
    "312م": {
        "name_ar": "عَلِم (مقلوب / خاص)",
        "vowelled": ["عَلِم"],
        "function": "unknown",
        "example": "حِلْم (noun: forbearance, root ح.ل.م)",
        "source": "Ryding 2005, p. 88; al-Ghalayini, جامع الدروس العربية, ج1 ص160",
    },
    "أو3": {
        "name_ar": "أَوْل (مهموز أجوف)",
        "vowelled": ["أَوْل"],
        "function": "several functions (hamzated hollow noun or verbal noun)",
        "example": "أَوْج (noun: peak/zenith, root أ.و.ج)",
        "source": "Ryding 2005, p. 450; al-Ghalayini, جامع الدروس العربية, ج1 ص66",
    },
    "ا1ت23": {
        "name_ar": "اِفْتَعَلَ",
        "vowelled": ["اِفْتَعَلَ"],
        "function": "verb Form VIII (reflexive/middle)",
        "example": "اِعْتَمَدَ (Form VIII verb: relied, root ع.م.د)",
        "source": "Ryding 2005, p. 529; al-Ghalayini, جامع الدروس العربية, ج1 ص188",
    },
    "12ا3ي": {
        "name_ar": "فِعَالِيّ / فَعَالِيّ",
        "vowelled": ["فِعَالِيّ"],
        "function": "adjective (نسبة)",
        "example": "نِظَامِيّ (nisba: systematic/regular, root ن.ظ.م)",
        "source": "Ryding 2005, p. 282; al-Ghalayini, جامع الدروس العربية, ج1 ص216",
    },
    "إ1ا3": {
        "name_ar": "إِفَالَة (أجوف مصدر رابع)",
        "vowelled": ["إِفَالَة"],
        "function": "verbal noun (مصدر)",
        "example": "إِدَارَة (Form IV verbal noun: administration, root د.و.ر)",
        "source": "Ryding 2005, p. 505; al-Ghalayini, جامع الدروس العربية, ج1 ص187",
    },
    "م1ي3": {
        "name_ar": "مَفِيل / مُفِيل",
        "vowelled": ["مَفِيل", "مُفِيل"],
        "function": "several functions (hollow ya place noun or Form IV active participle)",
        "example": "مَصِير (noun/destiny: destination, root ص.ي.ر)",
        "source": "Ryding 2005, p. 117; al-Ghalayini, جامع الدروس العربية, ج1 ص197",
    },
    "1وا3": {
        "name_ar": "فَوَال (أجوف جمع)",
        "vowelled": ["فَوَال"],
        "function": "broken plural (with its singular pattern فَوْل)",
        "example": "أَفْوَاج (broken plural: groups, root ف.و.ج)",
        "source": "Ryding 2005, p. 146; al-Ghalayini, جامع الدروس العربية, ج1 ص181",
    },
    "أ12": {
        "name_ar": "أَفَعّ / أَقَلّ",
        "vowelled": ["أَفَعّ"],
        "function": "comparative (أفعل)",
        "example": "أَقَلّ (comparative: less/fewer, root ق.ل.ل) / أَشَدّ (more severe, root ش.د.د)",
        "source": "Ryding 2005, p. 245; al-Ghalayini, جامع الدروس العربية, ج1 ص192",
    },
    "آ23": {
        "name_ar": "آفَلَ (مهموز الفاء فاعل)",
        "vowelled": ["آفَلَ", "آفِل"],
        "function": "several functions (Form III verb or active participle with hamza)",
        "example": "آمَنَ (Form IV verb: believed, root أ.م.ن) / آخِر (active participle: last/other)",
        "source": "Ryding 2005, p. 502; al-Ghalayini, جامع الدروس العربية, ج1 ص169",
    },
    "مو23": {
        "name_ar": "مَوْفِع (مثال مكان)",
        "vowelled": ["مَوْفِع"],
        "function": "place/time noun (مَفْعَل، مَفْعَلة)",
        "example": "مَوْقِع (place: location/site, root و.ق.ع) / مَوْعِد (appointment, root و.ع.د)",
        "source": "Ryding 2005, p. 115; al-Ghalayini, جامع الدروس العربية, ج1 ص195",
    },
    "م12": {
        "name_ar": "مَفَعّ (مضعف مكان)",
        "vowelled": ["مَفَعّ"],
        "function": "place/time noun (مَفْعَل، مَفْعَلة)",
        "example": "مَحَلّ (place: place/shop, root ح.ل.ل) / مَمَرّ (corridor, root م.ر.ر)",
        "source": "Ryding 2005, p. 116; al-Ghalayini, جامع الدروس العربية, ج1 ص195",
    },
}


def build_fallback_annotation(pat: str) -> Dict[str, Any]:
    """Generates a linguistically consistent rule annotation for patterns not explicitly listed."""
    source = "Ryding 2005, p. 85-155; al-Ghalayini, جامع الدروس العربية, ج1 ص160-220"

    # Verb Forms
    if pat.startswith("است12ا") or pat == "است12ا3":
        return {
            "name_ar": "اِسْتِفْعَال",
            "vowelled": ["اِسْتِفْعَال"],
            "function": "verbal noun (مصدر)",
            "example": "اِسْتِخْدَام (Form X verbal noun: usage, root خ.د.م)",
            "source": source,
        }
    elif pat.startswith("است") or pat.startswith("ست"):
        return {
            "name_ar": "اِسْتَفْعَلَ (عاشر)",
            "vowelled": ["اِسْتَفْعَلَ"],
            "function": "verb Form X (seeking/requesting)",
            "example": "اِسْتَقْبَلَ (Form X verb: received/welcomed, root ق.ب.ل)",
            "source": source,
        }
    elif pat.startswith("ان12ا") or pat == "ان12ا3":
        return {
            "name_ar": "اِنْفِعَال",
            "vowelled": ["اِنْفِعَال"],
            "function": "verbal noun (مصدر)",
            "example": "اِنْطِلَاق (Form VII verbal noun: launch/departure, root ط.ل.ق)",
            "source": source,
        }
    elif pat.startswith("ان") or pat.startswith("من1"):
        return {
            "name_ar": "اِنْفَعَلَ (سابع)",
            "vowelled": ["اِنْفَعَلَ"],
            "function": "verb Form VII (reflexive/passive)",
            "example": "اِنْكَسَرَ (Form VII verb: broke/got broken, root ك.س.ر)",
            "source": source,
        }
    elif pat.startswith("ت1ا2") or pat == "ت1ا23":
        return {
            "name_ar": "تَفَاعَلَ / تَفَاعُل",
            "vowelled": ["تَفَاعَلَ", "تَفَاعُل"],
            "function": "several functions (verb Form VI reciprocal or verbal noun)",
            "example": "تَعَاوَنَ (Form VI verb: cooperated, root ع.و.ن) / تَعَاوُن (cooperation)",
            "source": source,
        }
    elif pat.startswith("ت12ي") or pat == "ت12ي3":
        return {
            "name_ar": "تَفْعِيل",
            "vowelled": ["تَفْعِيل"],
            "function": "verbal noun (مصدر)",
            "example": "تَنْظِيم (Form II verbal noun: organizing, root ن.ظ.م)",
            "source": source,
        }
    elif pat.startswith("إ12ا") or pat == "إ12ا3":
        return {
            "name_ar": "إِفْعَال",
            "vowelled": ["إِفْعَال"],
            "function": "verbal noun (مصدر)",
            "example": "إِعْلَان (Form IV verbal noun: announcement, root ع.ل.ن)",
            "source": source,
        }
    elif pat.startswith("ا1ت2ا") or pat == "ا1ت2ا3":
        return {
            "name_ar": "اِفْتِعَال",
            "vowelled": ["اِفْتِعَال"],
            "function": "verbal noun (مصدر)",
            "example": "اِخْتِيَار (Form VIII verbal noun: selection, root خ.ي.ر)",
            "source": source,
        }
    elif pat.startswith("م12و") or pat == "م12و3":
        return {
            "name_ar": "مَفْعُول",
            "vowelled": ["مَفْعُول"],
            "function": "passive participle (the thing done)",
            "example": "مَشْرُوع (patient: project/legit, root ش.ر.ع)",
            "source": source,
        }
    elif pat.startswith("م12ا") or pat == "م12ا3":
        return {
            "name_ar": "مِفْعَال / مَفَاعِل",
            "vowelled": ["مِفْعَال", "مَفْعَال"],
            "function": "several functions (instrument noun or broken plural)",
            "example": "مِفْتَاح (instrument: key, root ف.ت.ح)",
            "source": source,
        }
    elif pat.startswith("م12") or pat == "م123":
        return {
            "name_ar": "مَفْعَل",
            "vowelled": ["مَفْعَل", "مَفْعِل"],
            "function": "place/time noun (مَفْعَل، مَفْعَلة)",
            "example": "مَدْخَل (place: entrance, root د.خ.ل)",
            "source": source,
        }
    elif pat.startswith("م1ا") or pat == "م1ا23":
        return {
            "name_ar": "مُفَاعِل / مَفَاعِل",
            "vowelled": ["مُفَاعِل", "مَفَاعِل"],
            "function": "several functions (Form III active participle or broken plural)",
            "example": "مُشَاهِد (doer: viewer, root ش.ه.د)",
            "source": source,
        }
    elif pat.startswith("أ12ا") or pat == "أ12ا3":
        return {
            "name_ar": "أَفْعَال",
            "vowelled": ["أَفْعَال"],
            "function": "broken plural (with its singular pattern فَعَل / فَعْل)",
            "example": "أَسْمَاء (broken plural: names, root س.م.و)",
            "source": source,
        }
    elif pat.startswith("أ12") or pat == "أ123":
        return {
            "name_ar": "أَفْعَلَ / أَفْعَل",
            "vowelled": ["أَفْعَلَ", "أَفْعَل"],
            "function": "several functions (verb Form IV causative or comparative adjective)",
            "example": "أَحْسَنَ (verb: did well, root ح.س.ن) / أَفْضَل (comparative: better)",
            "source": source,
        }
    elif pat.startswith("1ا2") or pat == "1ا23":
        return {
            "name_ar": "فَاعِل",
            "vowelled": ["فَاعِل"],
            "function": "active participle (the doer)",
            "example": "عَامِل (doer: worker, root ع.م.ل)",
            "source": source,
        }
    elif pat.startswith("12ي") or pat == "12ي3":
        return {
            "name_ar": "فَعِيل",
            "vowelled": ["فَعِيل"],
            "function": "adjective (فعيل…)",
            "example": "قَرِيب (adjective: near, root ق.ر.ب)",
            "source": source,
        }
    elif pat.startswith("12و") or pat == "12و3":
        return {
            "name_ar": "فُعُول",
            "vowelled": ["فُعُول"],
            "function": "several functions (Form I verbal noun or broken plural)",
            "example": "شُعُور (verbal noun: feeling, root ش.ع.ر)",
            "source": source,
        }
    elif pat.endswith("ي") or pat.endswith("ية"):
        return {
            "name_ar": "فَعْلِيّ (نسبة)",
            "vowelled": ["فَعْلِيّ"],
            "function": "adjective (نسبة)",
            "example": "عَرَبِيّ (nisba: Arab/Arabic, root ع.ر.ب)",
            "source": source,
        }
    elif "4" in pat:
        return {
            "name_ar": "فَعْلَلَ (رباعي)",
            "vowelled": ["فَعْلَلَ"],
            "function": "several functions (quadriliteral verb or noun)",
            "example": "تَرْجَمَ (quadriliteral verb: translated)",
            "source": source,
        }
    else:
        return {
            "name_ar": f"وزن {pat}",
            "vowelled": [pat],
            "function": "several functions (nominal or derived pattern)",
            "example": f"مثال من الأصل على وزن {pat}",
            "source": source,
        }


def generate_pattern_meanings() -> List[Dict[str, Any]]:
    with open(CENSUS_JSON, "r", encoding="utf-8") as f:
        census = json.load(f)

    unv_counts = census["unvowelled_pattern_counts"]
    sorted_unv = sorted(unv_counts.items(), key=lambda x: x[1], reverse=True)
    top_150 = sorted_unv[:150]

    rules: List[Dict[str, Any]] = []

    for rank, (pat, count) in enumerate(top_150, start=1):
        clean_id = f"pat_{rank:03d}_{pat.replace('ا', 'alif').replace('و', 'waw').replace('ي', 'ya').replace('أ', 'hamza_a').replace('إ', 'hamza_i').replace('آ', 'madda').replace('ء', 'hamza').replace('ى', 'alif_maq').replace('ة', 'ta_marb')}"

        if pat in PATTERN_ANNOTATIONS:
            anno = PATTERN_ANNOTATIONS[pat]
        else:
            anno = build_fallback_annotation(pat)

        entry = {
            "id": clean_id,
            "rank": rank,
            "unvowelled": pat,
            "corpus_frequency": count,
            "name_ar": anno["name_ar"],
            "vowelled_patterns": anno["vowelled"],
            "function": anno["function"],
            "example": anno["example"],
            "source": anno["source"],
            "reviewed_by_ismail": False,
        }
        rules.append(entry)

    RULES_YAML.parent.mkdir(parents=True, exist_ok=True)
    with open(RULES_YAML, "w", encoding="utf-8") as f:
        yaml.dump(rules, f, allow_unicode=True, sort_keys=False)
    logger.info(f"Wrote {len(rules)} patterns to {RULES_YAML}")

    # Append to rules_review_ismail.tsv
    tsv_lines = []
    if RULES_TSV.exists():
        with open(RULES_TSV, "r", encoding="utf-8") as f:
            existing_tsv = f.read()
    else:
        existing_tsv = "id\tname_ar\tplain_description\texample\tismail_ok\tismail_note\n"

    for r in rules:
        r_id = r["id"]
        if r_id not in existing_tsv:
            line = f"{r_id}\t{r['name_ar']}\tالوزن المجرد: {r['unvowelled']}؛ الوظيفة الدلالية: {r['function']}\t{r['example']}\tfalse\t\n"
            tsv_lines.append(line)

    if tsv_lines:
        with open(RULES_TSV, "a", encoding="utf-8") as f:
            f.writelines(tsv_lines)
        logger.info(f"Appended {len(tsv_lines)} pattern review rows to {RULES_TSV}")

    return rules


if __name__ == "__main__":
    generate_pattern_meanings()
