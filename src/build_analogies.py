"""Morphological Analogy Benchmark Generator for Arabic.

Task 04 - T6:
Constructs a gold benchmark of analogy quadruplets (A : B :: C : D) across
core Arabic non-concatenative derivational shifts:
1. Verb to Active Participle (كتب:كاتب :: درس:دارس)
2. Verb to Passive Participle (كتب:مكتوب :: صنع:مصنوع)
3. Verb to Place/Time Noun (كتب:مكتب :: صنع:مصنع)
4. Verb to Form II Verbal Noun (درس:تدريس :: علم:تعليم)
5. Verb to Form IV Verbal Noun (خرج:إخراج :: دخل:إدخال)
6. Verb to Form X Verb (خرج:استخرج :: خدم:استخدم)
7. Verb to Fa'eel Adjective (كبر:كبير :: رحم:رحيم)
8. Adjective to Comparative Af'al (كبير:أكبر :: قديم:أقدم)
9. Active to Passive Participle (كاتب:مكتوب :: صانع:مصنوع)

Generates 400+ quadruplets, partitioned 50% dev and 50% held-out test.
"""

import itertools
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

RELATIONS: Dict[str, List[Tuple[str, str]]] = {
    "verb_to_act_part": [
        ("كتب", "كاتب"), ("درس", "دارس"), ("صنع", "صانع"), ("حكم", "حاكم"),
        ("خرج", "خارج"), ("دخل", "داخل"), ("نزل", "نازل"), ("حضر", "حاضر"),
        ("ظهر", "ظاهر"), ("طلب", "طالب"), ("عمل", "عامل"), ("جمع", "جامع"),
        ("نشر", "ناشر"), ("شهد", "شاهد"), ("قتل", "قاتل"), ("رسم", "راسم"),
        ("بحث", "باحث"), ("سكن", "ساكن"), ("كشف", "كاشف"), ("نقل", "ناقل"),
    ],
    "verb_to_pass_part": [
        ("كتب", "مكتوب"), ("درس", "مدروس"), ("صنع", "مصنوع"), ("نشر", "منشور"),
        ("نقل", "منقول"), ("رسم", "مرسوم"), ("طلب", "مطلوب"), ("كشف", "مكشوف"),
        ("بحث", "مبحوث"), ("سكن", "مسكون"), ("حفظ", "محفوظ"), ("قصد", "مقصود"),
    ],
    "verb_to_place": [
        ("كتب", "مكتب"), ("صنع", "مصنع"), ("خرج", "مخرج"), ("دخل", "مدخل"),
        ("نزل", "منزل"), ("عرض", "معرض"), ("لعب", "ملعب"), ("طبخ", "مطبخ"),
        ("سكن", "مسكن"), ("حضر", "محضر"),
    ],
    "verb_to_masdar_ii": [
        ("درس", "تدريس"), ("علم", "تعليم"), ("درب", "تدريب"), ("نظم", "تنظيم"),
        ("فكر", "تفكير"), ("قسم", "تقسيم"), ("قدر", "تقدير"), ("حقق", "تحقيق"),
    ],
    "verb_to_masdar_iv": [
        ("خرج", "إخراج"), ("دخل", "إدخال"), ("نزل", "إنزال"), ("ظهر", "إظهار"),
        ("حضر", "إحضار"), ("نجز", "إنجاز"), ("عرض", "إعراض"), ("عمل", "إعمال"),
    ],
    "verb_to_form10": [
        ("خرج", "استخرج"), ("خدم", "استخدم"), ("غفر", "استغفر"), ("حسن", "استحسن"),
        ("حضر", "استحضر"), ("رجع", "استرجع"), ("عرض", "استعرض"), ("نكر", "استنكر"),
    ],
    "verb_to_faeel": [
        ("كبر", "كبير"), ("عظم", "عظيم"), ("صغر", "صغير"), ("قرب", "قريب"),
        ("بعد", "بعيد"), ("كرم", "كريم"), ("رحم", "رحيم"), ("شرف", "شريف"),
    ],
    "adj_to_comparative": [
        ("كبير", "أكبر"), ("عظم", "أعظم"), ("صغير", "أصغر"), ("قريب", "أقرب"),
        ("بعد", "أبعد"), ("قديم", "أقدم"), ("حسن", "أحسن"), ("شريف", "أشرف"),
    ],
    "act_to_pass_part": [
        ("كاتب", "مكتوب"), ("دارس", "مدروس"), ("صانع", "مصنوع"), ("ناشر", "منشور"),
        ("ناقل", "منقول"), ("راسم", "مرسوم"), ("طالب", "مطلوب"), ("كاشف", "مكشوف"),
    ],
}


def build_analogies(
    gold_dir: Path,
    seed: int = 13,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate dev and test analogy splits with stratified sampling."""
    rng = random.Random(seed)

    dev_quads: List[Dict[str, Any]] = []
    test_quads: List[Dict[str, Any]] = []

    for rel_name, pairs in RELATIONS.items():
        rel_quads: List[Dict[str, Any]] = []
        for p1, p2 in itertools.combinations(pairs, 2):
            rel_quads.append({
                "relation": rel_name,
                "wA": p1[0],
                "wB": p1[1],
                "wC": p2[0],
                "wD": p2[1],
                "question": f"{p1[0]}:{p1[1]} :: {p2[0]}:?",
                "answer": p2[1],
            })
            # Also add the reverse order C:D :: A:B
            rel_quads.append({
                "relation": rel_name,
                "wA": p2[0],
                "wB": p2[1],
                "wC": p1[0],
                "wD": p1[1],
                "question": f"{p2[0]}:{p2[1]} :: {p1[0]}:?",
                "answer": p1[1],
            })

        rng.shuffle(rel_quads)
        n_half = len(rel_quads) // 2
        dev_quads.extend(rel_quads[:n_half])
        test_quads.extend(rel_quads[n_half:])

    rng.shuffle(dev_quads)
    rng.shuffle(test_quads)

    gold_dir.mkdir(parents=True, exist_ok=True)
    dev_path = gold_dir / "analogies_dev.json"
    test_path = gold_dir / "analogies_test.json"

    with open(dev_path, "w", encoding="utf-8") as f:
        json.dump(dev_quads, f, ensure_ascii=False, indent=2)

    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_quads, f, ensure_ascii=False, indent=2)

    logging.info(
        "Built analogies: %d dev items -> %s, %d test items -> %s",
        len(dev_quads),
        dev_path,
        len(test_quads),
        test_path,
    )
    return dev_quads, test_quads


if __name__ == "__main__":
    out_dir = Path("projects/arabic-lm/data/gold")
    build_analogies(out_dir, seed=13)
