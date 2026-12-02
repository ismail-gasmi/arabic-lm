"""
Unit tests for FrameQAStore (Task 13 Step W4).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest
from structure.frame import ClauseFrame, WordRecord
from generate.qa_store import FrameQAStore, QUESTION_SLOT_MAP


def test_question_parsing():
    q1 = "من كتب الدرس؟"
    p1 = FrameQAStore.parse_question(q1)
    assert p1["question_word"] == "من"
    assert "فاعل" in p1["target_slots"]

    q2 = "ماذا كتب الطالب؟"
    p2 = FrameQAStore.parse_question(q2)
    assert p2["question_word"] == "ماذا"
    assert "مفعول به" in p2["target_slots"]

    q3 = "أين ذهب المعلم؟"
    p3 = FrameQAStore.parse_question(q3)
    assert p3["question_word"] == "أين"
    assert "جار ومجرور" in p3["target_slots"] or "ظرف" in p3["target_slots"]

    q4 = "متى حضر الضيف؟"
    p4 = FrameQAStore.parse_question(q4)
    assert p4["question_word"] == "متى"
    assert "ظرف" in p4["target_slots"]

    q5 = "هل كتب الطالب الدرس؟"
    p5 = FrameQAStore.parse_question(q5)
    assert p5["question_word"] == "هل"
    assert "_yes_no_" in p5["target_slots"]


def test_qa_store_indexing_and_retrieval():
    store = FrameQAStore()

    # Frame 1: كتب الطالبُ الدرسَ
    words1 = [
        WordRecord(surface="كتب", role="فعل", root="ك.ت.ب"),
        WordRecord(surface="الطالب", role="فاعل", root="ط.ل.ب"),
        WordRecord(surface="الدرس", role="مفعول به", root="د.ر.س"),
    ]
    frame1 = ClauseFrame(
        id="frame_1",
        type="فعلية",
        words=words1,
        slots={
            "فعل": [words1[0]],
            "فاعل": [words1[1]],
            "مفعول به": [words1[2]],
        },
    )

    # Frame 2: قرأ الأستاذُ الكتابَ في المكتبةِ
    words2 = [
        WordRecord(surface="قرأ", role="فعل", root="ق.ر.أ"),
        WordRecord(surface="الأستاذ", role="فاعل", root="أ.س.ت.ذ"),
        WordRecord(surface="الكتاب", role="مفعول به", root="ك.ت.ب"),
        WordRecord(surface="في", role="حرف جر"),
        WordRecord(surface="المكتبة", role="مجرور", root="ك.ت.ب"),
    ]
    frame2 = ClauseFrame(
        id="frame_2",
        type="فعلية",
        words=words2,
        slots={
            "فعل": [words2[0]],
            "فاعل": [words2[1]],
            "مفعول به": [words2[2]],
            "جار ومجرور": [words2[3], words2[4]],
        },
    )

    store.add_frame("f1", frame1, raw_text="كتب الطالب الدرس")
    store.add_frame("f2", frame2, raw_text="قرأ الأستاذ الكتاب في المكتبة")

    # Q1: ماذا كتب الطالب؟ -> should retrieve f1 and answer "الدرس"
    ans1 = store.answer_question("ماذا كتب الطالب؟", retrieval_method="frame")
    assert ans1["retrieved_fid"] == "f1"
    assert ans1["target_slot"] == "مفعول به"
    assert "الدرس" in ans1["answer_phrase"]

    # Q2: من قرأ الكتاب؟ -> should retrieve f2 and answer "الأستاذ"
    ans2 = store.answer_question("من قرأ الكتاب؟", retrieval_method="frame")
    assert ans2["retrieved_fid"] == "f2"
    assert ans2["target_slot"] == "فاعل"
    assert "الأستاذ" in ans2["answer_phrase"]

    # Q3: أين قرأ الأستاذ الكتاب؟ -> should retrieve f2 and answer "في المكتبة"
    ans3 = store.answer_question("أين قرأ الأستاذ الكتاب؟", retrieval_method="frame")
    assert ans3["retrieved_fid"] == "f2"
    assert "المكتبة" in ans3["answer_phrase"]
