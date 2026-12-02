"""
Readable View and Rendering Engine for Arabic Paragraph Stores (Task 19 Step S3).

Transforms structured ParagraphStore records into clear, plain Arabic + English
human-readable text:
  e.g.:
    حدث: كتبَ (ك ت ب) · الفاعل: الطالبُ · المفعول به: الدرسَ
    وصف: المبتدأ: الجامعةُ · الخبر: قديمةٌ
    كيان: الطالب (جذر: ط.ل.ب) · معرفة · م/مفرد · مرات الورود: 2
    رابط: ev_2 ──(and)──> ev_1

Generates `data/gold/store_review_ismail.tsv` for 40 paragraphs (20 PADT, 20 wiki).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from store.schema import (
    DescriptionRecord,
    EntityRecord,
    EventRecord,
    LinkRecord,
    ParagraphStore,
)

logger = logging.getLogger("store_render")


def render_slot_mention(m: Optional[SlotEntityMention]) -> str:
    """
    Renders structured noun phrases, e.g.:
      "رئيس الوزراء (رئيس + إضافة: الوزراء)"
      "منظمة الصحة العالمية (منظمة + إضافة: الصحة + نعت: العالمية ← منظمة)"
    """
    if not m:
        return "مستتر / غير مذكور (unexpressed)"
    if m.pronoun:
        prn_type = m.pronoun.get("pronoun", "")
        if prn_type == "hidden":
            per = m.pronoun.get("person", "")
            gen = m.pronoun.get("gender", "")
            num = m.pronoun.get("number", "")
            return f"ضمير مستتر ({per}/{gen}/{num})"
        return f"ضمير ({prn_type})"
    if m.parts:
        type_ar_map = {
            "idafa": "إضافة",
            "naat": "نعت",
            "atf": "عطف",
            "badal": "بدل",
            "number": "عدد",
        }
        parts_strs = []
        for p in m.parts:
            p_type = type_ar_map.get(p.get("type"), p.get("type"))
            p_surf = p.get("surface", "")
            p_target = p.get("target")
            if p_target:
                parts_strs.append(f"{p_type}: {p_surf} ← {p_target}")
            else:
                parts_strs.append(f"{p_type}: {p_surf}")
        return f"{m.span} ({m.head} + {' + '.join(parts_strs)})"
    return m.surface


def render_event(e: EventRecord) -> str:
    parts: List[str] = []
    root_str = f"({e.verb.root})" if e.verb.root else ""
    verb_info = f"{e.verb.surface} {root_str}".strip()
    parts.append(f"حدث [{e.id}]: {verb_info}")

    voice_str = "مبني للمجهول (passive)" if e.verb.voice == "passive" else "مبني للمعلوم (active)"
    parts.append(f"صيغة: {voice_str}")

    if e.verb.voice != "passive":
        doer_str = render_slot_mention(e.doer)
        parts.append(f"الفاعل (doer): {doer_str}")

    if e.receiver:
        rec_label = "المفعول به (receiver)" if e.verb.voice != "passive" else "نائب الفاعل (receiver)"
        parts.append(f"{rec_label}: {render_slot_mention(e.receiver)}")

    if e.other_slots:
        slots_str = " · ".join(f"{s.grammar_role} ({s.meaning_role}): {render_slot_mention(s)}" for s in e.other_slots)
        parts.append(f"المتممات: {slots_str}")

    return " · ".join(parts)


def render_description(d: DescriptionRecord) -> str:
    parts: List[str] = [f"وصف [{d.id}]:"]
    if d.opener:
        parts.append(f"أداة: {d.opener.get('surface', d.opener.get('lemma', ''))}")

    mub_str = render_slot_mention(d.mubtada)
    parts.append(f"المبتدأ (topic): {mub_str}")

    khab_data = d.khabar or {}
    if khab_data.get("type") == "event_ref":
        khab_str = f"جملة فعلية (حدث {khab_data.get('event_id')})"
    else:
        khab_str = khab_data.get("surface", "خبر")
    parts.append(f"الخبر (predicate): {khab_str}")

    return " · ".join(parts)


def render_entity(ent: EntityRecord) -> str:
    root_str = f"جذر: {ent.root}" if ent.root else "بدون جذر"
    lemma_str = f"معجم: {ent.lemma}" if ent.lemma else ""
    features_str = f"{ent.definiteness} · {ent.gender}/{ent.number}"
    mentions_count = len(ent.mentions)
    return f"كيان [{ent.id}]: {ent.head_word} ({root_str} · {lemma_str}) · {features_str} · مرات الورود: {mentions_count}"


def render_link(l: LinkRecord) -> str:
    type_ar_map = {
        "and": "عطف (و)",
        "so": "عطف تعقيبي (فـ)",
        "then": "عطف تراخي (ثم)",
        "khabar_of": "خبر لمبتدأ",
        "relative": "صلة موصول (الذي/التي)",
        "pronoun": "عائدية ضمير",
    }
    type_desc = type_ar_map.get(l.type, l.type)
    return f"رابط [{l.id}]: {l.from_id} ──({l.type}: {type_desc})──> {l.to_id}"


def render_paragraph_store(store: ParagraphStore) -> str:
    """
    Renders a ParagraphStore into plain human-readable Arabic and English lines.
    """
    lines: List[str] = []
    lines.append(f"=== فقرة: {store.id} ===")
    lines.append(f"النص: {store.text}")

    if store.events:
        lines.append("\nالأحداث (Events):")
        for e in store.events:
            lines.append(f"  • {render_event(e)}")

    if store.descriptions:
        lines.append("\nالأوصاف (Descriptions):")
        for d in store.descriptions:
            lines.append(f"  • {render_description(d)}")

    if store.entities:
        lines.append("\nالكيانات (Entities):")
        for ent in store.entities:
            lines.append(f"  • {render_entity(ent)}")

    if store.links:
        lines.append("\nالروابط (Links):")
        for l in store.links:
            lines.append(f"  • {render_link(l)}")

    if store.undecided:
        undecided_surfs = [u.get("surface", "") for u in store.undecided if u.get("surface")]
        if undecided_surfs:
            lines.append(f"\nغير محدد (Undecided): {', '.join(undecided_surfs)}")

    return "\n".join(lines)


def export_store_review_sheet(
    padt_stores: List[ParagraphStore],
    wiki_stores: List[ParagraphStore],
    out_tsv_path: Path,
    num_padt: int = 20,
    num_wiki: int = 20,
) -> None:
    """
    Exports 40 paragraphs (20 PADT dev, 20 wiki) into data/gold/store_review_ismail.tsv.
    """
    headers = [
        "id", "source", "paragraph_id", "arabic_text", "rendered_store",
        "events_count", "desc_count", "entities_count", "links_count",
        "ismail_ok", "ismail_note"
    ]
    selected_padt = padt_stores[:num_padt]
    selected_wiki = wiki_stores[:num_wiki]

    out_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(headers)
        row_id = 1
        for s in selected_padt:
            rendered = render_paragraph_store(s)
            rendered_single_line = rendered.replace("\r\n", " \\n ").replace("\n", " \\n ")
            writer.writerow([
                row_id,
                "PADT",
                s.id,
                s.text,
                rendered_single_line,
                len(s.events),
                len(s.descriptions),
                len(s.entities),
                len(s.links),
                "",  # ismail_ok
                "",  # ismail_note
            ])
            row_id += 1

        for s in selected_wiki:
            rendered = render_paragraph_store(s)
            rendered_single_line = rendered.replace("\r\n", " \\n ").replace("\n", " \\n ")
            writer.writerow([
                row_id,
                "Wiki",
                s.id,
                s.text,
                rendered_single_line,
                len(s.events),
                len(s.descriptions),
                len(s.entities),
                len(s.links),
                "",  # ismail_ok
                "",  # ismail_note
            ])
            row_id += 1

    logger.info("Saved 40 review paragraphs to %s", out_tsv_path)
