from arsynth.clean import (
    clean_documents,
    clean_text,
    join_wrapped_lines,
    normalize_characters,
    remove_repeated_lines,
    text_stats,
)

CFG = {"min_chars": 10, "heading_max_chars": 20}


def test_diacritics_tatweel_invisible_and_presentation_forms():
    text = "كِتَـــاب\u200f ﻣﺪﻧﻬﺎ"
    assert normalize_characters(text, True, True) == "كتاب مدنها"
    assert normalize_characters("كِتَاب", False, True) == "كِتَاب"


def test_join_wrapped_lines_keeps_headings_and_sentence_ends():
    lines = [
        "لمحة طبيعية",
        "تحتل المملكة العربية السعودية القسم الأكبر من شبه",
        "الجزيرة العربية.",
        "",
        "وتتألف من سهول ضيقة.",
    ]
    assert join_wrapped_lines(lines, heading_max_chars=20) == [
        "لمحة طبيعية",
        "تحتل المملكة العربية السعودية القسم الأكبر من شبه الجزيرة العربية.",
        "وتتألف من سهول ضيقة.",
    ]


def test_remove_repeated_lines_drops_headers():
    pages = [["تقرير الوزارة", f"نص الصفحة {i}"] for i in range(4)]
    assert remove_repeated_lines(pages) == [[f"نص الصفحة {i}"] for i in range(4)]


def test_clean_text_spaces_page_numbers_and_blank_lines():
    text = "عن المملكة\n\n\n\n12\n\nساحل البحر الأحمر ( سهول تهامة ) ، تليها جبال."
    assert clean_text(text, CFG) == "عن المملكة\n\nساحل البحر الأحمر (سهول تهامة)، تليها جبال."


def test_text_stats_detects_broken_font():
    assert text_stats("الرياض")["arabic_ratio"] == 1.0
    assert text_stats("اDŽرياض")["odd_ratio"] > 0.1


def test_clean_documents_drops_bad_documents():
    docs = [
        {"source": "good.txt", "text": "الرياض هي عاصمة المملكة."},
        {"source": "english.txt", "text": "This document is in English only."},
        {"source": "broken.pdf", "text": "اDŽرياض هي عاصمة اDŽممǁكة"},
    ]
    kept = list(clean_documents(docs, CFG))
    assert [d["source"] for d in kept] == ["good.txt"]
    assert kept[0]["arabic_ratio"] == 1.0
