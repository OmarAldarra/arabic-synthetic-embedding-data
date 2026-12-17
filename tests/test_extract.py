import pytest

from arsynth.extract import (
    extract_file,
    fix_visual_arabic_line,
    iter_documents,
    make_doc_id,
)
from arsynth.jsonl import read_jsonl, write_jsonl

ARABIC = "الرياض هي عاصمة المملكة العربية السعودية وأكبر مدنها من حيث عدد السكان."


def test_txt_utf8(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text(ARABIC, encoding="utf-8")
    assert extract_file(path) == ARABIC


def test_txt_windows_arabic_encoding(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(ARABIC.encode("cp1256"))
    assert extract_file(path) == ARABIC


def test_docx_paragraphs_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph(ARABIC)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "المدينة"
    table.rows[0].cells[1].text = "الرياض"
    path = tmp_path / "a.docx"
    document.save(str(path))

    text = extract_file(path)
    assert ARABIC in text
    assert "المدينة | الرياض" in text


def test_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Page one text")
    pdf.new_page().insert_text((72, 72), "Page two text")
    path = tmp_path / "a.pdf"
    pdf.save(str(path))

    text = extract_file(path)
    assert "Page one text" in text and "Page two text" in text
    assert "\f" in text  # page break kept


def test_iter_documents_skips_bad_and_short_files(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "good.txt").write_text(ARABIC, encoding="utf-8")
    (tmp_path / "short.txt").write_text("قصير", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")

    docs = list(iter_documents(tmp_path))
    assert [d["source"] for d in docs] == ["sub/good.txt"]
    assert docs[0]["doc_id"] == make_doc_id("sub/good.txt")


def test_jsonl_round_trip_keeps_arabic(tmp_path):
    path = tmp_path / "out" / "docs.jsonl"
    records = [{"doc_id": "d1", "text": ARABIC}]
    assert write_jsonl(path, records) == 1
    assert ARABIC in path.read_text(encoding="utf-8")  # not \u0627 escapes
    assert list(read_jsonl(path)) == records


# A real line from a PDF: presentation forms and reversed word order.
VISUAL_LINE = "ﻣﺪﻧﻬﺎ. ﻭﺃﻛﺒﺮ ﻋﺎﺻﻤﺔ ﻫﻲ ﺍﻟﺮﻳﺎﺽ"


def test_fix_visual_arabic_line():
    assert fix_visual_arabic_line(VISUAL_LINE) == "الرياض هي عاصمة وأكبر مدنها."


def test_fix_visual_leaves_normal_text_alone():
    assert fix_visual_arabic_line(ARABIC) == ARABIC  # auto: no presentation forms
    assert fix_visual_arabic_line(VISUAL_LINE, mode="off") == VISUAL_LINE


def test_fix_visual_brackets_and_punctuation():
    # Visual order as stored in a real PDF: brackets mirrored, commas before words.
    visual = "سلاسل ،الشرق نحو ، تليها ،تهامة( )سهول"
    expected = "(سهول تهامة)، تليها ، نحو الشرق، سلاسل"
    assert fix_visual_arabic_line(visual, mode="on") == expected
