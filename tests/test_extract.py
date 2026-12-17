import pytest

from arsynth.extract import (
    extract_file,
    iter_documents,
    line_from_chars,
    make_doc_id,
    visual_to_logical,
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


def test_title_from_file_name(tmp_path):
    (tmp_path / "مخطط_صندوق_(إحصاء_وصفي).txt").write_text(ARABIC, encoding="utf-8")
    assert next(iter_documents(tmp_path))["title"] == "مخطط صندوق (إحصاء وصفي)"


def test_jsonl_round_trip_keeps_arabic(tmp_path):
    path = tmp_path / "out" / "docs.jsonl"
    records = [{"doc_id": "d1", "text": ARABIC}]
    assert write_jsonl(path, records) == 1
    assert ARABIC in path.read_text(encoding="utf-8")  # not \u0627 escapes
    assert list(read_jsonl(path)) == records


# Lines as stored by a real Arabic PDF (visual order: drawn left to right).


def test_visual_to_logical_numbers_and_brackets():
    visual = "نم %90) طسولا يف ةيرخص"
    assert visual_to_logical(visual) == "صخرية في الوسط (90% من"


def test_visual_to_logical_lam_alef_ligature():
    visual = "ﺮﺒﻛﻷﺍ ﻢﺴﻘﻟﺍ"  # presentation forms, ﻷ is one glyph
    assert visual_to_logical(visual) == "القسم الأكبر"


def test_line_from_chars_orders_by_position_and_adds_gap_spaces():
    def char(c, x0):
        return {"c": c, "bbox": (x0, 0, x0 + 5, 10)}

    # Stored out of order, with a gap (no space glyph) between x=10 and x=30.
    chars = [char("c", 30), char("a", 0), char("d", 35), char("b", 5)]
    assert line_from_chars(chars) == "ab cd"
