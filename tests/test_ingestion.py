import pymupdf
import pytest

from ingestion.chunking import chunk_pages
from ingestion.pdf_parser import PDFParseError, parse_pdf


def test_parse_keeps_page_numbers(sample_pdf):
    assert [p.page_number for p in parse_pdf(sample_pdf)] == [1, 2, 3]


def test_missing_file_raises(tmp_path):
    with pytest.raises(PDFParseError):
        parse_pdf(tmp_path / "nope.pdf")


def test_zero_byte_file_raises(tmp_path):
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")
    with pytest.raises(PDFParseError):
        parse_pdf(f)


def test_corrupted_file_raises(tmp_path):
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"this is not a pdf at all")
    with pytest.raises(PDFParseError):
        parse_pdf(f)


def _blank_pdf(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    f = tmp_path / "blank.pdf"
    doc.save(f)
    return f


def test_blank_page_flagged_not_crashing(tmp_path):
    pages = parse_pdf(_blank_pdf(tmp_path))
    assert pages[0].warnings


def test_empty_document_gives_zero_chunks(tmp_path):
    chunks, _ = chunk_pages(parse_pdf(_blank_pdf(tmp_path)), document_id="b", document_name="b.pdf",
                            document_type="test")
    assert chunks == []


def test_chunk_metadata_complete_and_page_exact(sample_chunks):
    for c in sample_chunks:
        assert c.document_id and c.document_name and c.chunk_id and c.extracted_text
        assert c.page_number in (1, 2, 3)
    bearing = [c for c in sample_chunks if "bearing" in c.extracted_text.lower()]
    assert bearing and all(c.page_number == 2 and c.section == "2. BEARING WEAR" for c in bearing)


def test_chunk_ids_unique(sample_chunks):
    ids = [c.chunk_id for c in sample_chunks]
    assert len(ids) == len(set(ids))


def test_duplicate_chunks_dropped(sample_pdf):
    pages = parse_pdf(sample_pdf)
    chunks, stats = chunk_pages(pages + [pages[1]], document_id="s", document_name="s.pdf", document_type="t")
    assert stats["duplicates_dropped"] >= 1
    assert len({c.extracted_text for c in chunks}) == len(chunks)
