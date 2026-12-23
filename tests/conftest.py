import pytest

from ingestion.chunking import chunk_pages
from ingestion.pdf_parser import parse_pdf
from scripts.make_sample_doc import build


@pytest.fixture
def sample_pdf(tmp_path):
    return build(tmp_path / "SYNTHETIC_sample.pdf")


@pytest.fixture
def sample_chunks(sample_pdf):
    chunks, _ = chunk_pages(parse_pdf(sample_pdf), document_id="s", document_name="SYNTHETIC_sample.pdf",
                            document_type="synthetic_sample_manual", is_synthetic=True)
    return chunks
