"""Split parsed pages into chunks. A chunk never crosses a page, so page_number is exact."""
import hashlib
import re

from pydantic import BaseModel

from ingestion.pdf_parser import ParsedPage

# "3. BEARING WEAR", "3.2 Bearing wear" (no full stop inside) or an ALL-CAPS line
HEADING = re.compile(r"^(\d+(\.\d+)*\.?\s+[A-Z][^.]{1,60}|[A-Z][A-Z0-9 \-/&]{4,60})$")


class Chunk(BaseModel):
    document_id: str
    document_name: str
    source_url: str | None = None
    section: str | None = None
    page_number: int
    chunk_id: str
    document_type: str
    extracted_text: str
    is_synthetic: bool = False


def chunk_pages(pages: list[ParsedPage], *, document_id: str, document_name: str,
                document_type: str, source_url: str | None = None,
                is_synthetic: bool = False, max_chars: int = 800):
    """Return (chunks, stats). Exact duplicate chunks are dropped and counted."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    stats = {"duplicates_dropped": 0}
    section = None

    def add(page_no, counter, lines):
        text = " ".join(line.strip() for line in lines).strip()
        if not text:
            return
        key = hashlib.sha1(re.sub(r"\s+", " ", text.lower()).encode()).hexdigest()
        if key in seen:
            stats["duplicates_dropped"] += 1
            return
        seen.add(key)
        counter[0] += 1
        chunks.append(Chunk(document_id=document_id, document_name=document_name,
                            source_url=source_url, section=section, page_number=page_no,
                            chunk_id=f"{document_id}-p{page_no}-c{counter[0]}",
                            document_type=document_type, extracted_text=text,
                            is_synthetic=is_synthetic))

    for page in pages:
        buf, counter = [], [0]
        for line in page.text.splitlines():
            if not line.strip():
                continue
            if len(line) < 90 and HEADING.match(line.strip()):
                add(page.page_number, counter, buf)
                buf, section = [], line.strip()
                continue
            buf.append(line)
            if sum(len(x) for x in buf) > max_chars:
                add(page.page_number, counter, buf)
                buf = []
        add(page.page_number, counter, buf)
    return chunks, stats
