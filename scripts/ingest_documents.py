"""Parse every PDF in data/raw into data/processed/chunks.jsonl + parse_report.json.
Run from the project root: python -m scripts.ingest_documents"""
import json
import logging
from pathlib import Path

from ingestion.chunking import chunk_pages
from ingestion.pdf_parser import PDFParseError, parse_pdf

log = logging.getLogger("ingest")


def main(raw=Path("data/raw"), out=Path("data/processed")):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest_path = Path("data/source_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    out.mkdir(parents=True, exist_ok=True)
    all_chunks, report = [], {}
    for pdf in sorted(raw.glob("*.pdf")):
        meta = manifest.get(pdf.name, {})
        try:
            pages = parse_pdf(pdf)
        except PDFParseError as exc:
            log.error("FAILED %s", exc)
            report[pdf.name] = {"status": "failed", "error": str(exc)}
            continue
        chunks, stats = chunk_pages(
            pages, document_id=pdf.stem, document_name=pdf.name,
            document_type=meta.get("document_type", "unknown"), source_url=meta.get("url"),
            is_synthetic=meta.get("synthetic", "SYNTHETIC" in pdf.name))
        all_chunks += chunks
        report[pdf.name] = {"status": "ok", "pages": len(pages),
                            "pages_with_warnings": [p.page_number for p in pages if p.warnings],
                            "chunks": len(chunks), **stats}
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(c.model_dump_json() + "\n")
    (out / "parse_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("%d chunks from %d files", len(all_chunks), len(report))


if __name__ == "__main__":
    main()
