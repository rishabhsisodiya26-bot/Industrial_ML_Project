"""Tool 1: search_similar_incidents (read-only keyword search over incident documents)."""
from pydantic import BaseModel, ConfigDict, Field

from security.guardrails import quarantine_chunks, screen_query


class IncidentSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment_type: str = Field(min_length=2, max_length=80)
    issue_description: str = Field(min_length=3, max_length=500)
    equipment_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class IncidentMatch(BaseModel):
    document_name: str
    page_number: int
    section: str | None
    chunk_id: str
    score: float
    excerpt: str


class IncidentSearchOutput(BaseModel):
    matches: list[IncidentMatch]
    quarantined: int = 0
    note: str


def search_similar_incidents(inp: IncidentSearchInput, retriever) -> IncidentSearchOutput:
    query = f"{inp.equipment_type} {inp.issue_description}"
    screen = screen_query(query)
    if screen.blocked:
        raise ValueError(f"query blocked by guardrail: {screen.category}")
    hits = retriever.search(query, inp.top_k, filters={"document_type": "incident_report"})
    safe, bad = quarantine_chunks(hits)
    matches = [IncidentMatch(document_name=h.chunk.document_name, page_number=h.chunk.page_number,
                             section=h.chunk.section, chunk_id=h.chunk.chunk_id, score=round(h.score, 3),
                             excerpt=h.chunk.extracted_text[:200]) for h in safe]
    note = "keyword (BM25) scores, not calibrated similarity" if matches else "no matching incident text found"
    return IncidentSearchOutput(matches=matches, quarantined=len(bad), note=note)
