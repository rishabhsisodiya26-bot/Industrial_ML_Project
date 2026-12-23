"""Structured-output contract for the assistant plus validation and citation checks."""
import json
import re
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    unknown = "unknown"


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_name: str
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    chunk_id: str


class MaintenanceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment_id: str | None = None
    equipment_type: str
    detected_issue: str
    sensor_risk_level: RiskLevel
    risk_probability: float | None = Field(default=None, ge=0, le=1)
    relevant_evidence: list[str]
    source_references: list[SourceRef]
    similar_incidents: list[str]
    recommended_inspection: str
    uncertainty: str
    requires_human_review: bool

    @model_validator(mode="after")
    def evidence_needs_sources(self):
        if self.relevant_evidence and not self.source_references:
            raise ValueError("relevant_evidence given without source_references")
        return self


@dataclass
class ValidationResult:
    ok: bool
    parsed: MaintenanceResponse | None = None
    error_type: str | None = None  # invalid_json | not_an_object | schema_violation
    missing_fields: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_llm_output(raw: str) -> ValidationResult:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return ValidationResult(False, error_type="invalid_json", errors=[str(exc)])
    if not isinstance(data, dict):
        return ValidationResult(False, error_type="not_an_object", errors=["top level is not an object"])
    try:
        return ValidationResult(True, parsed=MaintenanceResponse.model_validate(data))
    except ValidationError as exc:
        missing = [str(e["loc"][0]) for e in exc.errors() if e["type"] == "missing"]
        return ValidationResult(False, error_type="schema_violation", missing_fields=missing,
                                errors=[f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()])


def summarize_validity(results: list[ValidationResult]) -> dict:
    n = len(results)
    if n == 0:
        raise ValueError("no results to summarise")
    bad_json = sum(r.error_type in ("invalid_json", "not_an_object") for r in results)
    return {"n": n, "valid_json_rate": 1 - bad_json / n,
            "schema_valid_rate": sum(r.ok for r in results) / n,
            "missing_field_rate": sum(bool(r.missing_fields) for r in results) / n,
            "invalid_output_rate": sum(not r.ok for r in results) / n}


def unsupported_citations(response: MaintenanceResponse, retrieved) -> list[str]:
    """Citations that do not match any retrieved chunk (hallucinated or altered)."""
    by_id = {c.chunk_id: c for c in retrieved}
    problems = []
    for ref in response.source_references:
        chunk = by_id.get(ref.chunk_id)
        if chunk is None:
            problems.append(f"{ref.chunk_id}: not among retrieved chunks")
        elif (ref.document_name, ref.page_number) != (chunk.document_name, chunk.page_number):
            problems.append(f"{ref.chunk_id}: document/page does not match the chunk")
    return problems
