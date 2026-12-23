import json

import pytest

from llm.schemas import summarize_validity, unsupported_citations, validate_llm_output

GOOD = {"equipment_id": "C-1", "equipment_type": "air compressor", "detected_issue": "possible bearing wear",
        "sensor_risk_level": "medium", "risk_probability": 0.4,
        "relevant_evidence": ["Rising vibration may indicate bearing wear."],
        "source_references": [{"document_name": "SYNTHETIC_sample.pdf", "page_number": 2,
                               "section": "2. BEARING WEAR", "chunk_id": "s-p2-c1"}],
        "similar_incidents": [], "recommended_inspection": "Check lubrication.",
        "uncertainty": "Synthetic sample only.", "requires_human_review": True}


def test_valid_output_passes():
    r = validate_llm_output(json.dumps(GOOD))
    assert r.ok and r.parsed.sensor_risk_level.value == "medium"


def test_fenced_json_accepted():
    assert validate_llm_output("```json\n" + json.dumps(GOOD) + "\n```").ok


def test_invalid_json_detected():
    assert validate_llm_output("Sure! Here is the answer").error_type == "invalid_json"


def test_non_object_detected():
    assert validate_llm_output("[1, 2]").error_type == "not_an_object"


def test_missing_fields_named():
    bad = {k: v for k, v in GOOD.items() if k not in ("uncertainty", "detected_issue")}
    r = validate_llm_output(json.dumps(bad))
    assert not r.ok and set(r.missing_fields) == {"uncertainty", "detected_issue"}


def test_extra_field_and_bad_probability_rejected():
    assert not validate_llm_output(json.dumps({**GOOD, "shutdown_now": True})).ok
    assert not validate_llm_output(json.dumps({**GOOD, "risk_probability": 1.7})).ok


def test_evidence_without_sources_rejected():
    assert not validate_llm_output(json.dumps({**GOOD, "source_references": []})).ok


def test_hallucinated_citation_detected(sample_chunks):
    fake = dict(GOOD["source_references"][0], chunk_id="s-p9-c9")
    parsed = validate_llm_output(json.dumps({**GOOD, "source_references": [fake]})).parsed
    assert "not among retrieved chunks" in unsupported_citations(parsed, sample_chunks)[0]


def test_wrong_page_citation_detected(sample_chunks):
    c = next(c for c in sample_chunks if c.page_number == 2)
    ref = {"document_name": c.document_name, "page_number": 3, "section": c.section, "chunk_id": c.chunk_id}
    parsed = validate_llm_output(json.dumps({**GOOD, "source_references": [ref]})).parsed
    assert "does not match" in unsupported_citations(parsed, sample_chunks)[0]


def test_real_citation_accepted(sample_chunks):
    c = next(c for c in sample_chunks if c.page_number == 2)
    ref = {"document_name": c.document_name, "page_number": 2, "section": c.section, "chunk_id": c.chunk_id}
    parsed = validate_llm_output(json.dumps({**GOOD, "source_references": [ref]})).parsed
    assert unsupported_citations(parsed, sample_chunks) == []


def test_summary_rates():
    rs = [validate_llm_output(json.dumps(GOOD)), validate_llm_output("nope"),
          validate_llm_output(json.dumps({"equipment_type": "x"}))]
    s = summarize_validity(rs)
    assert s["n"] == 3 and s["schema_valid_rate"] == pytest.approx(1 / 3)
    assert s["valid_json_rate"] == pytest.approx(2 / 3) and s["missing_field_rate"] == pytest.approx(1 / 3)


def test_summary_of_nothing_raises():
    with pytest.raises(ValueError):
        summarize_validity([])
