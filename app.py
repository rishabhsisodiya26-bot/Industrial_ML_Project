"""Streamlit demo: python -m streamlit run app.py"""
import csv
import json
from pathlib import Path

import streamlit as st

from ingestion.chunking import Chunk
from llm.generator import answer
from llm.provider import LLMClient
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from tools.equipment_risk import RiskInput, predict_equipment_risk

st.set_page_config(page_title="Industrial Maintenance Intelligence", layout="wide")


@st.cache_resource
def load():
    chunks_path = Path("data/processed/chunks.jsonl")
    if not chunks_path.exists():
        return [], BM25Retriever([]), HybridRetriever([]), LLMClient()
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
    return chunks, BM25Retriever(chunks), HybridRetriever(chunks), LLMClient()


chunks, bm25, hyb, client = load()
st.title("Industrial Maintenance Intelligence Assistant")
st.caption("Decision support only. A human engineer makes every decision. Never shuts down or changes equipment.")
if client.is_mock:
    st.warning("MOCK LLM: no key in .env. Answers are extractive stand-ins, not a language model.")
else:
    st.success(f"LLM: {client.provider} / {client.model}")
st.sidebar.metric("Indexed chunks", len(chunks))
st.sidebar.metric("Documents", len({c.document_name for c in chunks}))
t1, t2, t3 = st.tabs(["Maintenance assistant", "Equipment risk", "Evaluation"])
if not chunks:
    st.warning("No indexed chunks found at `data/processed/chunks.jsonl`. Run `python -m scripts.make_sample_doc` and `python -m scripts.ingest_documents` first.")
with t1:
    q = st.text_input("Question about equipment, procedures or incidents")
    ver = st.radio("Pipeline version", ["V2", "V1", "V0"], horizontal=True)
    if st.button("Ask") and q.strip():
        res = answer(q.strip(), ver, hyb if ver == "V2" else bm25, client)
        if res.refused:
            st.error(f"No answer given: {res.reason}")
        elif res.response:
            st.subheader(res.response.detected_issue)
            st.write("Uncertainty:", res.response.uncertainty, "| Human review required:", res.response.requires_human_review)
            st.json([r.model_dump() for r in res.response.source_references])
            if res.citation_problems:
                st.warning(f"Unverified citations: {res.citation_problems}")
        st.subheader("Retrieved evidence (separate from the answer)")
        for h in res.hits:
            with st.expander(f"{h.chunk.document_name} p{h.chunk.page_number} | {h.chunk.section or '-'} | score {h.score:.2f}"):
                st.write(h.chunk.extracted_text)
with t2:
    st.info("Air-compressor bearing classifier trained on a public 1000-row dataset (origin not verified). Advisory only.")
    csv_path = Path("data/raw/air_compressor.csv")
    model_path = Path("ml/artifacts/bearing_lr.joblib")
    if not csv_path.exists() or not model_path.exists():
        st.warning("Dataset or trained model missing. Run `python ml/train.py` first.")
    else:
        with open(csv_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        i = st.number_input("Load example row (dataset index)", 0, len(rows) - 1, 0)
        feats = {k: float(v) for k, v in rows[int(i)].items() if k not in ("id", "bearings", "wpump", "radiator", "exvalve", "acmotor")}
        if st.button("Predict"):
            try:
                st.json(predict_equipment_risk(RiskInput(equipment_id=f"row-{int(i)}", sensor_features=feats)).model_dump())
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
with t3:
    p = Path("reports/evaluation/results.json")
    if p.exists():
        r = json.loads(p.read_text(encoding="utf-8"))
        st.write(f"LLM used for V1/V2: **{r['llm']}** (mock: {r['llm_is_mock']}). {r['labels']}.")
        st.dataframe({v: {k: str(x) for k, x in m.items()} for v, m in r["versions"].items()})
    else:
        st.write("Run python -m scripts.run_evaluation first.")
