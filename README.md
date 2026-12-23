# Industrial Maintenance Intelligence Assistant

**Live Demo (Vercel Preview):** https://industrial-ml-assistant.vercel.app

Decision-support prototype combining:

- **PDF Ingestion & Page-Exact Chunking** (`ingestion/`) — PyMuPDF extraction with per-page quality flags, section heading detection, and duplicate removal.
- **Hybrid Retrieval & RAG Pipeline** (`retrieval/`, `llm/`) — V0 (BM25 keyword baseline), V1 (BM25 + structured LLM output + citation check), and V2 (regex guardrails + BM25/TF-IDF RRF hybrid retrieval + query-coverage evidence gate + strict citation verification).
- **Security Guardrails & Observability** (`security/`, `observability/`) — prompt-injection and unsafe-action screening, retrieved-chunk quarantine, and JSONL call tracing without leaking error messages or secrets.
- **Sensor ML Risk Tool** (`ml/`, `tools/equipment_risk.py`) — air-compressor bearing-fault classifier (logistic regression vs. random forest evaluated on both shuffled 5-fold and contiguous 5-block CV).
- **Incident Search Tool** (`tools/incident_search.py`) — read-only BM25 search restricted to `incident_report` chunks with quarantine filtering.
- **Streamlit Demo UI** (`app.py`) — interactive assistant, equipment-risk predictor, and evaluation summary viewer.

> **Decision support only.** A human engineer makes every maintenance decision. The system never shuts down or modifies equipment.

## Project Layout

```text
app.py                          # Streamlit demo app
ingestion/                      # PDF parser & page-exact chunker
retrieval/                      # BM25 (V0) and BM25 + TF-IDF RRF hybrid (V2)
llm/                            # Pydantic schemas, OpenAI-compatible client (with MOCK fallback), RAG pipeline
security/                       # Regex query guardrails & chunk quarantine
observability/                  # JSONL tracing helper
tools/                          # Incident search & bearing-fault risk tools
evaluation/                     # Retrieval metrics (Recall@1/3/5, MRR)
ml/                             # Training script & saved model artifacts
scripts/                        # Sample PDF builder, ingestion, golden set & evaluation runners
tests/                          # Pytest test suite
data/                           # Raw CSV, source manifest, golden set, processed chunks
reports/                        # Audit notes, ML metrics & evaluation outputs
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux
pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` and configure any OpenAI-compatible provider (e.g., Groq or OpenRouter). Without `.env`, the app runs a clearly labelled deterministic **MOCK** extractive stand-in so the pipeline can still be tested offline.

```env
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=your-model-name
LLM_API_KEY=your-api-key
```

Never commit `.env` or API keys to Git.

## Quick Start

1. **Generate the synthetic sample PDF and index it** (runs out of the box):
   ```bash
   python -m scripts.make_sample_doc
   python -m scripts.ingest_documents
   ```

2. **Train the bearing-fault classifier**:
   ```bash
   python ml/train.py
   ```

3. **Run the test suite**:
   ```bash
   python -m pytest -v
   ```

4. **Launch the Streamlit app**:
   ```bash
   python -m streamlit run app.py
   ```

## Full Golden-Set Evaluation (Optional)

The original five external reference PDFs listed in `data/source_manifest.json` are **not** bundled in this repository:

- `cast-resin-transformer-installation-manual.pdf`
- `pneumatic-pump-maintenance-and-troubleshooting-guide-v1-6.pdf`
- `pipe_opening_safety_bulletin__july_2004_.pdf`
- `CSB-Guide.pdf`
- `V2I5P114_IJSATE0525123.pdf`

To reproduce `reports/evaluation/results.json` from scratch, place those PDFs in `data/raw/`, then run:

```bash
python -m scripts.ingest_documents
python -m scripts.build_golden_set
python -m scripts.run_evaluation
```

Previously recorded evaluation outputs (using `MOCK/mock-extractive` and AI-drafted unreviewed labels) are preserved in `reports/evaluation/`.

## Current Bearing-Fault ML Metrics

Dataset: `data/raw/air_compressor.csv` (1000 rows, 200 positive `bearings != Ok`).

| Model | F1 (shuffled 5-fold) | Recall (shuffled) | F1 (contiguous 5-block) | Recall (contiguous) |
|---|---:|---:|---:|---:|
| Majority baseline | 0.000 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.980 | 1.000 | 0.830 | 1.000 |
| Random forest | 0.935 | 0.965 | 0.476 | 0.415 |
