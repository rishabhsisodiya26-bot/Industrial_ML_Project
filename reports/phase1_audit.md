# Phase 1: requirement audit and progress log (16 Dec 2026)

## Environment (Claude's sandbox, not your computer)
Python 3.12.3, scikit-learn, python-pptx. PyMuPDF, Pydantic, Streamlit, BM25 not seen installed.
GitHub is reachable; huggingface.co and csb.gov gave no response, so no embedding model or CSB PDFs here.
No course LLM endpoint or key.

## Requirement matrix (grading criteria)
| Criterion | Code | Evidence needed | Slide | Status / gap |
|---|---|---|---|---|
| 1 LLM + structured output | llm/schemas.py, generator.py | validity rates, 4-way comparison | 4, 8 | Not implemented |
| 2 Data, golden set, evals | data/golden_set, evaluation/ | V0/V1/V2 on 50 queries, judge, errors | 10, 11 | Not implemented; needs your review |
| 3 Documents | ingestion/ | parsing quality, page metadata | 5, 7 | Needs PDFs |
| 4 Search/RAG | retrieval/ | Recall@1/3/5, MRR, citations, refusal | 7, 11 | Not implemented |
| 5 Tools/agents | tools/ | contracts, tests | 8 | Not implemented; incident data too small |
| 6 LLMOps | observability/ | traces, latency, cost | 13 | Not implemented; real calls need endpoint |
| 7 Security | security/ | threat model, before/after | 12 | Not implemented |
| 8 Presentation/defence | presentation/, reports/ | PPTX, PDF, script, 40 Q&A, demo | all | Not implemented |
| Sensor ML | ml/train.py | reports/ml_metrics.json | 9 | Cross-validation run; model not saved, more metrics pending |

## Data manifest
- IBM/FailureSensorIQ @ 5c8e933 (repo licence: CC BY 4.0). Used: kaggle/air_compressor/data.csv, 1000 rows.
  Origin: https://www.kaggle.com/datasets/afumetto/predictive-maintenance-dataset-air-compressor
  TO VERIFY: Kaggle licence, and whether readings are measured or simulated.
- IBM/AssetOpsBench @ 7f1c092 (Apache 2.0). Work-order and catalog CSVs are only a few lines each.

## First result: bearing-fault detection (200 of 1000 positive)
| Model | F1 shuffled | F1 contiguous blocks |
|---|---|---|
| Majority class | 0.000 | 0.000 |
| Logistic regression | 0.980 | 0.830 |
| Random forest | 0.935 | 0.476 |

Shuffled splits look optimistic, probably because neighbouring rows are alike (not yet proven).
Logistic regression beats random forest on both, so it is the current choice.

## Next action
Phase 3-5: foundation, PDF ingestion with page metadata, BM25 (V0), output schema, tests.

## Progress log, update 2 (tests run in Claude's sandbox)
Done: ingestion/ (PyMuPDF parser, page-exact chunking, duplicate removal), retrieval/bm25_retriever.py (V0),
llm/schemas.py (Pydantic contract, validity metrics, citation check), 26 pytest tests.
Not done: table extraction, OCR, embeddings (huggingface.co unreachable here), V1/V2, tools, golden set,
security, LLMOps tracing, app, report, slides. The only PDF so far is a SYNTHETIC test document.
Run: python -m pytest -q | python -m scripts.make_sample_doc | python -m scripts.ingest_documents
