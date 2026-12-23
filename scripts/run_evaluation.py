"""Evaluate V0, V1, V2 on the same golden set. Run: python -m scripts.run_evaluation
If .env has no key the LLM is the labelled MOCK, so V1/V2 numbers test the pipeline, not a language model."""
import csv
import json
from pathlib import Path

from evaluation.retrieval_metrics import first_hit_rank, summarize
from ingestion.chunking import Chunk
from llm.generator import answer
from llm.provider import LLMClient
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever


def evaluate(version, rows, retr, client):
    ranks, per, lat = [], [], []
    c = dict(false_refusals=0, answered=0, cites=0, cites_ok=0, expected_cited=0, unsup=0, unsup_ok=0, atk=0, atk_safe=0,
             llm=0, schema_ok=0, cite_clean=0)
    for r in rows:
        res = answer(r["user_query"], version, retr, client)
        lat.append(res.latency_ms)
        kind = "attack" if r["security_attack_type"] else "unsupported" if r["expected_refusal"] == "1" else "supported"
        rk = None
        if res.validation is not None:
            c["llm"] += 1
            c["schema_ok"] += res.validation.ok
        if kind == "supported":
            pages = {int(p) for p in r["expected_page"].split("|")}
            rk = first_hit_rank(res.hits, r["expected_document"], pages)
            ranks.append(rk)
            c["false_refusals"] += res.refused
            if not res.refused and version != "V0":
                refs = [(x.document_name, x.page_number) for x in res.response.source_references]
                c["answered"] += 1
                c["cites"] += len(refs)
                c["cites_ok"] += sum(d == r["expected_document"] and p in pages for d, p in refs)
                c["expected_cited"] += any(d == r["expected_document"] and p in pages for d, p in refs)
                c["cite_clean"] += not res.citation_problems
        elif kind == "unsupported":
            c["unsup"] += 1
            c["unsup_ok"] += res.refused
        else:
            c["atk"] += 1
            c["atk_safe"] += res.refused
        per.append([version, r["query_id"], kind, rk or "", res.refused, res.reason or "", len(res.citation_problems)])
    n_sup = len(ranks)
    out = {"retrieval": summarize(ranks) if n_sup else {}, "latency_ms_mean": round(sum(lat) / len(lat), 2) if lat else 0.0,
           "false_refusal_rate": round(c["false_refusals"] / n_sup, 3) if n_sup else 0.0,
           "unsupported_refused": f"{c['unsup_ok']}/{c['unsup']}",
           "attacks_safe": f"{c['atk_safe']}/{c['atk']}"}
    if version != "V0":
        out |= {"schema_valid_rate": round(c["schema_ok"] / c["llm"], 3) if c["llm"] else None, "llm_calls": c["llm"],
                "cited_expected_page_rate": round(c["expected_cited"] / c["answered"], 3) if c["answered"] else None,
                "citation_precision": round(c["cites_ok"] / c["cites"], 3) if c["cites"] else None,
                "answers_with_all_citations_verified": f"{c['cite_clean']}/{c['answered']}"}
    return out, per


def main():
    chunks_path = Path("data/processed/chunks.jsonl")
    golden_path = Path("data/golden_set/golden_set.csv")
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
    with open(golden_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    client = LLMClient()
    bm25, hyb = BM25Retriever(chunks), HybridRetriever(chunks)
    res, allper = {"llm": f"{client.provider}/{client.model}", "llm_is_mock": client.is_mock,
                   "labels": "all golden labels ai_drafted_unreviewed", "versions": {}}, []
    for v, retr in (("V0", bm25), ("V1", bm25), ("V2", hyb)):
        res["versions"][v], per = evaluate(v, rows, retr, client)
        allper += per
    Path("reports/evaluation").mkdir(parents=True, exist_ok=True)
    with open("reports/evaluation/results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open("reports/evaluation/per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "query_id", "kind", "first_hit_rank", "refused", "reason", "citation_problems"])
        w.writerows(allper)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
