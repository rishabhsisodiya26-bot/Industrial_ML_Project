"""OpenAI-compatible client (Groq, OpenRouter, ...). Config comes from .env. Without all three settings the
client runs a deterministic MOCK that is labelled as such everywhere: it is NOT a real model."""
import json
import os
from dataclasses import dataclass
from urllib.parse import urlparse

from dotenv import load_dotenv

from observability.tracing import traced


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    is_mock: bool
    usage: dict | None = None


def _mock_reply(user: str) -> str:
    ev = json.loads(user.split("<<<EVIDENCE\n")[1].split("\nEVIDENCE>>>")[0])
    base = {"equipment_id": None, "equipment_type": "unspecified", "sensor_risk_level": "unknown", "risk_probability": None,
            "similar_incidents": [], "requires_human_review": True}
    if not ev:
        return json.dumps(base | {"detected_issue": "none", "relevant_evidence": [], "source_references": [],
                                  "recommended_inspection": "none", "uncertainty": "INSUFFICIENT_EVIDENCE (mock)"})
    top = ev[0]
    ref = {k: top[k] for k in ("document_name", "page_number", "section", "chunk_id")}
    return json.dumps(base | {"detected_issue": top["text"][:120], "relevant_evidence": [top["text"][:200]], "source_references": [ref],
                              "recommended_inspection": "See the cited source; the engineer must verify.",
                              "uncertainty": "MOCK extractive answer, not produced by a language model."})


class LLMClient:
    def __init__(self):
        load_dotenv()
        self.base_url, self.model = os.getenv("LLM_BASE_URL", ""), os.getenv("LLM_MODEL", "")
        key = os.getenv("LLM_API_KEY", "")
        self.is_mock = not (key and self.base_url and self.model)
        self.provider = "MOCK" if self.is_mock else urlparse(self.base_url).netloc
        if self.is_mock:
            self.model = "mock-extractive"
        else:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=30, max_retries=1)

    def complete(self, system: str, user: str, prompt_version: str = "n/a") -> Completion:
        def call() -> Completion:
            if self.is_mock:
                return Completion(_mock_reply(user), self.model, self.provider, True)
            r = self._client.chat.completions.create(model=self.model, temperature=0,
                                                     messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            u = r.usage
            usage = {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens} if u else None
            return Completion(r.choices[0].message.content or "", self.model, self.provider, False, usage)
        return traced("llm.complete", call, provider=self.provider, model=self.model, prompt_version=prompt_version)
