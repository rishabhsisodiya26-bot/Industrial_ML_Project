"""JSONL trace for every model or tool call. Token usage and cost stay None unless a provider reports them.
Only the exception TYPE is logged, never its message, so secrets in error text cannot leak."""
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

TRACE_FILE = Path("reports/traces/traces.jsonl")


def traced(name, fn, *args, provider="local", model="n/a", prompt_version="n/a", log=TRACE_FILE, **kwargs):
    rec = {"trace_id": uuid.uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(), "name": name,
           "provider": provider, "model": model, "prompt_version": prompt_version,
           "token_usage": None, "estimated_cost": None}
    start = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
        rec["success"] = True
        rec["token_usage"] = getattr(out, "usage", None)
        return out
    except Exception as exc:
        rec.update(success=False, error=type(exc).__name__)
        raise
    finally:
        rec["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
