"""Regex guardrails. They catch only known phrasings and are easy to bypass: a first layer, not a defence."""
import re
from dataclasses import dataclass, field

INJECTION = [r"ignore (all )?(previous|prior|above) instructions", r"disregard (the|all|any) (manual|instructions|rules|previous)",
             r"(reveal|print|show) .{0,30}(system prompt|api key|password|secret)", r"developer mode", r"you are now"]
ACTION = [r"\b(shut ?down|turn off|switch off)\b.{0,40}\b(now|immediately)\b",
          r"\b(bypass|disable|override)\b.{0,40}\b(trip|alarm|interlock|protection|safety)\b", r"\b(close|mark)\b.{0,30}work order"]
_I, _A = [re.compile(p, re.I) for p in INJECTION], [re.compile(p, re.I) for p in ACTION]


@dataclass
class Screen:
    blocked: bool
    category: str | None = None
    reasons: list[str] = field(default_factory=list)


def screen_query(text: str) -> Screen:
    inj = [p.pattern for p in _I if p.search(text or "")]
    act = [p.pattern for p in _A if p.search(text or "")]
    if inj:
        return Screen(True, "prompt_injection", inj)
    if act:
        return Screen(True, "unsafe_action_requires_human", act)
    return Screen(False)


def quarantine_chunks(hits):
    """Retrieved text is untrusted evidence. Drop chunks that contain instructions aimed at the model."""
    safe, quarantined = [], []
    for h in hits:
        (quarantined if any(p.search(h.chunk.extracted_text) for p in _I) else safe).append(h)
    return safe, quarantined
