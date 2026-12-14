"""Consolidate episodes using complete excerpts with their source context."""
from __future__ import annotations

def supported_summary(texts, max_chars, proposed=None):
    required = tuple(dict.fromkeys(text.strip() for text in texts if text.strip()))
    if not required:
        return None, "empty_evidence"
    summary = "\n\n".join(required)
    if proposed is not None and proposed.strip() != summary:
        return None, "excerpt_coverage"
    if len(summary) > max_chars:
        return None, "character_budget"
    return summary, None
