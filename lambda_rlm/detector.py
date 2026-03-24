"""Task type detection (Algorithm 1, Phase 2).

Phase 2 performs two operations:
  1. A symbolic PEEK to extract the first ~500 characters of metadata (zero M calls).
  2. A single M call to classify the task type from a fixed menu.
"""

from __future__ import annotations

import re

from .combinators import peek
from .types import Oracle, TaskType

# ---------------------------------------------------------------------------
# Task type keywords for fallback heuristic detection
# ---------------------------------------------------------------------------

_TASK_KEYWORDS: dict[TaskType, list[str]] = {
    TaskType.SEARCH: [
        "find", "search", "locate", "where", "which", "needle",
        "extract", "retrieve", "look for", "identify",
    ],
    TaskType.CLASSIFY: [
        "classify", "categorize", "categorise", "label", "tag",
        "assign category", "determine the type",
    ],
    TaskType.AGGREGATE: [
        "count", "sum", "total", "aggregate", "how many", "average",
        "tally", "statistics", "frequency", "histogram",
    ],
    TaskType.PAIRWISE: [
        "compare", "pair", "versus", "match", "similarity",
        "difference between", "rank", "order",
    ],
    TaskType.SUMMARISE: [
        "summarize", "summarise", "summary", "brief", "overview",
        "condense", "abstract", "recap", "outline",
    ],
    TaskType.MULTI_HOP: [
        "multi-hop", "multi hop", "chain", "reasoning chain",
        "step by step", "first find then", "combine information from",
        "cross-reference", "connecting",
    ],
}

# Detection prompt template
_DETECTION_PROMPT = """Given the following text metadata, select the most appropriate task type.

Task types:
- search: Find specific information (needle-in-a-haystack, retrieval)
- classify: Categorize or label content
- aggregate: Count, sum, or compute statistics
- pairwise: Compare pairs of items
- summarise: Produce a summary or overview
- multi_hop: Answer questions requiring information from multiple parts

Metadata (first 500 chars):
---
{metadata}
---

Respond with ONLY one of: search, classify, aggregate, pairwise, summarise, multi_hop"""


def extract_metadata(prompt: str, preview_len: int = 500) -> str:
    """Phase 2, step 1: symbolic PEEK for metadata extraction (zero M calls)."""
    return peek(prompt, 0, preview_len)


def detect_task_type(
    prompt: str,
    oracle: Oracle | None = None,
    preview_len: int = 500,
) -> TaskType:
    """Detect the task type from prompt metadata.

    If an oracle is provided, uses a single M call (Algorithm 1, line 5).
    Otherwise falls back to keyword-based heuristic detection.

    Parameters
    ----------
    prompt : str
        The full input prompt P.
    oracle : Oracle, optional
        The base language model M for neural classification.
    preview_len : int
        Number of characters to peek at for metadata.

    Returns
    -------
    TaskType
        The detected task type.
    """
    metadata = extract_metadata(prompt, preview_len)

    if oracle is not None:
        return _detect_with_oracle(metadata, oracle)
    return _detect_with_heuristic(metadata)


def _detect_with_oracle(metadata: str, oracle: Oracle) -> TaskType:
    """Use a single M call to classify the task type."""
    # Use replace() instead of .format() to avoid KeyError when metadata
    # contains {braces} (common in code inputs).
    detection_prompt = _DETECTION_PROMPT.replace("{metadata}", metadata)
    response = oracle(detection_prompt).strip().lower()

    # Parse the response — extract the task type name
    for task_type in TaskType:
        if task_type.value in response:
            return task_type

    # If oracle response is unclear, fall back to heuristic
    return _detect_with_heuristic(metadata)


def _detect_with_heuristic(metadata: str) -> TaskType:
    """Keyword-based fallback detection (no M call)."""
    metadata_lower = metadata.lower()

    scores: dict[TaskType, int] = {t: 0 for t in TaskType}
    for task_type, keywords in _TASK_KEYWORDS.items():
        for kw in keywords:
            # Use word-boundary matching to avoid partial matches
            # (e.g. "sum" in "summarize")
            pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
            if re.search(pattern, metadata_lower):
                scores[task_type] += 1

    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    if scores[best] > 0:
        return best

    # Default to AGGREGATE as a safe general-purpose fallback
    return TaskType.AGGREGATE
