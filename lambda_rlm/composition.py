"""Task-specific composition operators ⊕ (Table 1, Panel B).

Every operator here is *deterministic* and *pre-verified*.
They combine partial results produced by leaf oracle calls into a single
aggregated answer, without invoking the neural oracle M.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .types import CompositionOp, TaskType


# ---------------------------------------------------------------------------
# CONCAT (classify, summarise)
# ---------------------------------------------------------------------------

def compose_concat(results: list[str]) -> str:
    """Concatenate partial results with newlines."""
    return "\n".join(r.strip() for r in results if r.strip())


# ---------------------------------------------------------------------------
# MERGE / MERGECOUNTS (aggregate)
# ---------------------------------------------------------------------------

def compose_merge(results: list[str]) -> str:
    """Merge structured key-value counts from partial results.

    Each result is expected to contain lines of the form ``key: value``
    or a JSON object. Numeric values are summed; non-numeric values are
    concatenated.
    """
    merged: dict[str, Any] = {}

    for result in results:
        parsed = _parse_kv(result)
        for key, value in parsed.items():
            if key in merged:
                if isinstance(value, (int, float)) and isinstance(
                    merged[key], (int, float)
                ):
                    merged[key] = merged[key] + value
                elif isinstance(merged[key], list):
                    merged[key].append(value)
                else:
                    merged[key] = [merged[key], value]
            else:
                merged[key] = value

    if not merged:
        return compose_concat(results)

    lines = [f"{k}: {v}" for k, v in sorted(merged.items())]
    return "\n".join(lines)


def _parse_kv(text: str) -> dict[str, Any]:
    """Best-effort parse of key-value text or JSON."""
    text = text.strip()
    # Try JSON first
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Fall back to "key: value" lines
    result: dict[str, Any] = {}
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^(.+?):\s*(.+)$", line)
        if match:
            key = match.group(1).strip()
            val_str = match.group(2).strip()
            try:
                val: Any = int(val_str)
            except ValueError:
                try:
                    val = float(val_str)
                except ValueError:
                    val = val_str
            result[key] = val
    return result


# ---------------------------------------------------------------------------
# FILTER_BEST (search)
# ---------------------------------------------------------------------------

def compose_filter_best(results: list[str]) -> str:
    """Select the most informative / non-empty result.

    Heuristic: prefer the longest non-trivial answer.  Results that look
    like "not found" or "no answer" are deprioritised.
    """
    negative_patterns = re.compile(
        r"(?i)(not found|no answer|none|n/a|cannot find|no relevant|no information)",
    )

    candidates = []
    for r in results:
        r_stripped = r.strip()
        if not r_stripped:
            continue
        is_negative = bool(negative_patterns.search(r_stripped))
        candidates.append((not is_negative, len(r_stripped), r_stripped))

    if not candidates:
        return ""

    candidates.sort(reverse=True)
    return candidates[0][2]


# ---------------------------------------------------------------------------
# CROSS_FILTER (pairwise)
# ---------------------------------------------------------------------------

def compose_cross_filter(results: list[str]) -> str:
    """Collect and deduplicate pairwise comparison results.

    Each result is expected to be a set of structured lines (one per pair).
    Duplicate pairs are removed.
    """
    seen: set[str] = set()
    unique_lines: list[str] = []
    for result in results:
        for line in result.strip().split("\n"):
            line = line.strip()
            if line and line not in seen:
                seen.add(line)
                unique_lines.append(line)
    return "\n".join(unique_lines)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

COMPOSITION_OPERATORS: dict[str, CompositionOp] = {
    "concat": compose_concat,
    "merge": compose_merge,
    "merge_counts": compose_merge,
    "filter_best": compose_filter_best,
    "cross_filter": compose_cross_filter,
}


def get_composition_op(name: str) -> CompositionOp:
    """Retrieve a composition operator by name."""
    op = COMPOSITION_OPERATORS.get(name.lower())
    if op is None:
        raise KeyError(
            f"Unknown composition operator '{name}'. "
            f"Available: {list(COMPOSITION_OPERATORS.keys())}"
        )
    return op


# ---------------------------------------------------------------------------
# Task type → default composition mapping
# ---------------------------------------------------------------------------

TASK_COMPOSITION: dict[TaskType, str] = {
    TaskType.SEARCH: "filter_best",
    TaskType.CLASSIFY: "concat",
    TaskType.AGGREGATE: "merge",
    TaskType.PAIRWISE: "cross_filter",
    TaskType.SUMMARISE: "concat",
    TaskType.MULTI_HOP: "filter_best",
}


def get_default_composition(task_type: TaskType) -> CompositionOp:
    """Get the default ⊕ for a given task type."""
    name = TASK_COMPOSITION[task_type]
    return get_composition_op(name)
