"""Compact combinator library L (Table 1, Panel A).

Every combinator except M (the neural oracle) is deterministic and pre-verified.
These are the ONLY operations that the λ-RLM runtime is allowed to execute.
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")
U = TypeVar("U")


# ---------------------------------------------------------------------------
# SPLIT: Σ* × N → [Σ*]
# Partition a string into k contiguous chunks.
# ---------------------------------------------------------------------------

def split(text: str, k: int, *, by_lines: bool = False) -> list[str]:
    """Deterministically partition *text* into *k* contiguous chunks.

    When *by_lines* is True the split respects line boundaries so that no
    line is broken across chunks.  Otherwise the split is character-level
    with chunks differing by at most 1 character.
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if k == 1:
        return [text]

    if by_lines:
        lines = text.split("\n")
        return _split_items_into_k(lines, k, joiner="\n")

    n = len(text)
    if n == 0:
        return [""] * k

    base, remainder = divmod(n, k)
    chunks: list[str] = []
    pos = 0
    for i in range(k):
        size = base + (1 if i < remainder else 0)
        chunks.append(text[pos : pos + size])
        pos += size
    return chunks


def _split_items_into_k(items: list[str], k: int, joiner: str = "\n") -> list[str]:
    """Distribute a list of items into k groups as evenly as possible.

    Always returns exactly *k* chunks.  When there are fewer items than
    *k*, trailing chunks are empty strings.
    """
    n = len(items)
    if n == 0:
        return [""] * k
    effective_k = min(k, n)
    base, remainder = divmod(n, effective_k)
    chunks: list[str] = []
    pos = 0
    for i in range(effective_k):
        size = base + (1 if i < remainder else 0)
        chunks.append(joiner.join(items[pos : pos + size]))
        pos += size
    # Pad with empty strings to always return exactly k chunks
    while len(chunks) < k:
        chunks.append("")
    return chunks


# ---------------------------------------------------------------------------
# SPLIT_DELTA: Σ* × N × N → [Σ*]
# Split with overlap δ (used for multi-hop tasks).
# ---------------------------------------------------------------------------

def split_delta(text: str, k: int, delta: int = 0) -> list[str]:
    """Split *text* into *k* chunks with *delta* characters of overlap.

    Each chunk advances by *stride* characters and has length
    ``stride + delta`` (except the last, which always extends to the end
    of the text to guarantee full coverage).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if k == 1:
        return [text]

    n = len(text)
    if n == 0:
        return [""] * k

    stride = max(1, (n - delta) // k)
    chunk_size = stride + delta
    chunks: list[str] = []
    for i in range(k):
        start = i * stride
        if i == k - 1:
            # Last chunk always extends to the end to guarantee coverage
            end = n
        else:
            end = min(start + chunk_size, n)
        chunks.append(text[start:end])

    return chunks


# ---------------------------------------------------------------------------
# PEEK: Σ* × N² → Σ*
# Extract a substring by start and end position.
# ---------------------------------------------------------------------------

def peek(text: str, start: int, end: int) -> str:
    """Extract substring text[start:end]. Purely symbolic, zero cost."""
    return text[max(0, start) : min(len(text), end)]


# ---------------------------------------------------------------------------
# MAP: (α → β) × [α] → [β]
# Apply a function to every element of a list.
# ---------------------------------------------------------------------------

def map_combinator(f: Callable[[T], U], items: list[T]) -> list[U]:
    """Apply *f* to every element of *items*."""
    return [f(item) for item in items]


# ---------------------------------------------------------------------------
# FILTER: (α → bool) × [α] → [α]
# Retain elements satisfying a predicate.
# ---------------------------------------------------------------------------

def filter_combinator(pred: Callable[[T], bool], items: list[T]) -> list[T]:
    """Retain elements of *items* for which *pred* returns True."""
    return [item for item in items if pred(item)]


# ---------------------------------------------------------------------------
# REDUCE: (β × β → β) × [β] → β
# Fold a list into a single value via a binary operator.
# ---------------------------------------------------------------------------

def reduce_combinator(op: Callable[[T, T], T], items: list[T]) -> T:
    """Left-fold *items* using binary operator *op*.

    Raises ValueError if *items* is empty.
    """
    if not items:
        raise ValueError("Cannot reduce an empty list")
    result = items[0]
    for item in items[1:]:
        result = op(result, item)
    return result


# ---------------------------------------------------------------------------
# CONCAT: [Σ*] → Σ*
# Join a list of strings into one string.
# ---------------------------------------------------------------------------

def concat(items: list[str], separator: str = "\n") -> str:
    """Join *items* with *separator*."""
    return separator.join(items)


# ---------------------------------------------------------------------------
# CROSS: [α] × [β] → [(α, β)]
# Cartesian product of two lists.
# ---------------------------------------------------------------------------

def cross(list_a: list[Any], list_b: list[Any]) -> list[tuple[Any, Any]]:
    """Cartesian product of *list_a* and *list_b*."""
    return [(a, b) for a in list_a for b in list_b]
