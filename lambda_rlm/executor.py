"""Recursive executor Φ (Algorithm 2).

The executor is the core of λ-RLM.  It is expressed as a fixed-point of a
typed functional operator — the Y-combinator "ties the knot" so that
recursion is an explicit semantic object, not an emergent side-effect of
model-generated code.

    λ-RLM ≡ fix(λf. λP. if |P| ≤ τ* then M(P)
                         else REDUCE(⊕, MAP(λpᵢ. f pᵢ, SPLIT(P, k*))))

Every control-flow decision (split, map, filter, reduce) is deterministic.
The neural oracle M is invoked ONLY at leaf nodes on bounded sub-prompts.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from . import combinators as C
from .composition import get_composition_op
from .types import (
    ExecutionParams,
    ExecutionTrace,
    Oracle,
    TaskType,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Leaf prompt formatting
# ---------------------------------------------------------------------------

_LEAF_TEMPLATES: dict[TaskType, str] = {
    TaskType.SEARCH: (
        "Search the following text and answer the question.\n"
        "Question: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
    TaskType.CLASSIFY: (
        "Classify the following text.\n"
        "Instruction: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
    TaskType.AGGREGATE: (
        "Analyze the following text and provide counts/statistics as requested.\n"
        "Instruction: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
    TaskType.PAIRWISE: (
        "Compare and analyze the items in the following text.\n"
        "Instruction: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
    TaskType.SUMMARISE: (
        "Summarize the following text.\n"
        "Instruction: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
    TaskType.MULTI_HOP: (
        "Answer the following question using the text below.\n"
        "Question: {instruction}\n\n"
        "Text:\n{chunk}"
    ),
}


def format_leaf_prompt(
    chunk: str,
    task_type: TaskType,
    instruction: str = "",
) -> str:
    """Format a leaf sub-prompt for the oracle (Algorithm 2, line 3).

    The instruction is the user's original query/task description,
    extracted during task detection.  The chunk is the bounded sub-prompt.

    Uses manual replacement instead of str.format() to avoid KeyError
    when user content contains ``{braces}`` (common in code inputs).
    """
    template = _LEAF_TEMPLATES.get(task_type, _LEAF_TEMPLATES[TaskType.AGGREGATE])
    return template.replace("{instruction}", instruction).replace("{chunk}", chunk)


# ---------------------------------------------------------------------------
# Preview filter (for search / multi_hop plans)
# ---------------------------------------------------------------------------

def _preview_is_relevant(chunk: str, instruction: str) -> bool:
    """Heuristic relevance filter: check if chunk likely contains useful info.

    This is a symbolic, zero-cost filter used in search/multi_hop plans
    to avoid sending irrelevant chunks to the oracle.
    """
    if not instruction:
        return True

    # Extract keywords from instruction
    keywords = set(instruction.lower().split())
    # Remove common stop words
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
        "to", "for", "of", "and", "or", "not", "with", "from", "by",
        "that", "this", "it", "as", "be", "has", "have", "had", "do",
        "does", "did", "will", "would", "could", "should", "may", "might",
        "what", "where", "when", "who", "how", "which", "find", "search",
    }
    keywords -= stop_words

    if not keywords:
        return True

    chunk_lower = chunk.lower()
    # Relevant if any keyword appears in the chunk
    return any(kw in chunk_lower for kw in keywords)


# ---------------------------------------------------------------------------
# Synthesis prompt (for summarise / multi_hop plans)
# ---------------------------------------------------------------------------

_SYNTHESIS_TEMPLATE_INSTRUCTION = "Given the following partial results, synthesize a final answer.\nInstruction: "
_SYNTHESIS_TEMPLATE_BODY = "\n\nPartial results:\n"


# ---------------------------------------------------------------------------
# Build executor Φ (Algorithm 2)
# ---------------------------------------------------------------------------

def build_executor(
    oracle: Oracle,
    params: ExecutionParams,
    instruction: str = "",
    token_counter: Callable[[str], int] | None = None,
    trace: ExecutionTrace | None = None,
) -> Callable[[str], str]:
    """Build the recursive executor Φ as a fixed-point combinator chain.

    This is the Y-combinator in action: we construct a non-recursive
    "recipe" G and let fix tie the knot, producing a genuinely recursive
    function Φ = fix(G).

    Parameters
    ----------
    oracle : Oracle
        The base language model M.
    params : ExecutionParams
        Planner-computed parameters (k*, τ*, d, plan).
    instruction : str
        The user's original task instruction.
    token_counter : callable, optional
        Function to count tokens.  Defaults to len (character count).
    trace : ExecutionTrace, optional
        If provided, execution statistics are recorded here.

    Returns
    -------
    Callable[[str], str]
        The recursive executor Φ(P) → response.
    """
    k_star = params.k_star
    tau_star = params.tau_star
    plan = params.plan
    count_tokens = token_counter or len

    # Resolve the composition operator ⊕
    composition_op = get_composition_op(plan.composition_name)

    # -----------------------------------------------------------------------
    # G: the one-step recipe (λf. λP. ...)
    # f is the recursive solver passed by the fixed-point combinator
    # -----------------------------------------------------------------------

    def G(f: Callable[[str], str]) -> Callable[[str], str]:
        """One-step recipe: given a recursive solver f, return a one-level solver."""

        def solve(P: str) -> str:
            n = count_tokens(P)

            # --- Base case: |P| ≤ τ* → invoke oracle on leaf ---
            if n <= tau_star:
                leaf_prompt = format_leaf_prompt(P, plan.task_type, instruction)
                result = oracle(leaf_prompt)
                if trace is not None:
                    trace.total_oracle_calls += 1
                    trace.leaf_calls.append({
                        "input_len": n,
                        "output_len": len(result),
                    })
                logger.debug(
                    "Leaf call: %d tokens → %d chars response", n, len(result)
                )
                return result

            # --- Recursive case ---

            # Step 1: SPLIT (deterministic)
            if plan.task_type == TaskType.MULTI_HOP:
                # Use overlapping split for multi-hop
                overlap = min(tau_star // 4, 500)
                chunks = C.split_delta(P, k_star, delta=overlap)
            else:
                chunks = C.split(P, k_star)

            logger.debug(
                "Split: %d tokens → %d chunks of ~%d tokens",
                n, len(chunks), n // k_star,
            )

            # Step 2: Optional preview filter (search, multi_hop)
            if plan.needs_preview_filter and instruction:
                previewed = chunks
                chunks = C.filter_combinator(
                    lambda chunk: _preview_is_relevant(chunk, instruction),
                    previewed,
                )
                if not chunks:
                    # If nothing passes filter, keep all chunks
                    chunks = previewed
                logger.debug(
                    "Filter: %d → %d chunks after relevance filter",
                    len(previewed), len(chunks),
                )

            # Step 3: MAP(λpᵢ. f(pᵢ)) — recursive sub-calls
            results = C.map_combinator(f, chunks)

            # Step 4: REDUCE(⊕, results) — deterministic composition
            composed = composition_op(results)

            # Step 5: Optional post-synthesis (summarise, multi_hop)
            if plan.needs_post_synthesis:
                synthesis_prompt = (
                    _SYNTHESIS_TEMPLATE_INSTRUCTION
                    + instruction
                    + _SYNTHESIS_TEMPLATE_BODY
                    + composed
                )
                composed = oracle(synthesis_prompt)
                if trace is not None:
                    trace.total_oracle_calls += 1
                logger.debug("Post-synthesis call")

            return composed

        return solve

    # -----------------------------------------------------------------------
    # fix(G): the Y-combinator ties the knot
    # -----------------------------------------------------------------------
    # We implement the fixed-point via a mutable cell to avoid creating
    # a new closure on every call.  Conceptually:  Φ = G(Φ).
    #
    # The indirection through _cell is equivalent to the self-application
    # (λx. G (x x)) (λx. G (x x)) in the untyped lambda calculus, but
    # expressed in a way that Python can evaluate eagerly.

    _cell: list[Callable[[str], str]] = [lambda P: ""]  # placeholder

    def phi(P: str) -> str:
        return _cell[0](P)

    _cell[0] = G(phi)  # tie the knot: G is evaluated once

    return phi


# ---------------------------------------------------------------------------
# Direct executor (no recursion — baseline P1)
# ---------------------------------------------------------------------------

def direct_call(
    prompt: str,
    oracle: Oracle,
    instruction: str = "",
    task_type: TaskType = TaskType.AGGREGATE,
) -> str:
    """Baseline P1: feed the entire prompt to M in a single call."""
    leaf_prompt = format_leaf_prompt(prompt, task_type, instruction)
    return oracle(leaf_prompt)
