"""Core type definitions for λ-RLM framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, runtime_checkable


class TaskType(Enum):
    """Supported task types (Table 1, Panel B)."""

    SEARCH = "search"
    CLASSIFY = "classify"
    AGGREGATE = "aggregate"
    PAIRWISE = "pairwise"
    SUMMARISE = "summarise"
    MULTI_HOP = "multi_hop"


@runtime_checkable
class Oracle(Protocol):
    """Synchronous neural oracle M: Σ* → Σ*."""

    def __call__(self, prompt: str) -> str: ...


@runtime_checkable
class AsyncOracle(Protocol):
    """Asynchronous neural oracle M: Σ* → Σ*."""

    async def __call__(self, prompt: str) -> str: ...


@runtime_checkable
class TokenCounter(Protocol):
    """Token counting function."""

    def __call__(self, text: str) -> int: ...


CompositionOp = Callable[[list[str]], str]
"""Composition operator ⊕: [Σ*] → Σ*."""


@dataclass(frozen=True)
class CostParams:
    """Per-model pricing constants for cost function C(n) = c_in · n + c_out · n_out."""

    c_in: float = 1.0
    c_out: float = 3.0
    n_out: float = 256.0


@dataclass(frozen=True)
class AccuracyParams:
    """Accuracy decay model A(n) = A_0 · ρ^(n/K)."""

    a0: float = 1.0
    rho: float = 0.95


@dataclass(frozen=True)
class ExecutionPlan:
    """A task-specific execution plan π (Table 1, Panel B).

    Attributes:
        task_type: The detected task type.
        composition_name: Name of the composition operator ⊕.
        steps: Human-readable description of the execution pipeline.
        needs_preview_filter: Whether to PEEK+FILTER before neural MAP.
        needs_post_synthesis: Whether to call M again after REDUCE.
        needs_parse: Whether to parse intermediate results before composition.
    """

    task_type: TaskType
    composition_name: str
    steps: str
    needs_preview_filter: bool = False
    needs_post_synthesis: bool = False
    needs_parse: bool = False


@dataclass(frozen=True)
class ExecutionParams:
    """Optimal execution parameters computed by the planner (Algorithm 1, Phase 4).

    Attributes:
        k_star: Partition size (Theorem 4: k* = 2 under standard cost).
        tau_star: Leaf threshold in tokens (τ* ≤ K).
        depth: Maximum recursion depth d = ⌈log_{k*}(n/τ*)⌉.
        plan: The task-specific execution plan.
    """

    k_star: int
    tau_star: int
    depth: int
    plan: ExecutionPlan


@dataclass
class REPLState:
    """REPL environment state (Algorithm 1, Phase 1).

    The prompt P is stored here — never in the LLM context window.
    """

    prompt: str
    prompt_len: int
    metadata: str = ""
    task_type: TaskType | None = None
    result: str | None = None


@dataclass
class ExecutionTrace:
    """Trace of a λ-RLM execution for auditing."""

    task_type: TaskType | None = None
    params: ExecutionParams | None = None
    total_oracle_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    estimated_cost: float = 0.0
    depth_reached: int = 0
    leaf_calls: list[dict[str, Any]] = field(default_factory=list)
