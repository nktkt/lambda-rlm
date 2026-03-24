"""λ-RLM: The Y-Combinator for LLMs — Solving Long-Context Rot with λ-Calculus.

A typed functional runtime for long-context reasoning that replaces
free-form recursive code generation with a compact library of pre-verified
combinators grounded in λ-calculus.

Reference: Roy et al., "The Y-Combinator for LLMs: Solving Long-Context
Rot with λ-Calculus", arXiv:2603.20105, 2026.
"""

from .combinators import (
    concat,
    cross,
    filter_combinator,
    map_combinator,
    peek,
    reduce_combinator,
    split,
    split_delta,
)
from .composition import (
    compose_concat,
    compose_cross_filter,
    compose_filter_best,
    compose_merge,
    get_composition_op,
    get_default_composition,
)
from .cost import (
    accuracy,
    accuracy_bound,
    cost,
    num_oracle_calls,
    optimal_partition_size,
    recursion_depth,
    total_cost_bound,
)
from .detector import detect_task_type
from .executor import build_executor, direct_call, format_leaf_prompt
from .oracle import (
    AnthropicOracle,
    AsyncBaseOracle,
    AsyncOpenAIOracle,
    BaseOracle,
    MockOracle,
    OpenAIOracle,
)
from .planner import lookup_plan, plan
from .system import LambdaRLM, LambdaRLMResult
from .types import (
    AccuracyParams,
    CompositionOp,
    CostParams,
    ExecutionParams,
    ExecutionPlan,
    ExecutionTrace,
    REPLState,
    TaskType,
)

__version__ = "0.1.0"

__all__ = [
    # Main system
    "LambdaRLM",
    "LambdaRLMResult",
    # Combinators
    "split",
    "split_delta",
    "peek",
    "map_combinator",
    "filter_combinator",
    "reduce_combinator",
    "concat",
    "cross",
    # Composition operators
    "compose_concat",
    "compose_merge",
    "compose_filter_best",
    "compose_cross_filter",
    "get_composition_op",
    "get_default_composition",
    # Oracle
    "BaseOracle",
    "AsyncBaseOracle",
    "OpenAIOracle",
    "AsyncOpenAIOracle",
    "AnthropicOracle",
    "MockOracle",
    # Planner & cost
    "plan",
    "lookup_plan",
    "cost",
    "accuracy",
    "accuracy_bound",
    "total_cost_bound",
    "num_oracle_calls",
    "optimal_partition_size",
    "recursion_depth",
    # Executor
    "build_executor",
    "direct_call",
    "format_leaf_prompt",
    # Detector
    "detect_task_type",
    # Types
    "TaskType",
    "CostParams",
    "AccuracyParams",
    "ExecutionPlan",
    "ExecutionParams",
    "ExecutionTrace",
    "REPLState",
    "CompositionOp",
]
