"""Planner: computes optimal execution parameters (Algorithm 1, Phase 4).

Given |P|, K, accuracy target α, and the detected task type, the planner
selects (k*, τ*, d, ⊕, π) and instantiates a concrete combinator chain.
All planning is deterministic — zero oracle calls.
"""

from __future__ import annotations

import math

from .composition import TASK_COMPOSITION, get_composition_op
from .cost import optimal_partition_size, recursion_depth
from .types import (
    AccuracyParams,
    CompositionOp,
    CostParams,
    ExecutionParams,
    ExecutionPlan,
    TaskType,
)

# ---------------------------------------------------------------------------
# Execution plan templates (Table 1, Panel B)
# ---------------------------------------------------------------------------

EXECUTION_PLANS: dict[TaskType, ExecutionPlan] = {
    TaskType.SEARCH: ExecutionPlan(
        task_type=TaskType.SEARCH,
        composition_name="filter_best",
        steps="SPLIT → MAP(PEEK) → FILTER → MAP(M) → BEST",
        needs_preview_filter=True,
    ),
    TaskType.CLASSIFY: ExecutionPlan(
        task_type=TaskType.CLASSIFY,
        composition_name="concat",
        steps="SPLIT → MAP(M) → CONCAT",
    ),
    TaskType.AGGREGATE: ExecutionPlan(
        task_type=TaskType.AGGREGATE,
        composition_name="merge",
        steps="SPLIT → MAP(M) → MERGE",
    ),
    TaskType.PAIRWISE: ExecutionPlan(
        task_type=TaskType.PAIRWISE,
        composition_name="cross_filter",
        steps="SPLIT → MAP(M) → PARSE → FILTER → CROSS",
        needs_parse=True,
    ),
    TaskType.SUMMARISE: ExecutionPlan(
        task_type=TaskType.SUMMARISE,
        composition_name="concat",
        steps="SPLIT → MAP(M) → CONCAT → M",
        needs_post_synthesis=True,
    ),
    TaskType.MULTI_HOP: ExecutionPlan(
        task_type=TaskType.MULTI_HOP,
        composition_name="filter_best",
        steps="SPLIT_δ → MAP(PEEK) → FILTER → MAP(M) → M_synth",
        needs_preview_filter=True,
        needs_post_synthesis=True,
    ),
}


def lookup_plan(task_type: TaskType) -> ExecutionPlan:
    """Look up the execution plan for a task type (Algorithm 1, line 9)."""
    return EXECUTION_PLANS[task_type]


# ---------------------------------------------------------------------------
# Main planner (Algorithm 1, Phase 4)
# ---------------------------------------------------------------------------

def plan(
    n: int,
    K: int,
    task_type: TaskType,
    accuracy_target: float = 0.80,
    cost_params: CostParams | None = None,
    acc_params: AccuracyParams | None = None,
    composition_cost_per_k: float = 0.0,
) -> ExecutionParams:
    """Compute optimal (k*, τ*, d) for the given input size and model.

    Parameters
    ----------
    n : int
        Input prompt length in tokens (|P|).
    K : int
        Model context window in tokens.
    task_type : TaskType
        Detected task type.
    accuracy_target : float
        Desired per-leaf accuracy α ∈ (0, 1].
    cost_params : CostParams, optional
        Pricing constants.  Defaults to unit cost.
    acc_params : AccuracyParams, optional
        Accuracy decay parameters.
    composition_cost_per_k : float
        Per-level neural composition cost.  0 when ⊕ is symbolic.

    Returns
    -------
    ExecutionParams
        The planner's chosen parameters (k*, τ*, d, plan).
    """
    if cost_params is None:
        cost_params = CostParams()
    if acc_params is None:
        acc_params = AccuracyParams()
    if not (0 < accuracy_target <= 1.0):
        raise ValueError(f"accuracy_target must be in (0, 1], got {accuracy_target}")
    if K <= 0:
        raise ValueError(f"Context window K must be > 0, got {K}")

    exec_plan = lookup_plan(task_type)

    # If prompt fits in window, no decomposition needed
    if n <= K:
        return ExecutionParams(
            k_star=2,
            tau_star=K,
            depth=0,
            plan=exec_plan,
        )

    # Compute τ* — maximum leaf size that meets accuracy target.
    # From A(τ*) = A_0 · ρ^(τ*/K) ≥ α:
    #   τ* ≤ K · ln(α / A_0) / ln(ρ)
    # But also τ* ≤ K.
    if acc_params.rho < 1.0 and accuracy_target < acc_params.a0:
        tau_from_accuracy = K * math.log(accuracy_target / acc_params.a0) / math.log(
            acc_params.rho
        )
        tau_star = min(K, max(1, int(tau_from_accuracy)))
    else:
        tau_star = K

    # Compute k* (Theorem 4)
    k_star = optimal_partition_size(n, tau_star, cost_params, composition_cost_per_k)

    # Compute recursion depth
    d = recursion_depth(n, k_star, tau_star)

    return ExecutionParams(
        k_star=k_star,
        tau_star=tau_star,
        depth=d,
        plan=exec_plan,
    )
