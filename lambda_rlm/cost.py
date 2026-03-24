"""Cost model and accuracy decay (Definitions 3-4, Theorems 2-4).

Provides closed-form cost bounds and the optimal partition planner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import AccuracyParams, CostParams


# ---------------------------------------------------------------------------
# Definition 3: Cost function C(n)
# ---------------------------------------------------------------------------

def cost(n: int, params: CostParams) -> float:
    """C(n) = c_in · n + c_out · n_out (Definition 3)."""
    return params.c_in * n + params.c_out * params.n_out


# ---------------------------------------------------------------------------
# Definition 4: Accuracy decay A(n)
# ---------------------------------------------------------------------------

def accuracy(n: int, K: int, params: AccuracyParams) -> float:
    """A(n) = A_0 · ρ^(n/K) (Definition 4).

    Returns the expected accuracy of a single oracle call on a prompt
    of length *n* with context window *K*.
    """
    if n <= 0 or K <= 0:
        return params.a0
    return params.a0 * (params.rho ** (n / K))


# ---------------------------------------------------------------------------
# Theorem 1: Total number of M invocations
# ---------------------------------------------------------------------------

def num_oracle_calls(n: int, k_star: int, tau_star: int) -> int:
    """Number of leaf oracle calls N(n) = (k*)^d (Theorem 1).

    This counts only leaf-level M invocations during the recursive
    execution (Phase 5).  The single task-detection call (Phase 2)
    and any post-synthesis calls are counted separately by the system.

    Returns 1 when n ≤ τ* (direct call, no decomposition).
    """
    if k_star < 2 or tau_star <= 0:
        raise ValueError(f"Requires k* >= 2 and τ* > 0, got k*={k_star}, τ*={tau_star}")
    if n <= tau_star:
        return 1  # direct call, no decomposition
    d = math.ceil(math.log(n / tau_star, k_star))
    return k_star ** d


# ---------------------------------------------------------------------------
# Theorem 2: Total cost bound
# ---------------------------------------------------------------------------

def total_cost_bound(
    n: int,
    k_star: int,
    tau_star: int,
    cost_params: CostParams,
    composition_cost: float = 0.0,
) -> float:
    """T(n) ≤ (n·k*/τ*) · C(τ*) + C_⊕(k*) · [(n·k* - τ*) / (τ*(k*-1))]

    (Theorem 2, Equation 7).
    When ⊕ is purely symbolic, C_⊕ = 0 and T(n) ≤ (n·k*/τ*) · C(τ*).
    """
    if tau_star <= 0:
        raise ValueError(f"τ* must be > 0, got {tau_star}")
    if n <= tau_star:
        return cost(tau_star, cost_params)

    leaf_cost = (n * k_star / tau_star) * cost(tau_star, cost_params)
    if composition_cost > 0 and k_star > 1:
        comp_cost = composition_cost * ((n * k_star - tau_star) / (tau_star * (k_star - 1)))
    else:
        comp_cost = 0.0
    return leaf_cost + comp_cost


# ---------------------------------------------------------------------------
# Theorem 3: End-to-end accuracy bound
# ---------------------------------------------------------------------------

def accuracy_bound(
    n: int,
    K: int,
    k_star: int,
    tau_star: int,
    acc_params: AccuracyParams,
    a_compose: float = 1.0,
) -> float:
    """Lower bound on λ-RLM accuracy (Theorem 3).

    (i)  If n ≤ τ*: A(τ*).
    (ii) If d ≥ 1:  A(τ*)^{n·k*/τ*} · A_⊕^d.
    (iii) If A(τ*) = 1: A_⊕^d.
    (iv) For decomposable tasks (A_⊕ = 1): A(τ*), constant in n.
    """
    if n <= tau_star:
        return accuracy(tau_star, K, acc_params)

    d = math.ceil(math.log(n / tau_star, k_star))
    a_leaf = accuracy(tau_star, K, acc_params)

    if a_compose >= 1.0:
        # Decomposable task — accuracy is constant in n
        return a_leaf

    exponent = (n * k_star) / tau_star
    return (a_leaf ** exponent) * (a_compose ** d)


# ---------------------------------------------------------------------------
# Theorem 4: Optimal partition size
# ---------------------------------------------------------------------------

def optimal_partition_size(
    n: int,
    tau_star: int,
    cost_params: CostParams,
    composition_cost_per_k: float = 0.0,
) -> int:
    """Compute the cost-minimising partition size k* (Theorem 4).

    Under C(n) = c_in · n + c_out · n_out and constant per-level
    composition cost C_⊕(k) = c_⊕ · k, the optimal k* is:

        k* = ⌈1 + √(1 − (α+γ)/(α+β))⌉

    where α = n·C(τ*)/τ*, β = c_⊕·n/τ*, γ = c_⊕.

    Under standard cost (c_⊕ ≈ 0), k* = 2.
    """
    if n <= tau_star:
        return 2  # no recursion needed

    if composition_cost_per_k <= 0:
        return 2  # Theorem 4: k* = 2 when ⊕ is symbolic

    alpha = n * cost(tau_star, cost_params) / tau_star
    beta = composition_cost_per_k * n / tau_star
    gamma = composition_cost_per_k

    ratio = (alpha + gamma) / (alpha + beta) if (alpha + beta) > 0 else 0
    inner = max(0.0, 1 - ratio)
    k_star = math.ceil(1 + math.sqrt(inner))
    return max(2, k_star)


# ---------------------------------------------------------------------------
# Recursion depth
# ---------------------------------------------------------------------------

def recursion_depth(n: int, k_star: int, tau_star: int) -> int:
    """d = ⌈log_{k*}(n/τ*)⌉."""
    if k_star < 2 or tau_star <= 0:
        raise ValueError(f"Requires k* >= 2 and τ* > 0, got k*={k_star}, τ*={tau_star}")
    if n <= tau_star:
        return 0
    return math.ceil(math.log(n / tau_star, k_star))
