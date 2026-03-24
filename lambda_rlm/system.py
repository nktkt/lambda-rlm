"""Complete λ-RLM system (Algorithm 1).

Integrates all five phases:
  Phase 1: REPL initialisation  — store P externally, load combinator library
  Phase 2: Task detection       — symbolic PEEK + single M call
  Phase 3: Dispatch             — if |P| ≤ K, direct call
  Phase 4: Planning             — compute (k*, τ*, d, ⊕, π)
  Phase 5: Build & execute      — single execution of pre-built Φ(P)
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from .cost import num_oracle_calls, total_cost_bound
from .detector import detect_task_type, extract_metadata
from .executor import build_executor, direct_call, format_leaf_prompt
from .oracle import BaseOracle
from .planner import plan
from .types import (
    AccuracyParams,
    CostParams,
    ExecutionParams,
    ExecutionTrace,
    REPLState,
    TaskType,
)

logger = logging.getLogger(__name__)


class LambdaRLM:
    """The complete λ-RLM system.

    Usage::

        from lambda_rlm import LambdaRLM
        from lambda_rlm.oracle import OpenAIOracle

        oracle = OpenAIOracle(model="gpt-4o-mini")
        system = LambdaRLM(oracle)
        result = system.run("Your long prompt here...")
        print(result.result)
        print(result.trace)
    """

    def __init__(
        self,
        oracle: BaseOracle,
        *,
        accuracy_target: float = 0.80,
        cost_params: CostParams | None = None,
        acc_params: AccuracyParams | None = None,
        token_counter: Callable[[str], int] | None = None,
        instruction: str = "",
        task_type_override: TaskType | None = None,
    ):
        """
        Parameters
        ----------
        oracle : BaseOracle
            The base language model M.
        accuracy_target : float
            Target leaf accuracy α ∈ (0, 1].
        cost_params : CostParams, optional
            Pricing constants for cost optimisation.
        acc_params : AccuracyParams, optional
            Accuracy decay parameters.
        token_counter : callable, optional
            Custom token counter.  Defaults to character count.
        instruction : str, optional
            Task instruction / query.  If empty, extracted from prompt.
        task_type_override : TaskType, optional
            Skip task detection and use this type directly.
        """
        self.oracle = oracle
        self.accuracy_target = accuracy_target
        self.cost_params = cost_params or CostParams()
        self.acc_params = acc_params or AccuracyParams()
        self.token_counter = token_counter or len
        self.instruction = instruction
        self.task_type_override = task_type_override

    def run(self, prompt: str) -> LambdaRLMResult:
        """Execute the λ-RLM pipeline on the given prompt.

        This is the main entry point corresponding to Algorithm 1.
        """
        start_time = time.time()
        trace = ExecutionTrace()
        self.oracle.reset_stats()

        K = self.oracle.context_window
        n = self.token_counter(prompt)

        logger.info("λ-RLM: input size = %d, context window = %d", n, K)

        # == Phase 1: REPL Initialisation ==
        state = REPLState(prompt=prompt, prompt_len=n)
        state.metadata = extract_metadata(prompt)
        logger.info("Phase 1: REPL initialised, |P| = %d", n)

        # == Phase 2: Task Detection ==
        if self.task_type_override is not None:
            task_type = self.task_type_override
            logger.info("Phase 2: Task type overridden → %s", task_type.value)
        else:
            task_type = detect_task_type(prompt, oracle=self.oracle)
            trace.total_oracle_calls += 1  # one M call for detection
            logger.info("Phase 2: Detected task type → %s", task_type.value)

        state.task_type = task_type
        trace.task_type = task_type

        # Extract instruction from prompt metadata if not provided
        instruction = self.instruction or self._extract_instruction(state.metadata)

        # == Phase 3: Dispatch ==
        if n <= K:
            logger.info("Phase 3: Prompt fits in window, direct call")
            result = self.oracle(
                format_leaf_prompt(prompt, task_type, instruction)
            )
            trace.total_oracle_calls += 1
            trace.depth_reached = 0
            state.result = result

            elapsed = time.time() - start_time
            oracle_stats = self.oracle.stats
            trace.total_input_tokens = oracle_stats.get("total_input_tokens", 0)
            trace.total_output_tokens = oracle_stats.get("total_output_tokens", 0)

            return LambdaRLMResult(
                result=result,
                state=state,
                trace=trace,
                params=None,
                elapsed_seconds=elapsed,
            )

        # == Phase 4: Planning (only reached if |P| > K) ==
        params = plan(
            n=n,
            K=K,
            task_type=task_type,
            accuracy_target=self.accuracy_target,
            cost_params=self.cost_params,
            acc_params=self.acc_params,
        )
        trace.params = params

        estimated_calls = num_oracle_calls(n, params.k_star, params.tau_star)
        estimated_cost = total_cost_bound(
            n, params.k_star, params.tau_star, self.cost_params
        )
        trace.estimated_cost = estimated_cost

        logger.info(
            "Phase 4: Plan → k*=%d, τ*=%d, d=%d, est. calls=%d, est. cost=%.2f",
            params.k_star, params.tau_star, params.depth,
            estimated_calls, estimated_cost,
        )

        # == Phase 5: Build and Execute Recursive Executor ==
        logger.info("Phase 5: Building executor Φ")
        phi = build_executor(
            oracle=self.oracle,
            params=params,
            instruction=instruction,
            token_counter=self.token_counter,
            trace=trace,
        )

        logger.info("Phase 5: Executing Φ(P)")
        result = phi(prompt)
        state.result = result
        trace.depth_reached = params.depth

        elapsed = time.time() - start_time
        oracle_stats = self.oracle.stats
        trace.total_input_tokens = oracle_stats.get("total_input_tokens", 0)
        trace.total_output_tokens = oracle_stats.get("total_output_tokens", 0)

        logger.info(
            "λ-RLM complete: %d oracle calls, %.2fs elapsed",
            trace.total_oracle_calls, elapsed,
        )

        return LambdaRLMResult(
            result=result,
            state=state,
            trace=trace,
            params=params,
            elapsed_seconds=elapsed,
        )

    @staticmethod
    def _extract_instruction(metadata: str) -> str:
        """Best-effort extraction of the task instruction from metadata.

        Looks for common patterns like questions, commands, etc.
        """
        lines = metadata.strip().split("\n")
        # Return the first non-empty line as the instruction
        for line in lines:
            line = line.strip()
            if line and len(line) > 5:
                return line
        return metadata[:200]


class LambdaRLMResult:
    """Result of a λ-RLM execution."""

    def __init__(
        self,
        result: str,
        state: REPLState,
        trace: ExecutionTrace,
        params: ExecutionParams | None,
        elapsed_seconds: float,
    ):
        self.result = result
        self.state = state
        self.trace = trace
        self.params = params
        self.elapsed_seconds = elapsed_seconds

    def __repr__(self) -> str:
        task = self.trace.task_type.value if self.trace.task_type else "unknown"
        return (
            f"LambdaRLMResult("
            f"task={task}, "
            f"oracle_calls={self.trace.total_oracle_calls}, "
            f"elapsed={self.elapsed_seconds:.2f}s, "
            f"result_len={len(self.result)})"
        )

    def summary(self) -> str:
        """Human-readable execution summary."""
        lines = [
            "=== λ-RLM Execution Summary ===",
            f"Task type     : {self.trace.task_type.value if self.trace.task_type else 'N/A'}",
            f"Input length  : {self.state.prompt_len:,} chars",
        ]
        if self.params:
            lines.extend([
                f"k* (partition): {self.params.k_star}",
                f"τ* (threshold): {self.params.tau_star:,}",
                f"Depth         : {self.params.depth}",
                f"Plan          : {self.params.plan.steps}",
            ])
        lines.extend([
            f"Oracle calls  : {self.trace.total_oracle_calls}",
            f"Input tokens  : {self.trace.total_input_tokens:,}",
            f"Output tokens : {self.trace.total_output_tokens:,}",
            f"Est. cost     : ${self.trace.estimated_cost:.4f}",
            f"Elapsed       : {self.elapsed_seconds:.2f}s",
            f"Result length : {len(self.result):,} chars",
            "=" * 32,
        ])
        return "\n".join(lines)
