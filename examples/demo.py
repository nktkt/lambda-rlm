#!/usr/bin/env python3
"""λ-RLM usage demonstration.

This script shows three usage patterns:
  1. MockOracle — test locally without any API key
  2. OpenAI-compatible API — works with vLLM, Ollama, OpenAI, etc.
  3. Anthropic Claude API

Run:
    python -m examples.demo
"""

from __future__ import annotations

import textwrap


def demo_mock():
    """Demo 1: Local testing with MockOracle."""
    from lambda_rlm import LambdaRLM, TaskType
    from lambda_rlm.oracle import MockOracle

    print("=" * 60)
    print("Demo 1: MockOracle (no API key needed)")
    print("=" * 60)

    # Create a mock oracle that simulates counting
    def counting_handler(prompt: str) -> str:
        # Simulate counting words in each chunk
        text = prompt.split("Text:\n")[-1] if "Text:\n" in prompt else prompt
        word_count = len(text.split())
        return f"words: {word_count}"

    oracle = MockOracle(handler=counting_handler, context_window=200)

    # Create a long prompt that exceeds the context window
    long_text = "Count the total words. " + " ".join(
        f"sentence number {i} has some words in it"
        for i in range(100)
    )
    print(f"Input length: {len(long_text)} chars")
    print(f"Context window: {oracle.context_window} chars")
    print()

    # Run λ-RLM
    system = LambdaRLM(
        oracle,
        task_type_override=TaskType.AGGREGATE,
        instruction="Count the total words",
    )
    result = system.run(long_text)

    print(result.summary())
    print(f"\nResult:\n{result.result}")
    print()


def demo_combinators():
    """Demo 2: Using combinators directly."""
    from lambda_rlm import (
        concat,
        cross,
        filter_combinator,
        map_combinator,
        peek,
        reduce_combinator,
        split,
    )

    print("=" * 60)
    print("Demo 2: Combinator library")
    print("=" * 60)

    # SPLIT
    text = "The quick brown fox jumps over the lazy dog. " * 10
    chunks = split(text, 4)
    print(f"SPLIT(text, 4) → {len(chunks)} chunks")

    # PEEK
    preview = peek(text, 0, 50)
    print(f"PEEK(text, 0, 50) → '{preview}'")

    # MAP
    lengths = map_combinator(len, chunks)
    print(f"MAP(len, chunks) → {lengths}")

    # FILTER
    long_chunks = filter_combinator(lambda c: len(c) > 100, chunks)
    print(f"FILTER(len > 100, chunks) → {len(long_chunks)} chunks")

    # REDUCE
    total = reduce_combinator(lambda a, b: a + b, lengths)
    print(f"REDUCE(+, lengths) → {total}")

    # CONCAT
    joined = concat(["hello", "world"], separator=" ")
    print(f"CONCAT(['hello', 'world']) → '{joined}'")

    # CROSS
    pairs = cross([1, 2], ["a", "b"])
    print(f"CROSS([1,2], ['a','b']) → {pairs}")
    print()


def demo_cost_model():
    """Demo 3: Cost model and theoretical guarantees."""
    from lambda_rlm import (
        accuracy,
        accuracy_bound,
        num_oracle_calls,
        plan,
        total_cost_bound,
        TaskType,
    )
    from lambda_rlm.types import AccuracyParams, CostParams

    print("=" * 60)
    print("Demo 3: Cost model & theoretical guarantees")
    print("=" * 60)

    K = 32_000  # 32K context window
    cost_params = CostParams(c_in=0.001, c_out=0.003, n_out=256)
    acc_params = AccuracyParams(a0=1.0, rho=0.95)

    print(f"\nContext window K = {K:,}")
    print(f"Cost: c_in={cost_params.c_in}, c_out={cost_params.c_out}")
    print(f"Accuracy decay: ρ = {acc_params.rho}")
    print()

    # Compare direct vs λ-RLM across input sizes
    print(f"{'n':>10s}  {'Direct A(n)':>12s}  {'λ-RLM A(n)':>12s}  "
          f"{'Calls N(n)':>10s}  {'Cost T(n)':>10s}")
    print("-" * 62)

    for n in [32_000, 64_000, 128_000, 256_000, 512_000]:
        params = plan(
            n=n, K=K, task_type=TaskType.AGGREGATE,
            cost_params=cost_params, acc_params=acc_params,
        )

        a_direct = accuracy(n, K, acc_params)
        a_lambda = accuracy_bound(
            n, K, params.k_star, params.tau_star, acc_params, a_compose=1.0
        )
        calls = num_oracle_calls(n, params.k_star, params.tau_star)
        cost_bound = total_cost_bound(
            n, params.k_star, params.tau_star, cost_params
        )

        print(
            f"{n:>10,d}  {a_direct:>12.6f}  {a_lambda:>12.6f}  "
            f"{calls:>10,d}  {cost_bound:>10.2f}"
        )

    print()
    print("Note: Direct accuracy decays exponentially (Θ(ρ^{n/K}))")
    print("      λ-RLM accuracy stays constant for decomposable tasks")
    print()


def demo_trace():
    """Demo 4: Full execution trace (Appendix A style)."""
    from lambda_rlm import LambdaRLM, TaskType
    from lambda_rlm.oracle import MockOracle

    print("=" * 60)
    print("Demo 4: Execution trace (cf. Appendix A)")
    print("=" * 60)

    call_log: list[str] = []

    def handler(prompt: str) -> str:
        # Simulate classification
        text = prompt.split("Text:\n")[-1] if "Text:\n" in prompt else prompt
        n = len(text)
        call_log.append(f"M({n} chars)")
        if n < 50:
            return "category_a: 1"
        return f"category_a: {n // 100}\ncategory_b: {n // 200}"

    oracle = MockOracle(handler=handler, context_window=100)
    system = LambdaRLM(
        oracle,
        task_type_override=TaskType.AGGREGATE,
        instruction="Count categories",
    )

    prompt = "Categorize: " + "item_x " * 80  # ~640 chars
    print(f"\nInput: {len(prompt)} chars, window: {oracle.context_window}")
    result = system.run(prompt)

    print(f"\nExecution trace:")
    print(f"  Phase 1 - REPL init: P stored externally")
    print(f"  Phase 2 - Task detection: {result.trace.task_type.value}")
    if result.params:
        print(f"  Phase 3 - Dispatch: |P| > K, decomposition needed")
        print(f"  Phase 4 - Plan: k*={result.params.k_star}, "
              f"τ*={result.params.tau_star}, d={result.params.depth}")
        print(f"            Plan: {result.params.plan.steps}")
    print(f"  Phase 5 - Execute:")
    for i, call in enumerate(call_log):
        print(f"    [{i+1}] {call}")

    print(f"\nTotal oracle calls: {result.trace.total_oracle_calls}")
    print(f"Result:\n{textwrap.indent(result.result, '  ')}")
    print()


def demo_openai_api():
    """Demo 5: OpenAI-compatible API (requires OPENAI_API_KEY)."""
    import os
    if not os.environ.get("OPENAI_API_KEY"):
        print("=" * 60)
        print("Demo 5: OpenAI API (SKIPPED — set OPENAI_API_KEY)")
        print("=" * 60)
        print()
        return

    from lambda_rlm import LambdaRLM, TaskType
    from lambda_rlm.oracle import OpenAIOracle

    print("=" * 60)
    print("Demo 5: OpenAI-compatible API")
    print("=" * 60)

    oracle = OpenAIOracle(
        model="gpt-4o-mini",
        context_window=128_000,
        max_tokens=512,
    )

    system = LambdaRLM(oracle, instruction="Summarize the key points")
    long_text = "Summarize the following:\n" + "This is a test sentence. " * 5000
    result = system.run(long_text)
    print(result.summary())
    print(f"\nResult:\n{result.result[:500]}")
    print()


if __name__ == "__main__":
    demo_combinators()
    demo_cost_model()
    demo_mock()
    demo_trace()
    demo_openai_api()
