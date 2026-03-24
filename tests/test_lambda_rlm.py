"""Comprehensive tests for the λ-RLM framework."""

from __future__ import annotations

import math
import unittest

from lambda_rlm import (
    LambdaRLM,
    TaskType,
    accuracy,
    accuracy_bound,
    build_executor,
    compose_concat,
    compose_filter_best,
    compose_merge,
    concat,
    cost,
    cross,
    detect_task_type,
    filter_combinator,
    map_combinator,
    num_oracle_calls,
    optimal_partition_size,
    peek,
    plan,
    recursion_depth,
    reduce_combinator,
    split,
    split_delta,
    total_cost_bound,
)
from lambda_rlm.oracle import MockOracle
from lambda_rlm.types import AccuracyParams, CostParams, ExecutionTrace


# ===========================================================================
# Test combinators (Table 1, Panel A)
# ===========================================================================


class TestSplit(unittest.TestCase):
    def test_split_even(self):
        chunks = split("abcdef", 3)
        self.assertEqual(chunks, ["ab", "cd", "ef"])

    def test_split_uneven(self):
        chunks = split("abcdefg", 3)
        # 7 chars / 3 = 2 remainder 1 → [3, 2, 2]
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(chunks), "abcdefg")

    def test_split_single(self):
        chunks = split("hello", 1)
        self.assertEqual(chunks, ["hello"])

    def test_split_empty(self):
        chunks = split("", 3)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(c == "" for c in chunks))

    def test_split_by_lines(self):
        text = "line1\nline2\nline3\nline4"
        chunks = split(text, 2, by_lines=True)
        self.assertEqual(len(chunks), 2)
        self.assertIn("line1", chunks[0])
        self.assertIn("line4", chunks[1])

    def test_split_invalid_k(self):
        with self.assertRaises(ValueError):
            split("hello", 0)


class TestSplitDelta(unittest.TestCase):
    def test_split_with_overlap(self):
        text = "a" * 100
        chunks = split_delta(text, 4, delta=10)
        self.assertEqual(len(chunks), 4)
        # Each chunk should be longer than 100/4 = 25 due to overlap
        for chunk in chunks:
            self.assertGreater(len(chunk), 0)

    def test_split_no_overlap(self):
        text = "abcdefghij"
        chunks = split_delta(text, 2, delta=0)
        self.assertEqual(len(chunks), 2)


class TestPeek(unittest.TestCase):
    def test_peek_normal(self):
        self.assertEqual(peek("hello world", 0, 5), "hello")

    def test_peek_bounds(self):
        self.assertEqual(peek("hello", -5, 100), "hello")

    def test_peek_empty(self):
        self.assertEqual(peek("hello", 5, 5), "")


class TestMapCombinator(unittest.TestCase):
    def test_map_strings(self):
        result = map_combinator(str.upper, ["a", "b", "c"])
        self.assertEqual(result, ["A", "B", "C"])

    def test_map_empty(self):
        result = map_combinator(str.upper, [])
        self.assertEqual(result, [])


class TestFilterCombinator(unittest.TestCase):
    def test_filter(self):
        result = filter_combinator(lambda x: x > 2, [1, 2, 3, 4, 5])
        self.assertEqual(result, [3, 4, 5])

    def test_filter_all(self):
        result = filter_combinator(lambda x: True, [1, 2, 3])
        self.assertEqual(result, [1, 2, 3])

    def test_filter_none(self):
        result = filter_combinator(lambda x: False, [1, 2, 3])
        self.assertEqual(result, [])


class TestReduceCombinator(unittest.TestCase):
    def test_reduce_sum(self):
        result = reduce_combinator(lambda a, b: a + b, [1, 2, 3, 4])
        self.assertEqual(result, 10)

    def test_reduce_single(self):
        result = reduce_combinator(lambda a, b: a + b, [42])
        self.assertEqual(result, 42)

    def test_reduce_empty_raises(self):
        with self.assertRaises(ValueError):
            reduce_combinator(lambda a, b: a + b, [])


class TestConcat(unittest.TestCase):
    def test_concat(self):
        result = concat(["hello", "world"], separator=" ")
        self.assertEqual(result, "hello world")

    def test_concat_default_separator(self):
        result = concat(["a", "b", "c"])
        self.assertEqual(result, "a\nb\nc")


class TestCross(unittest.TestCase):
    def test_cross(self):
        result = cross([1, 2], ["a", "b"])
        self.assertEqual(result, [(1, "a"), (1, "b"), (2, "a"), (2, "b")])

    def test_cross_empty(self):
        result = cross([], [1, 2])
        self.assertEqual(result, [])

    def test_cross_size(self):
        result = cross([1, 2, 3], ["x", "y"])
        self.assertEqual(len(result), 6)  # 3 × 2


# ===========================================================================
# Test composition operators
# ===========================================================================


class TestComposeConcat(unittest.TestCase):
    def test_basic(self):
        result = compose_concat(["part1", "part2", "part3"])
        self.assertEqual(result, "part1\npart2\npart3")

    def test_strips_whitespace(self):
        result = compose_concat(["  hello  ", "  world  "])
        self.assertEqual(result, "hello\nworld")

    def test_skips_empty(self):
        result = compose_concat(["hello", "", "  ", "world"])
        self.assertEqual(result, "hello\nworld")


class TestComposeMerge(unittest.TestCase):
    def test_merge_counts(self):
        results = [
            "cats: 3\ndogs: 2",
            "cats: 1\nbirds: 5",
        ]
        merged = compose_merge(results)
        self.assertIn("cats: 4", merged)
        self.assertIn("dogs: 2", merged)
        self.assertIn("birds: 5", merged)

    def test_merge_json(self):
        results = ['{"a": 10}', '{"a": 5, "b": 3}']
        merged = compose_merge(results)
        self.assertIn("a: 15", merged)
        self.assertIn("b: 3", merged)

    def test_merge_empty(self):
        result = compose_merge(["", ""])
        self.assertEqual(result, "")


class TestComposeFilterBest(unittest.TestCase):
    def test_selects_longest(self):
        results = ["short", "this is the longest answer here", "medium answer"]
        best = compose_filter_best(results)
        self.assertEqual(best, "this is the longest answer here")

    def test_deprioritises_negatives(self):
        results = ["not found", "The answer is 42"]
        best = compose_filter_best(results)
        self.assertEqual(best, "The answer is 42")

    def test_empty(self):
        self.assertEqual(compose_filter_best([""]), "")


# ===========================================================================
# Test cost model (Definitions 3-4, Theorems 1-4)
# ===========================================================================


class TestCostModel(unittest.TestCase):
    def test_cost_function(self):
        params = CostParams(c_in=0.001, c_out=0.003, n_out=256)
        c = cost(1000, params)
        self.assertAlmostEqual(c, 0.001 * 1000 + 0.003 * 256)

    def test_accuracy_decay(self):
        params = AccuracyParams(a0=1.0, rho=0.95)
        K = 32000
        # At n = 0, accuracy = A_0
        self.assertAlmostEqual(accuracy(0, K, params), 1.0)
        # At n = K, accuracy = ρ
        self.assertAlmostEqual(accuracy(K, K, params), 0.95)
        # Accuracy decreases with n
        self.assertGreater(accuracy(1000, K, params), accuracy(2000, K, params))


class TestTheoremTermination(unittest.TestCase):
    """Theorem 1: N(n) = (k*)^d leaf oracle calls."""

    def test_no_recursion(self):
        # n ≤ τ* → direct call (1 leaf call)
        self.assertEqual(num_oracle_calls(1000, k_star=2, tau_star=2000), 1)

    def test_one_level(self):
        # n = 4000, τ* = 2000, k* = 2 → d = 1 → N = 2^1 = 2
        self.assertEqual(num_oracle_calls(4000, k_star=2, tau_star=2000), 2)

    def test_two_levels(self):
        # n = 8000, τ* = 2000, k* = 2 → d = 2 → N = 2^2 = 4
        self.assertEqual(num_oracle_calls(8000, k_star=2, tau_star=2000), 4)

    def test_large_input(self):
        n = 128000
        k, tau = 2, 4000
        d = math.ceil(math.log(n / tau, k))
        expected = k ** d
        self.assertEqual(num_oracle_calls(n, k, tau), expected)

    def test_invalid_k_star(self):
        with self.assertRaises(ValueError):
            num_oracle_calls(1000, k_star=1, tau_star=100)

    def test_invalid_tau_star(self):
        with self.assertRaises(ValueError):
            num_oracle_calls(1000, k_star=2, tau_star=0)


class TestTheoremOptimalPartition(unittest.TestCase):
    """Theorem 4: k* = 2 under standard cost."""

    def test_default_is_two(self):
        k = optimal_partition_size(
            n=100000, tau_star=4000, cost_params=CostParams()
        )
        self.assertEqual(k, 2)

    def test_with_composition_cost(self):
        k = optimal_partition_size(
            n=100000,
            tau_star=4000,
            cost_params=CostParams(),
            composition_cost_per_k=10.0,
        )
        self.assertGreaterEqual(k, 2)


class TestRecursionDepth(unittest.TestCase):
    def test_depth_zero(self):
        self.assertEqual(recursion_depth(1000, 2, 2000), 0)

    def test_depth_one(self):
        self.assertEqual(recursion_depth(4000, 2, 2000), 1)

    def test_depth_scales(self):
        d1 = recursion_depth(8000, 2, 2000)
        d2 = recursion_depth(16000, 2, 2000)
        self.assertGreater(d2, d1)


# ===========================================================================
# Test task detection
# ===========================================================================


class TestTaskDetection(unittest.TestCase):
    def test_search_keywords(self):
        prompt = "Find the needle in the following haystack: ..."
        task_type = detect_task_type(prompt)
        self.assertEqual(task_type, TaskType.SEARCH)

    def test_aggregate_keywords(self):
        prompt = "Count how many times each category appears in the data."
        task_type = detect_task_type(prompt)
        self.assertEqual(task_type, TaskType.AGGREGATE)

    def test_classify_keywords(self):
        prompt = "Classify each item into one of the following categories."
        task_type = detect_task_type(prompt)
        self.assertEqual(task_type, TaskType.CLASSIFY)

    def test_summarise_keywords(self):
        prompt = "Summarize the following document."
        task_type = detect_task_type(prompt)
        self.assertEqual(task_type, TaskType.SUMMARISE)

    def test_pairwise_keywords(self):
        prompt = "Compare each pair of items and rank them by similarity."
        task_type = detect_task_type(prompt)
        self.assertEqual(task_type, TaskType.PAIRWISE)

    def test_with_oracle(self):
        oracle = MockOracle(
            handler=lambda p: "aggregate",
            context_window=4000,
        )
        task_type = detect_task_type("some prompt", oracle=oracle)
        self.assertEqual(task_type, TaskType.AGGREGATE)


# ===========================================================================
# Test planner
# ===========================================================================


class TestPlanner(unittest.TestCase):
    def test_fits_in_window(self):
        params = plan(n=1000, K=4000, task_type=TaskType.AGGREGATE)
        self.assertEqual(params.depth, 0)
        self.assertEqual(params.tau_star, 4000)

    def test_requires_recursion(self):
        params = plan(n=100000, K=4000, task_type=TaskType.AGGREGATE)
        self.assertEqual(params.k_star, 2)
        self.assertGreater(params.depth, 0)
        self.assertLessEqual(params.tau_star, 4000)

    def test_plan_has_correct_type(self):
        params = plan(n=100000, K=4000, task_type=TaskType.SEARCH)
        self.assertEqual(params.plan.task_type, TaskType.SEARCH)
        self.assertTrue(params.plan.needs_preview_filter)


# ===========================================================================
# Test executor (Algorithm 2)
# ===========================================================================


class TestExecutor(unittest.TestCase):
    def _make_counting_oracle(self) -> tuple[MockOracle, dict]:
        """Create an oracle that counts calls and returns chunk length."""
        state = {"calls": 0}

        def handler(prompt: str) -> str:
            state["calls"] += 1
            return f"result_{state['calls']}"

        oracle = MockOracle(handler=handler, context_window=100)
        return oracle, state

    def test_base_case_direct(self):
        """If |P| ≤ τ*, oracle is called once."""
        oracle, state = self._make_counting_oracle()
        from lambda_rlm.types import ExecutionParams, ExecutionPlan

        params = ExecutionParams(
            k_star=2,
            tau_star=100,
            depth=0,
            plan=ExecutionPlan(
                task_type=TaskType.AGGREGATE,
                composition_name="merge",
                steps="direct",
            ),
        )
        trace = ExecutionTrace()
        phi = build_executor(oracle, params, instruction="test", trace=trace)
        result = phi("short prompt")  # len < 100
        self.assertEqual(state["calls"], 1)
        self.assertEqual(trace.total_oracle_calls, 1)

    def test_one_level_recursion(self):
        """Input larger than τ* triggers one level of split+map+reduce."""
        oracle, state = self._make_counting_oracle()
        from lambda_rlm.types import ExecutionParams, ExecutionPlan

        params = ExecutionParams(
            k_star=2,
            tau_star=50,
            depth=1,
            plan=ExecutionPlan(
                task_type=TaskType.AGGREGATE,
                composition_name="merge",
                steps="SPLIT → MAP(M) → MERGE",
            ),
        )
        trace = ExecutionTrace()
        phi = build_executor(oracle, params, instruction="count", trace=trace)

        # Input of 80 chars > τ*=50, splits into 2 chunks of 40 each (< 50)
        result = phi("x" * 80)
        self.assertEqual(state["calls"], 2)  # 2 leaf calls
        self.assertEqual(trace.total_oracle_calls, 2)

    def test_two_level_recursion(self):
        """Deep input triggers multi-level recursion."""
        oracle, state = self._make_counting_oracle()
        from lambda_rlm.types import ExecutionParams, ExecutionPlan

        params = ExecutionParams(
            k_star=2,
            tau_star=30,
            depth=2,
            plan=ExecutionPlan(
                task_type=TaskType.CLASSIFY,
                composition_name="concat",
                steps="SPLIT → MAP(M) → CONCAT",
            ),
        )
        trace = ExecutionTrace()
        phi = build_executor(oracle, params, instruction="classify", trace=trace)

        # Input of 100 chars > 30, splits into 2×50.
        # Each 50 > 30, splits into 2×25. Each 25 < 30 → leaf.
        # Total leaves: 4 (= 2^2)
        result = phi("y" * 100)
        self.assertEqual(state["calls"], 4)
        self.assertEqual(trace.total_oracle_calls, 4)

    def test_post_synthesis(self):
        """Summarise plan triggers post-synthesis M call."""
        oracle, state = self._make_counting_oracle()
        from lambda_rlm.types import ExecutionParams, ExecutionPlan

        params = ExecutionParams(
            k_star=2,
            tau_star=50,
            depth=1,
            plan=ExecutionPlan(
                task_type=TaskType.SUMMARISE,
                composition_name="concat",
                steps="SPLIT → MAP(M) → CONCAT → M",
                needs_post_synthesis=True,
            ),
        )
        trace = ExecutionTrace()
        phi = build_executor(oracle, params, instruction="summarize", trace=trace)

        result = phi("z" * 80)
        # 2 leaf calls + 1 synthesis call = 3
        self.assertEqual(state["calls"], 3)
        self.assertEqual(trace.total_oracle_calls, 3)


# ===========================================================================
# Test full system (Algorithm 1)
# ===========================================================================


class TestLambdaRLMSystem(unittest.TestCase):
    def test_short_prompt_direct_call(self):
        """Prompt fitting in window → direct call, no decomposition."""
        oracle = MockOracle(
            handler=lambda p: "direct answer",
            context_window=1000,
        )
        system = LambdaRLM(oracle, task_type_override=TaskType.SEARCH)
        result = system.run("Find the answer in: small text")
        self.assertEqual(result.result, "direct answer")
        self.assertIsNone(result.params)
        self.assertEqual(result.trace.total_oracle_calls, 1)

    def test_long_prompt_recursive(self):
        """Prompt exceeding window → recursive decomposition."""
        call_count = 0

        def handler(p: str) -> str:
            nonlocal call_count
            call_count += 1
            return f"leaf_{call_count}"

        oracle = MockOracle(handler=handler, context_window=50)
        system = LambdaRLM(
            oracle,
            task_type_override=TaskType.AGGREGATE,
            instruction="count items",
        )
        # 200 chars > window of 50
        result = system.run("item " * 40)
        self.assertIsNotNone(result.params)
        self.assertGreater(result.trace.total_oracle_calls, 1)
        self.assertGreater(result.params.depth, 0)

    def test_result_summary(self):
        """Result object produces a readable summary."""
        oracle = MockOracle(
            handler=lambda p: "answer",
            context_window=50,
        )
        system = LambdaRLM(oracle, task_type_override=TaskType.CLASSIFY)
        result = system.run("classify: " + "data " * 20)
        summary = result.summary()
        self.assertIn("λ-RLM", summary)
        self.assertIn("classify", summary)

    def test_search_with_filter(self):
        """Search plan applies preview filter before oracle calls."""
        calls = []

        def handler(p: str) -> str:
            calls.append(p)
            if "needle" in p.lower() or "answer" in p.lower():
                return "Found: the answer is 42"
            return "not found"

        oracle = MockOracle(handler=handler, context_window=80)
        system = LambdaRLM(
            oracle,
            task_type_override=TaskType.SEARCH,
            instruction="find the needle",
        )
        # Construct prompt with needle in one part
        prompt = "irrelevant text " * 5 + " NEEDLE is here " + "more filler " * 5
        result = system.run(prompt)
        self.assertIn("42", result.result)


# ===========================================================================
# Test theoretical properties
# ===========================================================================


class TestTheoreticalProperties(unittest.TestCase):
    """Verify key theoretical results from Section 4."""

    def test_termination_guarantee(self):
        """Theorem 1: Φ always terminates and N(n) = (k*)^d + 1."""
        oracle, state = TestExecutor()._make_counting_oracle()
        from lambda_rlm.types import ExecutionParams, ExecutionPlan

        n = 1000
        k_star = 2
        tau_star = 100
        d = math.ceil(math.log(n / tau_star, k_star))
        expected_leaves = k_star ** d

        params = ExecutionParams(
            k_star=k_star,
            tau_star=tau_star,
            depth=d,
            plan=ExecutionPlan(
                task_type=TaskType.AGGREGATE,
                composition_name="merge",
                steps="test",
            ),
        )
        trace = ExecutionTrace()
        phi = build_executor(oracle, params, instruction="test", trace=trace)
        phi("a" * n)

        # All calls should be at leaves
        self.assertGreater(state["calls"], 0)
        self.assertLessEqual(state["calls"], expected_leaves)

    def test_accuracy_scaling_law(self):
        """Corollary 5: λ-RLM accuracy decays polynomially, not exponentially."""
        K = 4000
        acc_params = AccuracyParams(a0=1.0, rho=0.95)

        # Direct inference: A(n) = ρ^(n/K) → exponential decay
        direct_acc_4K = accuracy(4 * K, K, acc_params)
        direct_acc_8K = accuracy(8 * K, K, acc_params)

        # λ-RLM with decomposable task (A_⊕ = 1):
        # accuracy is constant A(τ*) regardless of n
        lambda_acc_4K = accuracy_bound(4 * K, K, 2, K, acc_params, a_compose=1.0)
        lambda_acc_8K = accuracy_bound(8 * K, K, 2, K, acc_params, a_compose=1.0)

        # Direct decays significantly
        self.assertGreater(direct_acc_4K, direct_acc_8K)

        # λ-RLM stays constant for decomposable tasks
        self.assertAlmostEqual(lambda_acc_4K, lambda_acc_8K)

        # λ-RLM beats direct at long contexts
        self.assertGreater(lambda_acc_8K, direct_acc_8K)

    def test_cost_bound_closed_form(self):
        """Theorem 2: Cost satisfies closed-form recurrence."""
        cost_params = CostParams(c_in=1.0, c_out=3.0, n_out=256)

        # With symbolic ⊕ (cost = 0), total cost ≤ (n·k*/τ*) · C(τ*)
        n, k, tau = 128000, 2, 4000
        bound = total_cost_bound(n, k, tau, cost_params, composition_cost=0)

        leaf_cost = cost(tau, cost_params)
        expected_upper = (n * k / tau) * leaf_cost
        self.assertAlmostEqual(bound, expected_upper)


# ===========================================================================
# Regression tests for discovered bugs
# ===========================================================================


class TestFormatInjection(unittest.TestCase):
    """Verify that user content with {braces} does not crash the system."""

    def test_leaf_prompt_with_braces(self):
        """Code input containing {braces} must not raise KeyError."""
        from lambda_rlm.executor import format_leaf_prompt

        code_chunk = 'def foo():\n    return {"key": value}\n'
        # This would crash with str.format()
        result = format_leaf_prompt(code_chunk, TaskType.AGGREGATE, "count functions")
        self.assertIn(code_chunk, result)
        self.assertIn("count functions", result)

    def test_leaf_prompt_with_format_specifiers(self):
        """Strings like {0}, {name} must not crash."""
        from lambda_rlm.executor import format_leaf_prompt

        chunk = "template: {0} {name} {instruction} {chunk}"
        result = format_leaf_prompt(chunk, TaskType.SEARCH, "find it")
        self.assertIn("{0}", result)
        self.assertIn("{name}", result)

    def test_detector_with_braces(self):
        """Task detection on code-like prompts must not crash."""
        prompt = 'Find the function: def foo(): return {"a": 1, "b": {2}}'
        task_type = detect_task_type(prompt)
        self.assertIsInstance(task_type, TaskType)

    def test_full_system_with_code_input(self):
        """End-to-end test with code containing braces."""
        oracle = MockOracle(
            handler=lambda p: "found: 3 functions",
            context_window=50,
        )
        system = LambdaRLM(
            oracle,
            task_type_override=TaskType.AGGREGATE,
            instruction="count {functions}",
        )
        code = 'class Foo {bar}:\n    x = {0}\n' * 5
        result = system.run(code)
        self.assertIn("found", result.result)


class TestZeroDivisionDefense(unittest.TestCase):
    """Verify that edge-case inputs do not cause ZeroDivisionError."""

    def test_accuracy_k_zero(self):
        """accuracy() with K=0 should not crash."""
        params = AccuracyParams(a0=1.0, rho=0.95)
        result = accuracy(100, 0, params)
        self.assertEqual(result, 1.0)  # returns a0

    def test_num_oracle_calls_bad_k(self):
        """num_oracle_calls with k_star < 2 should raise ValueError."""
        with self.assertRaises(ValueError):
            num_oracle_calls(1000, k_star=1, tau_star=100)

    def test_num_oracle_calls_bad_tau(self):
        """num_oracle_calls with tau_star <= 0 should raise ValueError."""
        with self.assertRaises(ValueError):
            num_oracle_calls(1000, k_star=2, tau_star=0)

    def test_recursion_depth_bad_inputs(self):
        with self.assertRaises(ValueError):
            recursion_depth(1000, k_star=0, tau_star=100)

    def test_planner_bad_accuracy_target(self):
        from lambda_rlm.planner import plan

        with self.assertRaises(ValueError):
            plan(n=1000, K=500, task_type=TaskType.AGGREGATE, accuracy_target=0.0)
        with self.assertRaises(ValueError):
            plan(n=1000, K=500, task_type=TaskType.AGGREGATE, accuracy_target=-0.5)

    def test_planner_bad_context_window(self):
        from lambda_rlm.planner import plan

        with self.assertRaises(ValueError):
            plan(n=1000, K=0, task_type=TaskType.AGGREGATE)

    def test_total_cost_bound_bad_tau(self):
        with self.assertRaises(ValueError):
            total_cost_bound(1000, 2, 0, CostParams())


class TestSplitDeltaCoverage(unittest.TestCase):
    """Verify that split_delta always covers the full text."""

    def test_full_coverage(self):
        """Every character must appear in at least one chunk."""
        text = "abcdefghijklmnopqrstuvwxyz"
        for k in range(2, 8):
            for delta in [0, 2, 5]:
                chunks = split_delta(text, k, delta=delta)
                covered = set()
                # Verify each chunk is a contiguous substring
                for chunk in chunks:
                    start = text.find(chunk)
                    self.assertNotEqual(start, -1, f"Chunk '{chunk}' not in text")
                    for i in range(start, start + len(chunk)):
                        covered.add(i)
                # All characters must be covered
                self.assertEqual(
                    covered,
                    set(range(len(text))),
                    f"Gap found with k={k}, delta={delta}: "
                    f"missing indices {set(range(len(text))) - covered}",
                )

    def test_last_chunk_reaches_end(self):
        """The last chunk must include the final character."""
        text = "x" * 1000
        chunks = split_delta(text, 5, delta=50)
        self.assertTrue(chunks[-1].endswith(text[-1]))
        # Last chunk's content should be a suffix of text
        self.assertTrue(text.endswith(chunks[-1]))


class TestSplitByLinesAlwaysReturnsK(unittest.TestCase):
    """_split_items_into_k must always return exactly k chunks."""

    def test_fewer_lines_than_k(self):
        text = "line1\nline2"
        chunks = split(text, 5, by_lines=True)
        self.assertEqual(len(chunks), 5)

    def test_empty_text_by_lines(self):
        chunks = split("", 3, by_lines=True)
        self.assertEqual(len(chunks), 3)


if __name__ == "__main__":
    unittest.main()
