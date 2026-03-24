# λ-RLM: The Y-Combinator for LLMs

A typed functional runtime for long-context reasoning that replaces free-form recursive code generation with a compact library of pre-verified combinators grounded in λ-calculus.

Based on: Roy et al., *"The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus"*, [arXiv:2603.20105](https://arxiv.org/abs/2603.20105), 2026.

## The Problem

LLMs are bottlenecked by fixed context windows. Standard Recursive Language Models (RLMs) address this by letting the model write arbitrary Python in a REPL loop — but this introduces unpredictable control flow, non-termination, and a heavy "coding tax" on weaker models.

## The Solution

λ-RLM keeps the key insight of RLM (prompt-as-environment, recursive decomposition) but replaces open-ended code generation with a **typed functional runtime**:

```
λ-RLM ≡ fix(λf. λP. if |P| ≤ τ* then M(P)
                     else REDUCE(⊕, MAP(λpᵢ. f pᵢ, SPLIT(P, k*))))
```

- **The LLM is invoked only at leaf nodes** on sub-prompts guaranteed to fit within its context window
- **All control flow is deterministic** — split, map, filter, reduce are symbolic combinators
- **The Y-combinator ties the knot** — recursion is an explicit semantic object, not emergent model behavior
- **Formal guarantees** — termination, closed-form cost bounds, and polynomial (not exponential) accuracy decay

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Layer 1: Symbolic (Lambda Calculus)             │
│  SPLIT, MAP, FILTER, REDUCE, CROSS, CONCAT, PEEK│
│  Deterministic · Pre-verified · Zero cost        │
├─────────────────────────────────────────────────┤
│  Layer 2: Planning (Optimization)                │
│  k* = 2, τ* = min(K, n/k*), depth = ⌈logₖ(n/τ)⌉│
│  Pre-computed · Deterministic · Cost-constrained │
├─────────────────────────────────────────────────┤
│  Layer 3: Neural (β-Reductions at Leaves)        │
│  M(Pᵢ) where |Pᵢ| ≤ τ* ≤ K                     │
│  The ONLY uncertain component                    │
└─────────────────────────────────────────────────┘
```

## Quick Start

```bash
pip install -e .

# With LLM backends (optional)
pip install -e ".[openai]"      # OpenAI / vLLM / Ollama
pip install -e ".[anthropic]"   # Anthropic Claude
pip install -e ".[all]"         # All backends
```

### Basic Usage

```python
from lambda_rlm import LambdaRLM, TaskType
from lambda_rlm.oracle import OpenAIOracle

oracle = OpenAIOracle(model="gpt-4o-mini", context_window=128_000)
system = LambdaRLM(oracle, instruction="Count all animal mentions")

result = system.run(very_long_document)
print(result.result)
print(result.summary())
```

### Local Testing (No API Key)

```python
from lambda_rlm import LambdaRLM, TaskType
from lambda_rlm.oracle import MockOracle

oracle = MockOracle(handler=lambda p: "cats: 3", context_window=200)
system = LambdaRLM(oracle, task_type_override=TaskType.AGGREGATE)
result = system.run("long text " * 100)
```

### Supported Backends

| Backend | Class | Package |
|---------|-------|---------|
| OpenAI / vLLM / Ollama | `OpenAIOracle` | `openai` |
| Anthropic Claude | `AnthropicOracle` | `anthropic` |
| Custom | Subclass `BaseOracle` | — |

## Task Types

| Type | Complexity | Plan | Composition ⊕ |
|------|-----------|------|---------------|
| `SEARCH` | O(1) | SPLIT → MAP(PEEK) → FILTER → MAP(M) → BEST | FilterBest |
| `CLASSIFY` | O(n) | SPLIT → MAP(M) → CONCAT | Concat |
| `AGGREGATE` | O(n) | SPLIT → MAP(M) → MERGE | MergeCounts |
| `PAIRWISE` | O(n²) | SPLIT → MAP(M) → PARSE → FILTER → CROSS | CrossFilter |
| `SUMMARISE` | O(n) | SPLIT → MAP(M) → CONCAT → M | Concat + synthesis |
| `MULTI_HOP` | Variable | SPLIT_δ → MAP(PEEK) → FILTER → MAP(M) → M | FilterBest + synthesis |

Task type is auto-detected via a single LLM call, or can be set manually with `task_type_override`.

## Combinator Library

All combinators (except M) are **deterministic and pre-verified**:

```python
from lambda_rlm import split, peek, map_combinator, filter_combinator
from lambda_rlm import reduce_combinator, concat, cross

chunks = split(text, k=4)                                    # Σ* × N → [Σ*]
preview = peek(text, 0, 500)                                 # Σ* × N² → Σ*
results = map_combinator(process, chunks)                    # (α → β) × [α] → [β]
relevant = filter_combinator(is_relevant, chunks)            # (α → B) × [α] → [α]
total = reduce_combinator(lambda a, b: a + b, values)        # (β × β → β) × [β] → β
joined = concat(parts)                                       # [Σ*] → Σ*
pairs = cross(list_a, list_b)                                # [α] × [β] → [(α, β)]
```

## Theoretical Guarantees

| Theorem | Statement |
|---------|-----------|
| **Termination** (Thm 1) | Φ halts for all finite inputs. Leaf calls: N(n) = k*^d |
| **Cost Bound** (Thm 2) | T(n) ≤ (nk\*/τ\*) · C(τ\*) — closed-form, pre-computable |
| **Accuracy** (Thm 3) | Polynomial decay Ω(n⁻ᶜ), or constant for decomposable tasks |
| **Optimal Partition** (Thm 4) | k\* = 2 minimizes cost under standard pricing |
| **Scaling Law** (Cor 5) | Direct: A(n) = Θ(ρⁿ/ᴷ) exponential → λ-RLM: Ω(n⁻ᶜ) polynomial |

```python
from lambda_rlm import plan, num_oracle_calls, accuracy_bound

params = plan(n=500_000, K=32_000, task_type=TaskType.AGGREGATE)
# k*=2, τ*=32000, depth=4

calls = num_oracle_calls(500_000, params.k_star, params.tau_star)
# 16 leaf calls
```

## Project Structure

```
lambda_rlm/
├── types.py           # TaskType, ExecutionParams, REPLState, etc.
├── combinators.py     # SPLIT, PEEK, MAP, FILTER, REDUCE, CONCAT, CROSS
├── composition.py     # Composition operators ⊕ (FilterBest, Merge, Concat, CrossFilter)
├── oracle.py          # BaseOracle + OpenAI / Anthropic / Mock implementations
├── cost.py            # C(n), A(n), Theorems 1-4 in closed form
├── planner.py         # Optimal planning: (k*, τ*, d) — Table 1 Panel B
├── detector.py        # Task type detection (PEEK + single M call)
├── executor.py        # Recursive executor Φ — Y-combinator + Algorithm 2
└── system.py          # LambdaRLM main system (Algorithm 1, 5 phases)
tests/
└── test_lambda_rlm.py # 81 tests (combinators, composition, cost, theorems, executor, system)
examples/
└── demo.py            # 5 demos (mock, combinators, cost model, trace, API)
```

## Running Tests

```bash
python3 -m pytest tests/ -v
# or
python3 -m unittest tests.test_lambda_rlm -v
```

## Running the Demo

```bash
python3 -m examples.demo
```

## License

MIT
