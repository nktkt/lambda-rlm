"""Neural oracle M — the ONLY source of uncertainty in λ-RLM.

Provides an abstract interface and concrete implementations for invoking
a base language model on bounded leaf sub-prompts.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any


class BaseOracle(ABC):
    """Abstract base class for a neural oracle M: Σ* → Σ*.

    The oracle is invoked ONLY at leaf nodes of the recursion tree,
    on sub-prompts guaranteed to fit within the context window K.
    """

    def __init__(self, context_window: int = 32_000):
        self.context_window = context_window
        self._call_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt."""

    def __call__(self, prompt: str) -> str:
        self._call_count += 1
        response = self.generate(prompt)
        return response

    def reset_stats(self) -> None:
        self._call_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "call_count": self._call_count,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
        }


class AsyncBaseOracle(ABC):
    """Async variant of the neural oracle."""

    def __init__(self, context_window: int = 32_000):
        self.context_window = context_window
        self._call_count = 0

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt."""

    async def __call__(self, prompt: str) -> str:
        self._call_count += 1
        return await self.generate(prompt)


# ---------------------------------------------------------------------------
# OpenAI-compatible implementation (works with vLLM, OpenAI, etc.)
# ---------------------------------------------------------------------------


class OpenAIOracle(BaseOracle):
    """Oracle backed by an OpenAI-compatible chat/completions API.

    Requires the ``openai`` package.  Set ``OPENAI_API_KEY`` and optionally
    ``OPENAI_BASE_URL`` for custom endpoints (e.g. vLLM, Ollama).
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        context_window: int = 128_000,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ):
        super().__init__(context_window=context_window)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "openai package is required for OpenAIOracle. "
                "Install with: pip install openai"
            ) from e

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    def generate(self, prompt: str) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        text = choice.message.content or ""

        if response.usage:
            self._total_input_tokens += response.usage.prompt_tokens
            self._total_output_tokens += response.usage.completion_tokens

        return text


class AsyncOpenAIOracle(AsyncBaseOracle):
    """Async variant of OpenAIOracle."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        context_window: int = 128_000,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ):
        super().__init__(context_window=context_window)
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            ) from e

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self._client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    async def generate(self, prompt: str) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Anthropic Claude implementation
# ---------------------------------------------------------------------------


class AnthropicOracle(BaseOracle):
    """Oracle backed by the Anthropic Claude API.

    Requires the ``anthropic`` package.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        context_window: int = 200_000,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ):
        super().__init__(context_window=context_window)
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "anthropic package is required for AnthropicOracle. "
                "Install with: pip install anthropic"
            ) from e

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
        )

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        self._total_input_tokens += response.usage.input_tokens
        self._total_output_tokens += response.usage.output_tokens
        return response.content[0].text


# ---------------------------------------------------------------------------
# Mock oracle for testing
# ---------------------------------------------------------------------------


class MockOracle(BaseOracle):
    """Deterministic mock oracle for testing.

    Returns a response derived from the prompt content, or a user-supplied
    function.
    """

    def __init__(
        self,
        handler: Any | None = None,
        context_window: int = 4_000,
    ):
        super().__init__(context_window=context_window)
        self._handler = handler

    def generate(self, prompt: str) -> str:
        if self._handler is not None:
            return self._handler(prompt)
        # Default: echo the first 200 characters as a summary
        preview = prompt[:200].replace("\n", " ")
        return f"[Oracle response for: {preview}...]"
