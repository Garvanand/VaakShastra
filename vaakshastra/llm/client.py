"""
VaakShastra LLM Client — Unified multi-provider fallback chain.

Fallback order:
  1. Anthropic Claude claude-opus-4-6 (extended thinking)
  2. Groq llama-3.3-70b-versatile (fast, cheap)
  3. OpenRouter gemini-2.5-pro (complex reasoning fallback)
  4. Groq llama-3.1-8b-instant (last resort, always available)

Includes per-provider cost tracking with daily budget enforcement.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

import anthropic
import httpx
from groq import AsyncGroq
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from vaakshastra.config import get_settings

# ── Cost per 1M tokens (USD) ────────────────────────────────────
# Updated pricing as of 2025. Adjust when providers change rates.
COST_TABLE: dict[str, dict[str, float]] = {
    "claude-opus-4-6-20250219": {"input": 15.0, "output": 75.0},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "google/gemini-2.5-pro": {"input": 1.25, "output": 10.0},
}


@dataclass
class LLMResponse:
    """Standardised response from any LLM provider."""

    content: str
    model_used: str
    provider: Literal["anthropic", "groq", "openrouter"]
    thinking_content: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    fallback_level: int = 0  # 0=primary, 1=first fallback, etc.
    cost_usd: float = 0.0
    raw_response: Optional[dict[str, Any]] = field(default=None, repr=False)


class LLMClient:
    """
    Unified LLM client with automatic failover.

    Usage:
        client = LLMClient()
        resp = await client.complete(
            messages=[{"role": "user", "content": "..."}],
            system="You are a helpful assistant.",
            task_type="intent_extraction",
            use_thinking=True,
        )
        print(resp.content, resp.model_used, resp.cost_usd)
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        # Lazy-init clients on first use
        self._anthropic: Optional[anthropic.AsyncAnthropic] = None
        self._groq: Optional[AsyncGroq] = None
        self._httpx: Optional[httpx.AsyncClient] = None
        self._redis: Any = None  # Lazy redis connection

    # ── Public API ───────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict[str, str]],
        system: str,
        task_type: Literal[
            "intent_extraction",
            "response_generation",
            "macro_extraction",
            "summarization",
        ],
        use_thinking: bool = False,
        thinking_budget: int = 4000,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """
        Route a completion request through the fallback chain.

        The chain tries providers in order. Each level catches errors
        and falls through to the next. If all fail, the last-resort
        Groq 8B model raises on failure (nothing left to try).
        """
        errors: list[str] = []

        # ── Level 0: Anthropic Claude claude-opus-4-6 ────────────────────
        if self._settings.anthropic_api_key and not await self._budget_exceeded():
            try:
                return await self._call_anthropic(
                    messages=messages,
                    system=system,
                    use_thinking=use_thinking,
                    thinking_budget=thinking_budget,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    fallback_level=0,
                )
            except Exception as exc:
                errors.append(f"anthropic: {exc!r}")
                logger.warning("Anthropic failed, falling back → Groq 70B | {}", exc)

        # ── Level 1: Groq llama-3.3-70b ──────────────────────────────
        if self._settings.groq_api_key:
            try:
                return await self._call_groq(
                    messages=messages,
                    system=system,
                    model=self._settings.groq_llm_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    fallback_level=1,
                )
            except Exception as exc:
                errors.append(f"groq-70b: {exc!r}")
                logger.warning("Groq 70B failed, falling back → OpenRouter | {}", exc)

        # ── Level 2: OpenRouter gemini-2.5-pro ───────────────────────
        if self._settings.openrouter_api_key:
            try:
                return await self._call_openrouter(
                    messages=messages,
                    system=system,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    fallback_level=2,
                )
            except Exception as exc:
                errors.append(f"openrouter: {exc!r}")
                logger.warning("OpenRouter failed, falling back → Groq 8B | {}", exc)

        # ── Level 3: Groq llama-3.1-8b (last resort) ────────────────
        if self._settings.groq_api_key:
            try:
                return await self._call_groq(
                    messages=messages,
                    system=system,
                    model=self._settings.groq_llm_model_fast,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    fallback_level=3,
                )
            except Exception as exc:
                errors.append(f"groq-8b: {exc!r}")

        raise RuntimeError(
            f"All LLM providers failed. Errors: {'; '.join(errors)}"
        )

    # ── Anthropic (Claude claude-opus-4-6 with extended thinking) ─────────

    async def _call_anthropic(
        self,
        messages: list[dict[str, str]],
        system: str,
        use_thinking: bool,
        thinking_budget: int,
        max_tokens: int,
        temperature: float,
        fallback_level: int,
    ) -> LLMResponse:
        client = self._get_anthropic_client()
        start = time.perf_counter()

        kwargs: dict[str, Any] = {
            "model": self._settings.anthropic_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }

        if use_thinking:
            # Extended thinking: temperature must be 1.0 (Anthropic requirement)
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget,
            }
            kwargs["temperature"] = 1.0
        else:
            kwargs["temperature"] = temperature

        response = await client.messages.create(**kwargs)
        latency_ms = int((time.perf_counter() - start) * 1000)

        # Extract content and thinking blocks
        content_text = ""
        thinking_text = ""
        for block in response.content:
            if block.type == "thinking":
                thinking_text += block.thinking
            elif block.type == "text":
                content_text += block.text

        cost = self._calculate_cost(
            self._settings.anthropic_model,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )
        await self._record_cost("anthropic", cost)

        logger.info(
            "Anthropic | model={} tokens_in={} tokens_out={} cost=${:.4f} latency={}ms thinking={}",
            self._settings.anthropic_model,
            response.usage.input_tokens,
            response.usage.output_tokens,
            cost,
            latency_ms,
            bool(thinking_text),
        )

        return LLMResponse(
            content=content_text,
            model_used=self._settings.anthropic_model,
            provider="anthropic",
            thinking_content=thinking_text or None,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            fallback_level=fallback_level,
            cost_usd=cost,
        )

    # ── Groq (Llama 70B / 8B) ───────────────────────────────────

    async def _call_groq(
        self,
        messages: list[dict[str, str]],
        system: str,
        model: str,
        max_tokens: int,
        temperature: float,
        fallback_level: int,
    ) -> LLMResponse:
        client = self._get_groq_client()
        start = time.perf_counter()

        full_messages = [{"role": "system", "content": system}] + messages

        response = await client.chat.completions.create(
            model=model,
            messages=full_messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        usage = response.usage
        cost = self._calculate_cost(
            model, usage.prompt_tokens, usage.completion_tokens
        )
        await self._record_cost("groq", cost)

        logger.info(
            "Groq | model={} tokens_in={} tokens_out={} cost=${:.6f} latency={}ms",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
            cost,
            latency_ms,
        )

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model_used=model,
            provider="groq",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            latency_ms=latency_ms,
            fallback_level=fallback_level,
            cost_usd=cost,
        )

    # ── OpenRouter (Gemini 2.5 Pro) ──────────────────────────────

    async def _call_openrouter(
        self,
        messages: list[dict[str, str]],
        system: str,
        max_tokens: int,
        temperature: float,
        fallback_level: int,
    ) -> LLMResponse:
        client = self._get_httpx_client()
        start = time.perf_counter()

        full_messages = [{"role": "system", "content": system}] + messages

        response = await client.post(
            f"{self._settings.openrouter_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._settings.openrouter_api_key}",
                "HTTP-Referer": self._settings.openrouter_site_url,
                "X-Title": self._settings.openrouter_app_name,
                "Content-Type": "application/json",
            },
            json={
                "model": self._settings.openrouter_model,
                "messages": full_messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        latency_ms = int((time.perf_counter() - start) * 1000)

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)

        cost = self._calculate_cost(
            self._settings.openrouter_model, input_tokens, output_tokens
        )
        await self._record_cost("openrouter", cost)

        logger.info(
            "OpenRouter | model={} tokens_in={} tokens_out={} cost=${:.4f} latency={}ms",
            self._settings.openrouter_model,
            input_tokens,
            output_tokens,
            cost,
            latency_ms,
        )

        return LLMResponse(
            content=choice,
            model_used=self._settings.openrouter_model,
            provider="openrouter",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            fallback_level=fallback_level,
            cost_usd=cost,
            raw_response=data,
        )

    # ── Cost Tracking ────────────────────────────────────────────

    def _calculate_cost(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        rates = COST_TABLE.get(model, {"input": 0.0, "output": 0.0})
        return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000

    async def _record_cost(self, provider: str, cost: float) -> None:
        """Record cost in Redis daily ledger. Best-effort — never crashes pipeline."""
        try:
            redis = await self._get_redis()
            if redis is None:
                return
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            key = f"vaakshastra:cost:{today}:{provider}"
            await redis.incrbyfloat(key, cost)
            await redis.expire(key, 86400 * 7)  # Keep 7 days of cost data

            if provider == "anthropic":
                total_key = f"vaakshastra:cost:{today}:anthropic"
                total = float(await redis.get(total_key) or 0)
                if total > self._settings.anthropic_daily_budget_usd * 0.5:
                    logger.warning(
                        "⚠️ Anthropic daily spend ${:.2f} / ${:.2f} budget",
                        total,
                        self._settings.anthropic_daily_budget_usd,
                    )
        except Exception as exc:
            logger.debug("Cost recording skipped (Redis unavailable): {}", exc)

    async def _budget_exceeded(self) -> bool:
        """Check if Anthropic daily budget is exceeded."""
        try:
            redis = await self._get_redis()
            if redis is None:
                return False
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            total = float(await redis.get(f"vaakshastra:cost:{today}:anthropic") or 0)
            if total >= self._settings.anthropic_daily_budget_usd:
                logger.warning(
                    "🛑 Anthropic daily budget EXCEEDED (${:.2f}). Forcing fallback.",
                    total,
                )
                return True
            return False
        except Exception:
            return False  # If Redis is down, allow Anthropic calls

    # ── Client Factories (lazy init) ─────────────────────────────

    def _get_anthropic_client(self) -> anthropic.AsyncAnthropic:
        if self._anthropic is None:
            self._anthropic = anthropic.AsyncAnthropic(
                api_key=self._settings.anthropic_api_key,
                timeout=30.0,
            )
        return self._anthropic

    def _get_groq_client(self) -> AsyncGroq:
        if self._groq is None:
            self._groq = AsyncGroq(api_key=self._settings.groq_api_key)
        return self._groq

    def _get_httpx_client(self) -> httpx.AsyncClient:
        if self._httpx is None:
            self._httpx = httpx.AsyncClient(timeout=60.0)
        return self._httpx

    async def _get_redis(self):
        """Lazy Redis connection. Returns None if unavailable."""
        if self._redis is None:
            try:
                import redis.asyncio as aioredis

                self._redis = aioredis.from_url(
                    self._settings.redis_url, decode_responses=True
                )
                await self._redis.ping()
            except Exception:
                self._redis = None
        return self._redis

    # ── Cleanup ──────────────────────────────────────────────────

    async def close(self) -> None:
        """Close all client connections gracefully."""
        if self._httpx:
            await self._httpx.aclose()
        if self._redis:
            await self._redis.close()


# ── Module-level singleton ───────────────────────────────────────

_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Get or create the singleton LLM client."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
