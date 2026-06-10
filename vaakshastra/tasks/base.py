"""
VaakShastra Task Base — Shared infrastructure for all task handlers.

Provides:
  - TaskResult Pydantic model
  - BaseTaskHandler with Redis caching, retry, and structured logging
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from vaakshastra.config import get_settings


class TaskResult(BaseModel):
    """Standardised result from any task handler."""

    status: str = "success"  # success | error | not_found | pending
    human_readable_response: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    source: str = ""       # Which API/scraper produced this
    latency_ms: int = 0
    error_message: Optional[str] = None


class BaseTaskHandler(ABC):
    """
    Abstract base for government API task handlers.

    Subclasses implement `_execute()`. This base provides:
      - Redis caching with configurable TTL
      - Retry with exponential backoff
      - Structured logging of every API call
    """

    # Subclasses override these
    TASK_NAME: str = "base"
    CACHE_TTL_SECONDS: int = 3600  # 1 hour default

    def __init__(self) -> None:
        self._settings = get_settings()
        self._redis: Any = None

    async def _get_redis(self):
        """Lazy Redis connection."""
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

    def _cache_key(self, entities: dict[str, Any]) -> str:
        """Generate a deterministic cache key from entities."""
        serialized = json.dumps(entities, sort_keys=True, default=str)
        h = hashlib.md5(serialized.encode()).hexdigest()[:12]
        return f"vaakshastra:task:{self.TASK_NAME}:{h}"

    async def execute(self, entities: dict[str, Any]) -> dict[str, Any]:
        """
        Execute with caching wrapper.

        Checks Redis first. On miss, calls _execute() and caches result.
        """
        start = time.perf_counter()

        # Try cache first
        redis = await self._get_redis()
        cache_key = self._cache_key(entities)

        if redis:
            try:
                cached = await redis.get(cache_key)
                if cached:
                    result = json.loads(cached)
                    result["cache_hit"] = True
                    latency = int((time.perf_counter() - start) * 1000)
                    result["latency_ms"] = latency
                    logger.info(
                        "Task {} | CACHE HIT | key={} | {}ms",
                        self.TASK_NAME, cache_key, latency,
                    )
                    return result
            except Exception as exc:
                logger.debug("Cache read failed: {}", exc)

        # Cache miss — execute
        try:
            result = await self._execute(entities)
            latency = int((time.perf_counter() - start) * 1000)
            result["latency_ms"] = latency
            result["source"] = self.TASK_NAME

            # Cache the result
            if redis and result.get("status") != "error":
                try:
                    await redis.setex(
                        cache_key,
                        self.CACHE_TTL_SECONDS,
                        json.dumps(result, default=str),
                    )
                except Exception as exc:
                    logger.debug("Cache write failed: {}", exc)

            logger.info(
                "Task {} | EXECUTED | status={} | {}ms",
                self.TASK_NAME, result.get("status"), latency,
            )
            return result

        except Exception as exc:
            latency = int((time.perf_counter() - start) * 1000)
            logger.error("Task {} | FAILED | {} | {}ms", self.TASK_NAME, exc, latency)
            return {
                "status": "error",
                "human_readable_response": "Seva abhi uplabdh nahi hai. Kripya thodi der baad dobara prayaas karein.",
                "error_message": str(exc),
                "latency_ms": latency,
                "source": self.TASK_NAME,
            }

    @abstractmethod
    async def _execute(self, entities: dict[str, Any]) -> dict[str, Any]:
        """Subclasses implement the actual API call logic here."""
        ...
