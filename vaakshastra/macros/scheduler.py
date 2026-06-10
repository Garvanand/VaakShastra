"""
VaakShastra Macro Scheduler — Evaluate and trigger voice macros.

Uses APScheduler (lightweight Celery alternative) to:
  - Run every 30 minutes
  - Load active macros from PostgreSQL
  - Evaluate trigger conditions (e.g., price thresholds)
  - Send WhatsApp notifications for triggered macros

Also handles macro CRUD operations.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from loguru import logger

from vaakshastra.config import get_settings
from vaakshastra.macros.models import (
    MACROS_TABLE_SQL,
    USER_PROFILES_TABLE_SQL,
    MacroTriggerEvaluation,
    VoiceMacro,
)


class MacroStore:
    """PostgreSQL-backed macro storage with asyncpg."""

    def __init__(self) -> None:
        self._pool = None

    async def _get_pool(self):
        if self._pool is None:
            try:
                import asyncpg

                settings = get_settings()
                # Strip the asyncpg prefix from the URL
                db_url = settings.database_url.replace(
                    "postgresql+asyncpg://", "postgresql://"
                )
                self._pool = await asyncpg.create_pool(db_url, min_size=1, max_size=5)
                # Initialize tables
                async with self._pool.acquire() as conn:
                    await conn.execute(MACROS_TABLE_SQL)
                    await conn.execute(USER_PROFILES_TABLE_SQL)
            except Exception as exc:
                logger.warning("PostgreSQL connection failed: {}", exc)
                self._pool = None
        return self._pool

    async def save_macro(self, macro: VoiceMacro) -> bool:
        """Save a new macro to PostgreSQL."""
        pool = await self._get_pool()
        if not pool:
            return False

        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO voice_macros
                        (macro_id, user_id, phone_number, raw_voice_transcript,
                         natural_language_description, trigger_type, trigger_config,
                         action_type, action_config, is_active, language, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    ON CONFLICT (macro_id) DO UPDATE SET
                        trigger_config = EXCLUDED.trigger_config,
                        is_active = EXCLUDED.is_active
                    """,
                    macro.macro_id,
                    macro.user_id,
                    macro.phone_number,
                    macro.raw_voice_transcript,
                    macro.natural_language_description,
                    macro.trigger_type,
                    json.dumps(macro.trigger_config),
                    macro.action_type,
                    json.dumps(macro.action_config),
                    macro.is_active,
                    macro.language,
                    macro.created_at,
                )
            logger.info("Macro saved | id={} user={}", macro.macro_id, macro.user_id)
            return True
        except Exception as exc:
            logger.error("Failed to save macro: {}", exc)
            return False

    async def get_active_macros(
        self, trigger_type: Optional[str] = None
    ) -> list[VoiceMacro]:
        """Load all active macros, optionally filtered by trigger type."""
        pool = await self._get_pool()
        if not pool:
            return []

        try:
            async with pool.acquire() as conn:
                if trigger_type:
                    rows = await conn.fetch(
                        "SELECT * FROM voice_macros WHERE is_active = TRUE AND trigger_type = $1",
                        trigger_type,
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM voice_macros WHERE is_active = TRUE"
                    )

            return [self._row_to_macro(row) for row in rows]
        except Exception as exc:
            logger.error("Failed to load macros: {}", exc)
            return []

    async def get_user_macros(self, user_id: str) -> list[VoiceMacro]:
        """Get all macros for a specific user."""
        pool = await self._get_pool()
        if not pool:
            return []

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM voice_macros WHERE user_id = $1 AND is_active = TRUE ORDER BY created_at DESC",
                    user_id,
                )
            return [self._row_to_macro(row) for row in rows]
        except Exception as exc:
            logger.error("Failed to load user macros: {}", exc)
            return []

    async def deactivate_macro(self, macro_id: str, user_id: str) -> bool:
        """Deactivate a macro."""
        pool = await self._get_pool()
        if not pool:
            return False

        try:
            async with pool.acquire() as conn:
                result = await conn.execute(
                    "UPDATE voice_macros SET is_active = FALSE WHERE macro_id = $1 AND user_id = $2",
                    macro_id,
                    user_id,
                )
            return "UPDATE 1" in result
        except Exception as exc:
            logger.error("Failed to deactivate macro: {}", exc)
            return False

    async def deactivate_last_macro(self, user_id: str) -> Optional[str]:
        """Deactivate user's most recently created active macro. Returns its description."""
        pool = await self._get_pool()
        if not pool:
            return None

        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    UPDATE voice_macros SET is_active = FALSE
                    WHERE macro_id = (
                        SELECT macro_id FROM voice_macros
                        WHERE user_id = $1 AND is_active = TRUE
                        ORDER BY created_at DESC LIMIT 1
                    )
                    RETURNING natural_language_description
                    """,
                    user_id,
                )
            return row["natural_language_description"] if row else None
        except Exception as exc:
            logger.error("Failed to deactivate last macro: {}", exc)
            return None

    async def record_trigger(self, macro_id: str) -> None:
        """Update trigger count and last_triggered_at."""
        pool = await self._get_pool()
        if not pool:
            return

        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE voice_macros
                    SET trigger_count = trigger_count + 1,
                        last_triggered_at = $2
                    WHERE macro_id = $1
                    """,
                    macro_id,
                    datetime.now(timezone.utc),
                )
        except Exception as exc:
            logger.error("Failed to record trigger: {}", exc)

    def _row_to_macro(self, row) -> VoiceMacro:
        """Convert asyncpg Row to VoiceMacro."""
        return VoiceMacro(
            macro_id=row["macro_id"],
            user_id=row["user_id"],
            phone_number=row["phone_number"],
            raw_voice_transcript=row["raw_voice_transcript"],
            natural_language_description=row["natural_language_description"],
            trigger_type=row["trigger_type"],
            trigger_config=json.loads(row["trigger_config"]) if isinstance(row["trigger_config"], str) else row["trigger_config"],
            action_type=row["action_type"],
            action_config=json.loads(row["action_config"]) if isinstance(row["action_config"], str) else row["action_config"],
            is_active=row["is_active"],
            language=row["language"],
            created_at=row["created_at"],
            last_triggered_at=row["last_triggered_at"],
            trigger_count=row["trigger_count"],
            last_error=row["last_error"],
        )

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()


# ══════════════════════════════════════════════════════════════════
# MACRO EVALUATOR (runs on schedule)
# ══════════════════════════════════════════════════════════════════


async def evaluate_price_threshold_macros() -> int:
    """
    Evaluate all active price_threshold macros.

    Called every 30 minutes by APScheduler.
    Returns count of triggered macros.
    """
    store = MacroStore()
    triggered_count = 0

    try:
        macros = await store.get_active_macros(trigger_type="price_threshold")
        if not macros:
            logger.debug("No active price_threshold macros to evaluate")
            return 0

        logger.info("Evaluating {} price_threshold macros", len(macros))

        for macro in macros:
            try:
                evaluation = await _evaluate_price_macro(macro)

                if evaluation.triggered:
                    await _send_macro_notification(macro, evaluation)
                    await store.record_trigger(macro.macro_id)
                    triggered_count += 1
                    logger.info(
                        "🔔 Macro triggered | id={} user={} | {}",
                        macro.macro_id, macro.user_id, evaluation.message,
                    )
            except Exception as exc:
                logger.warning(
                    "Macro evaluation failed | id={}: {}",
                    macro.macro_id, exc,
                )

    except Exception as exc:
        logger.error("Macro evaluation batch failed: {}", exc)
    finally:
        await store.close()

    return triggered_count


async def _evaluate_price_macro(macro: VoiceMacro) -> MacroTriggerEvaluation:
    """Evaluate a single price threshold macro against current mandi data."""
    from vaakshastra.tasks.mandi_prices import MandiPriceHandler

    config = macro.trigger_config
    crop_code = config.get("crop_code", "")
    threshold = float(config.get("threshold_price", 0))
    direction = config.get("direction", "above")
    location = config.get("location", "")

    handler = MandiPriceHandler()
    result = await handler.execute({
        "crop_code": crop_code,
        "location": location,
    })

    if result.get("status") != "success":
        return MacroTriggerEvaluation(triggered=False, message="Price data unavailable")

    try:
        current_price = float(result.get("modal_price", 0))
    except (ValueError, TypeError):
        return MacroTriggerEvaluation(triggered=False, message="Cannot parse price")

    triggered = False
    if direction == "above" and current_price > threshold:
        triggered = True
    elif direction == "below" and current_price < threshold:
        triggered = True

    return MacroTriggerEvaluation(
        triggered=triggered,
        current_value=current_price,
        threshold_value=threshold,
        message=f"{crop_code} price {current_price} {'>' if direction == 'above' else '<'} {threshold}",
    )


async def _send_macro_notification(
    macro: VoiceMacro, evaluation: MacroTriggerEvaluation
) -> None:
    """Send WhatsApp notification for a triggered macro."""
    from vaakshastra.server.webhook import _send_text_message

    crop = macro.trigger_config.get("crop_code", "fasal")
    current = evaluation.current_value
    threshold = evaluation.threshold_value
    direction = macro.trigger_config.get("direction", "above")
    location = macro.trigger_config.get("location", "mandi")

    if macro.language == "marathi":
        message = (
            f"🔔 Tumcha alert! {crop} cha bhaav {location} madhe "
            f"{current} rupaye zhaala aahe, jo tumchya {threshold} rupaye "
            f"{'peksha jaast' if direction == 'above' else 'peksha kami'} aahe."
        )
    else:
        message = (
            f"🔔 Aapka alert! {crop} ka bhav {location} mein "
            f"{current} rupaye ho gaya hai, jo aapke {threshold} rupaye "
            f"{'se zyada' if direction == 'above' else 'se kam'} hai."
        )

    await _send_text_message(macro.phone_number, message)


# ══════════════════════════════════════════════════════════════════
# APSCHEDULER SETUP
# ══════════════════════════════════════════════════════════════════


def setup_macro_scheduler():
    """
    Initialize APScheduler for macro evaluation.

    Runs evaluate_price_threshold_macros every 30 minutes.
    Call this during FastAPI startup.
    """
    import asyncio

    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from apscheduler.triggers.interval import IntervalTrigger

    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        evaluate_price_threshold_macros,
        trigger=IntervalTrigger(minutes=30),
        id="macro_price_evaluator",
        name="Evaluate price threshold macros",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("📅 Macro scheduler started (every 30 min)")
    return scheduler
