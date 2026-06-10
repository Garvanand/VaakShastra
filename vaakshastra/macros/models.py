"""
VaakShastra Voice Macros — Pydantic models and PostgreSQL schema.

A Voice Macro is a personalized, reusable automation created by speaking.
Example: "Jab bhi gehu ka bhav 2200 se upar jaaye, mujhe batao"
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class VoiceMacro(BaseModel):
    """A user-created voice automation."""

    macro_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    user_id: str
    phone_number: str
    raw_voice_transcript: str
    natural_language_description: str = ""

    trigger_type: Literal["price_threshold", "date_recurring", "event_based", "manual"]
    trigger_config: dict[str, Any] = Field(default_factory=dict)
    # price_threshold: {crop_code, threshold_price, direction: "above"|"below", location}
    # date_recurring:  {cron_expression, query_type, query_params}
    # event_based:     {event_type, conditions}

    action_type: Literal["notify", "query_and_notify", "log_only"] = "notify"
    action_config: dict[str, Any] = Field(default_factory=dict)

    is_active: bool = True
    language: str = "hindi"

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_triggered_at: Optional[datetime] = None
    trigger_count: int = 0
    last_error: Optional[str] = None


class MacroExtractionResult(BaseModel):
    """LLM output when analyzing if a voice message is a macro creation request."""

    is_macro: bool = False
    macro_type: Optional[str] = None  # "create" | "manage" | None
    trigger_type: Optional[str] = None
    trigger_config: dict[str, Any] = Field(default_factory=dict)
    action_type: str = "notify"
    action_config: dict[str, Any] = Field(default_factory=dict)
    natural_language_description: str = ""
    confidence: float = 0.0
    needs_clarification: bool = False
    clarification_question: str = ""

    # For macro management commands
    management_action: Optional[Literal["list", "delete", "deactivate"]] = None


class MacroTriggerEvaluation(BaseModel):
    """Result of evaluating a macro's trigger condition."""

    triggered: bool = False
    current_value: Any = None
    threshold_value: Any = None
    message: str = ""


# ══════════════════════════════════════════════════════════════════
# POSTGRESQL SCHEMA
# ══════════════════════════════════════════════════════════════════

MACROS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS voice_macros (
    macro_id        VARCHAR(12) PRIMARY KEY,
    user_id         VARCHAR(20) NOT NULL,
    phone_number    VARCHAR(20) NOT NULL,
    raw_voice_transcript TEXT NOT NULL,
    natural_language_description TEXT DEFAULT '',

    trigger_type    VARCHAR(20) NOT NULL CHECK (trigger_type IN ('price_threshold', 'date_recurring', 'event_based', 'manual')),
    trigger_config  JSONB NOT NULL DEFAULT '{}',

    action_type     VARCHAR(20) NOT NULL DEFAULT 'notify' CHECK (action_type IN ('notify', 'query_and_notify', 'log_only')),
    action_config   JSONB NOT NULL DEFAULT '{}',

    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    language        VARCHAR(10) NOT NULL DEFAULT 'hindi',

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_triggered_at TIMESTAMPTZ,
    trigger_count   INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT
);

-- Index for scheduled evaluation (find all active macros quickly)
CREATE INDEX IF NOT EXISTS idx_macros_active ON voice_macros (is_active) WHERE is_active = TRUE;

-- Index for user queries ("mere kaunse macros hain?")
CREATE INDEX IF NOT EXISTS idx_macros_user ON voice_macros (user_id, is_active);

-- Index for trigger type (evaluate all price_threshold macros together)
CREATE INDEX IF NOT EXISTS idx_macros_trigger_type ON voice_macros (trigger_type, is_active);
"""

USER_PROFILES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS user_profiles (
    phone_number    VARCHAR(20) PRIMARY KEY,
    preferred_language VARCHAR(10) DEFAULT 'hindi',
    detected_languages JSONB DEFAULT '[]',
    first_seen      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    total_interactions INTEGER NOT NULL DEFAULT 0,
    state           VARCHAR(5),
    district        VARCHAR(50)
);
"""
