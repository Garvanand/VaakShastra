"""
VaakShastra Pipeline State — Pydantic v2 models.

This is the single state object that flows through every LangGraph node.
Every mutation is explicit, every field is typed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class VaakState(BaseModel):
    """
    Immutable state record flowing through the VaakShastra LangGraph pipeline.

    LangGraph nodes return partial dicts that get merged into this state.
    We keep it as a Pydantic model for validation at the graph boundary,
    but internally LangGraph uses TypedDict-style state.
    """

    # ── Identity ─────────────────────────────────────────────────
    user_id: str = ""
    phone_number: str = ""
    message_id: str = ""
    session_id: str = ""

    # ── Input ────────────────────────────────────────────────────
    audio_url: str = ""          # WhatsApp media URL (temporary, expires in 5 min)
    audio_media_id: str = ""     # WhatsApp media ID (persists 7 days)
    audio_bytes: Optional[bytes] = Field(default=None, exclude=True)  # Raw WAV after conversion
    audio_format: str = "ogg"    # Original format from WhatsApp
    text_input: str = ""         # If user sent a text message instead of voice

    # ── ASR Output ───────────────────────────────────────────────
    transcript: str = ""
    transcript_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detected_language: Literal["hindi", "marathi", "bhojpuri", "unknown"] = "unknown"
    language: Literal["hindi", "marathi", "bhojpuri", "unknown"] = "unknown"
    asr_model_used: str = ""

    # ── Intent Extraction ────────────────────────────────────────
    intent: str = ""  # pm_kisan_check | ration_card_status | mandi_price_query | macro_create | macro_manage | unknown
    intent_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    entities: dict[str, Any] = Field(default_factory=dict)
    needs_clarification: bool = False
    clarification_reason: str = ""

    # ── Task Execution ───────────────────────────────────────────
    task_handler: str = ""       # Which handler to invoke
    task_result: dict[str, Any] = Field(default_factory=dict)
    task_error: Optional[str] = None
    cache_hit: bool = False

    # ── Response ─────────────────────────────────────────────────
    response_text: str = ""
    response_audio_bytes: Optional[bytes] = Field(default=None, exclude=True)
    response_audio_url: str = ""  # URL after uploading to WhatsApp media

    # ── Meta / Observability ─────────────────────────────────────
    error: Optional[str] = None
    error_node: Optional[str] = None
    processing_start_ts: float = Field(
        default_factory=lambda: datetime.now(timezone.utc).timestamp()
    )
    processing_time_ms: int = 0
    model_used: str = ""         # Primary LLM model that produced the intent
    fallback_triggered: bool = False
    tts_model_used: str = ""

    # ── Validators ───────────────────────────────────────────────

    @field_validator("phone_number")
    @classmethod
    def normalize_phone(cls, v: str) -> str:
        """Strip spaces, ensure starts with country code."""
        v = v.strip().replace(" ", "").replace("-", "")
        if v and not v.startswith("+"):
            if v.startswith("91") and len(v) >= 12:
                v = "+" + v
            elif len(v) == 10:
                v = "+91" + v
        return v

    @property
    def masked_phone(self) -> str:
        """Mask phone for logging: +91XXXXXXXX1234"""
        if len(self.phone_number) >= 8:
            return self.phone_number[:3] + "X" * (len(self.phone_number) - 7) + self.phone_number[-4:]
        return "XXXX"

    @property
    def elapsed_ms(self) -> int:
        """Milliseconds since processing started."""
        return int(
            (datetime.now(timezone.utc).timestamp() - self.processing_start_ts) * 1000
        )

    def set_error(self, error: str, node: str) -> dict[str, Any]:
        """Helper for nodes to set error state consistently."""
        return {
            "error": error,
            "error_node": node,
        }
