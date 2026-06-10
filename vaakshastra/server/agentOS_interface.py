"""
VaakShastra AgentOS Interface — Cross-agent API for the 30-agent ecosystem.

Other AgentOS agents call these endpoints to:
  - Transcribe audio (any language)
  - Send voice messages to users
  - Query user language profiles
  - Register new intent handlers dynamically
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from vaakshastra.config import get_settings

router = APIRouter(prefix="/v1/agentOS", tags=["AgentOS Interface"])


# ── Request/Response Models ──────────────────────────────────────


class TranscriptionRequest(BaseModel):
    audio_url: str
    language_hint: Optional[str] = None
    agent_id: str = "unknown"


class TranscriptionResult(BaseModel):
    transcript: str
    confidence: float
    detected_language: str
    model_used: str
    latency_ms: int


class SpeakRequest(BaseModel):
    text: str
    language: str = "hindi"
    phone_number: str
    agent_id: str


class LanguageProfile(BaseModel):
    phone_number: str
    preferred_language: str = "hindi"
    detected_languages: list[str] = Field(default_factory=list)
    total_interactions: int = 0


class IntentHandlerRegistration(BaseModel):
    agent_id: str
    intent_patterns: list[str]
    handler_webhook: str


# ── Registered intent handlers (in-memory for MVP) ──────────────
_registered_handlers: dict[str, IntentHandlerRegistration] = {}


# ── Endpoints ────────────────────────────────────────────────────


@router.post("/transcribe", response_model=TranscriptionResult)
async def transcribe(req: TranscriptionRequest) -> TranscriptionResult:
    """
    Transcribe audio for any AgentOS agent.

    Downloads audio from URL, runs ASR pipeline, returns transcript.
    """
    logger.info("AgentOS transcribe | agent={} lang_hint={}", req.agent_id, req.language_hint)

    try:
        import httpx

        from vaakshastra.voice.asr import ASRService

        settings = get_settings()

        # Download audio
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(req.audio_url)
            resp.raise_for_status()
            audio_bytes = resp.content

        # Transcribe
        asr = ASRService()
        result = await asr.transcribe(
            audio_bytes=audio_bytes,
            language_hint=req.language_hint or "hi",
        )

        return TranscriptionResult(
            transcript=result.transcript,
            confidence=result.confidence,
            detected_language=result.language,
            model_used=result.model_used,
            latency_ms=result.latency_ms,
        )

    except Exception as exc:
        logger.error("AgentOS transcribe failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/speak")
async def speak(req: SpeakRequest) -> dict[str, Any]:
    """
    Send a voice message on behalf of any AgentOS agent.

    Synthesizes text to speech and sends via WhatsApp.
    """
    logger.info(
        "AgentOS speak | agent={} lang={} to={}",
        req.agent_id, req.language, req.phone_number[:6] + "XXXX",
    )

    try:
        from vaakshastra.voice.synthesizer import TTSService

        tts = TTSService()
        result = await tts.synthesize(req.text, req.language)

        if result:
            # Upload and send via WhatsApp
            from vaakshastra.pipeline.graph import send_whatsapp

            state = {
                "phone_number": req.phone_number,
                "response_text": req.text,
                "response_audio_bytes": result["audio_bytes"],
            }
            await send_whatsapp(state)
            return {"status": "sent", "type": "audio", "model_used": result["model_used"]}
        else:
            # Text fallback
            from vaakshastra.server.webhook import _send_text_message

            await _send_text_message(req.phone_number, req.text)
            return {"status": "sent", "type": "text"}

    except Exception as exc:
        logger.error("AgentOS speak failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/user-language-profile/{phone_number}", response_model=LanguageProfile)
async def get_user_language_profile(phone_number: str) -> LanguageProfile:
    """
    Returns user's language profile based on interaction history.
    """
    try:
        import asyncpg

        settings = get_settings()
        db_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(db_url)

        row = await conn.fetchrow(
            "SELECT * FROM user_profiles WHERE phone_number = $1", phone_number
        )
        await conn.close()

        if row:
            return LanguageProfile(
                phone_number=row["phone_number"],
                preferred_language=row["preferred_language"],
                detected_languages=row["detected_languages"] or [],
                total_interactions=row["total_interactions"],
            )
    except Exception as exc:
        logger.debug("User profile lookup failed: {}", exc)

    # Default profile
    return LanguageProfile(phone_number=phone_number)


@router.post("/register-intent-handler")
async def register_intent_handler(reg: IntentHandlerRegistration) -> dict[str, Any]:
    """
    Other AgentOS agents register new intent patterns.

    When VaakShastra encounters a matching intent, it forwards
    the request to the registered webhook.
    """
    logger.info(
        "AgentOS intent registration | agent={} patterns={}",
        reg.agent_id, reg.intent_patterns,
    )

    _registered_handlers[reg.agent_id] = reg

    return {
        "status": "registered",
        "agent_id": reg.agent_id,
        "patterns_count": len(reg.intent_patterns),
        "total_registered_agents": len(_registered_handlers),
    }


def get_registered_handlers() -> dict[str, IntentHandlerRegistration]:
    """Access registered handlers from other modules."""
    return _registered_handlers
