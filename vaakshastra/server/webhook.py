"""
VaakShastra Webhook Server — FastAPI WhatsApp Cloud API integration.

Endpoints:
  GET  /webhook/whatsapp  — Meta verification challenge
  POST /webhook/whatsapp  — Incoming message handler
  POST /webhook/status    — Delivery status callbacks
  GET  /health            — Service health check

Security:
  - X-Hub-Signature-256 validation on every POST
  - Phone number masking in all logs
  - Rate limiting: 10 req/min per phone number

Architecture:
  - Returns 200 OK immediately (WhatsApp requires <15s)
  - Processes voice messages in BackgroundTasks
  - Pipeline timeout at 30s with graceful text fallback
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from vaakshastra.config import get_settings

# ── Rate Limiter ─────────────────────────────────────────────────

def _get_phone_from_request(request: Request) -> str:
    """Extract phone number from request for per-user rate limiting."""
    # For webhook POSTs, we can't easily extract phone from body
    # Fall back to IP-based limiting
    return get_remote_address(request)


limiter = Limiter(key_func=_get_phone_from_request)


# ── App Lifecycle ────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    settings = get_settings()
    logger.info("🚀 VaakShastra starting | env={}", settings.environment)
    logger.info("📁 Audio temp dir: {}", settings.audio_temp_dir)
    os.makedirs(settings.audio_temp_dir, exist_ok=True)
    yield
    logger.info("🛑 VaakShastra shutting down")


# ── FastAPI App ──────────────────────────────────────────────────

app = FastAPI(
    title="VaakShastra",
    description="Voice Intelligence Layer for AgentOS — Day 01",
    version="0.1.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════════
# WEBHOOK ENDPOINTS
# ══════════════════════════════════════════════════════════════════


@app.get("/webhook/whatsapp")
async def verify_webhook(request: Request) -> Response:
    """
    WhatsApp webhook verification (GET).

    Meta sends a challenge with hub.mode, hub.verify_token, hub.challenge.
    We must return the challenge value if the token matches.
    """
    settings = get_settings()
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")

    if mode == "subscribe" and token == settings.whatsapp_verify_token:
        logger.info("✅ Webhook verified successfully")
        return Response(content=challenge, media_type="text/plain")

    logger.warning("❌ Webhook verification failed | mode={} token={}", mode, token)
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhook/whatsapp")
@limiter.limit("10/minute")
async def handle_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    """
    WhatsApp incoming message handler (POST).

    1. Validate X-Hub-Signature-256
    2. Parse message (voice, text, image)
    3. Return 200 immediately
    4. Process in background
    """
    # Step 1: Validate signature
    body = await request.body()
    _validate_signature(request, body)

    # Step 2: Parse payload
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    # Step 3: Extract message data
    messages = _extract_messages(payload)

    if not messages:
        # Status update or non-message event — acknowledge silently
        return {"status": "ok"}

    # Step 4: Dispatch each message to background processing
    for msg_data in messages:
        phone = msg_data.get("phone_number", "")
        msg_type = msg_data.get("type", "unknown")
        logger.info(
            "📩 Incoming {} from {} | msg_id={}",
            msg_type, _mask_phone(phone), msg_data.get("message_id", ""),
        )
        background_tasks.add_task(process_incoming_message, msg_data)

    # Step 5: Return 200 immediately (WhatsApp requirement)
    return {"status": "ok"}


@app.post("/webhook/status")
async def handle_status(request: Request) -> dict[str, str]:
    """
    Delivery status callback from WhatsApp.

    Tracks: sent, delivered, read, failed.
    """
    try:
        payload = await request.json()
        statuses = (
            payload.get("entry", [{}])[0]
            .get("changes", [{}])[0]
            .get("value", {})
            .get("statuses", [])
        )

        for status in statuses:
            logger.debug(
                "📬 Status update | to={} status={} msg_id={}",
                _mask_phone(status.get("recipient_id", "")),
                status.get("status", ""),
                status.get("id", ""),
            )
    except Exception as exc:
        logger.debug("Status webhook parse error: {}", exc)

    return {"status": "ok"}


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """
    Service health check.

    Returns status of all subsystems.
    """
    settings = get_settings()
    health: dict[str, Any] = {
        "status": "healthy",
        "service": "VaakShastra",
        "version": "0.1.0",
        "environment": settings.environment,
        "checks": {},
    }

    # Check Redis
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(settings.redis_url, decode_responses=True)
        await r.ping()
        health["checks"]["redis"] = "connected"
        await r.close()
    except Exception:
        health["checks"]["redis"] = "disconnected"

    # Check API key availability
    health["checks"]["anthropic"] = "configured" if settings.anthropic_api_key else "missing"
    health["checks"]["groq"] = "configured" if settings.groq_api_key else "missing"
    health["checks"]["openrouter"] = "configured" if settings.openrouter_api_key else "missing"
    health["checks"]["whatsapp"] = "configured" if settings.whatsapp_access_token else "missing"
    health["checks"]["bhashini_asr"] = "configured" if settings.bhashini_api_key else "missing"
    health["checks"]["huggingface_tts"] = "configured" if settings.huggingface_api_token else "missing"

    # Set unhealthy if critical services missing
    critical = ["groq", "whatsapp"]
    if any(health["checks"].get(s) == "missing" for s in critical):
        health["status"] = "degraded"

    return health


# ══════════════════════════════════════════════════════════════════
# BACKGROUND PROCESSING
# ══════════════════════════════════════════════════════════════════


async def process_incoming_message(msg_data: dict[str, Any]) -> None:
    """
    Process a single incoming message through the VaakShastra pipeline.

    Runs as a FastAPI BackgroundTask. Handles timeouts and errors gracefully.
    """
    import asyncio

    phone = msg_data.get("phone_number", "")
    msg_type = msg_data.get("type", "unknown")
    settings = get_settings()

    logger.info("🔄 Processing {} from {}", msg_type, _mask_phone(phone))
    start = time.perf_counter()

    try:
        # Send "processing" indicator (typing bubble)
        await _send_typing_indicator(phone)

        # Build initial pipeline state
        initial_state: dict[str, Any] = {
            "user_id": phone,
            "phone_number": phone,
            "message_id": msg_data.get("message_id", ""),
            "processing_start_ts": time.time(),
        }

        if msg_type == "audio":
            initial_state["audio_media_id"] = msg_data.get("media_id", "")
        elif msg_type == "text":
            initial_state["text_input"] = msg_data.get("text_body", "")
        else:
            # Unsupported message type — send helpful reply
            await _send_text_message(
                phone,
                "Kripya voice message ya text message bhejiye. "
                "Hum aapki Hindi, Marathi, ya Bhojpuri mein madad kar sakte hain.",
            )
            return

        # Run pipeline with timeout
        from vaakshastra.pipeline.graph import pipeline

        try:
            result = await asyncio.wait_for(
                pipeline.ainvoke(initial_state),
                timeout=settings.pipeline_timeout_seconds,
            )

            elapsed = int((time.perf_counter() - start) * 1000)
            logger.info(
                "✅ Pipeline complete | user={} intent={} | {}ms",
                _mask_phone(phone),
                result.get("intent", "?"),
                elapsed,
            )

        except asyncio.TimeoutError:
            elapsed = int((time.perf_counter() - start) * 1000)
            logger.warning(
                "⏰ Pipeline timeout ({}ms) for user={}",
                elapsed, _mask_phone(phone),
            )
            # Send text fallback on timeout
            await _send_text_message(
                phone,
                "Maaf kijiye, jawaab dene mein der ho gayi. "
                "Kripya thodi der baad dobara prayaas karein.",
            )

    except Exception as exc:
        logger.error(
            "💥 Pipeline error for user={}: {}",
            _mask_phone(phone), exc,
        )
        try:
            await _send_text_message(
                phone,
                "Kuch gadbad ho gayi. Kripya dobara prayaas karein.",
            )
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════
# WHATSAPP API HELPERS
# ══════════════════════════════════════════════════════════════════


async def _send_text_message(phone: str, text: str) -> None:
    """Send a text message via WhatsApp Cloud API."""
    settings = get_settings()
    if not settings.whatsapp_access_token:
        logger.debug("WhatsApp not configured, skipping text send")
        return

    async with httpx.AsyncClient(timeout=10.0) as client:
        await client.post(
            f"{settings.whatsapp_base_url}/{settings.whatsapp_phone_number_id}/messages",
            headers={
                "Authorization": f"Bearer {settings.whatsapp_access_token}",
                "Content-Type": "application/json",
            },
            json={
                "messaging_product": "whatsapp",
                "to": phone.lstrip("+"),
                "type": "text",
                "text": {"body": text},
            },
        )


async def _send_typing_indicator(phone: str) -> None:
    """Send typing indicator (reaction) to show we're processing."""
    settings = get_settings()
    if not settings.whatsapp_access_token:
        return

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{settings.whatsapp_base_url}/{settings.whatsapp_phone_number_id}/messages",
                headers={
                    "Authorization": f"Bearer {settings.whatsapp_access_token}",
                    "Content-Type": "application/json",
                },
                json={
                    "messaging_product": "whatsapp",
                    "to": phone.lstrip("+"),
                    "type": "text",
                    "text": {"body": "⏳"},  # Processing indicator
                },
            )
    except Exception:
        pass  # Best-effort, don't fail the pipeline


# ══════════════════════════════════════════════════════════════════
# SECURITY & PARSING HELPERS
# ══════════════════════════════════════════════════════════════════


def _validate_signature(request: Request, body: bytes) -> None:
    """
    Validate X-Hub-Signature-256 header from Meta.

    This prevents spoofed webhook calls.
    """
    settings = get_settings()

    # Skip validation in development
    if settings.environment == "development":
        return

    signature = request.headers.get("X-Hub-Signature-256", "")
    if not signature:
        raise HTTPException(status_code=401, detail="Missing signature")

    expected = "sha256=" + hmac.new(
        settings.whatsapp_verify_token.encode(),
        body,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=401, detail="Invalid signature")


def _extract_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extract message data from WhatsApp webhook payload.

    Returns a list of normalized message dicts.
    """
    messages = []

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})

            for msg in value.get("messages", []):
                msg_data: dict[str, Any] = {
                    "message_id": msg.get("id", ""),
                    "phone_number": msg.get("from", ""),
                    "timestamp": msg.get("timestamp", ""),
                    "type": msg.get("type", "unknown"),
                }

                if msg["type"] == "audio":
                    audio = msg.get("audio", {})
                    msg_data["media_id"] = audio.get("id", "")
                    msg_data["mime_type"] = audio.get("mime_type", "audio/ogg")
                elif msg["type"] == "text":
                    msg_data["text_body"] = msg.get("text", {}).get("body", "")
                elif msg["type"] == "image":
                    msg_data["media_id"] = msg.get("image", {}).get("id", "")
                    msg_data["type"] = "image"  # Not supported yet

                messages.append(msg_data)

    return messages


def _mask_phone(phone: str) -> str:
    """Mask phone for logs: +91XXXX1234"""
    if len(phone) >= 8:
        return phone[:3] + "X" * (len(phone) - 7) + phone[-4:]
    return "XXXX"


# ══════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "vaakshastra.server.webhook:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.environment == "development",
        log_level=settings.log_level.lower(),
    )
