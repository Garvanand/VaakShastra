"""
VaakShastra LangGraph Pipeline — Core voice processing graph.

Nodes:
  ingest_voice → transcribe_audio → extract_intent → route_task →
  execute_task → generate_response → synthesize_voice → send_whatsapp

Conditional edges:
  - transcript confidence < 0.7 → ask_clarification
  - intent == "unknown" → fallback_handler
  - task error → graceful_error_response

Each node logs entry/exit with duration and has explicit error handling.
"""

from __future__ import annotations

import json
import time
from typing import Any, TypedDict, Annotated, Optional

import httpx
from langgraph.graph import StateGraph, START, END
from loguru import logger

from vaakshastra.config import get_settings
from vaakshastra.llm.client import get_llm_client
from vaakshastra.voice.asr import ASRService, convert_to_wav_16k
from prompts.intent_extraction import (
    SYSTEM_PROMPT as INTENT_SYSTEM_PROMPT,
    OPENROUTER_SYSTEM_PROMPT,
    IntentResult,
    build_intent_messages,
    calibrate_intent_confidence,
)
from prompts.response_generation import (
    ERROR_MESSAGES,
    CLOSING_PHRASES,
    prepare_response_text,
)


# ══════════════════════════════════════════════════════════════════
# GRAPH STATE (TypedDict for LangGraph compatibility)
# ══════════════════════════════════════════════════════════════════


class GraphState(TypedDict, total=False):
    """
    LangGraph state dict. Every node reads/writes to this.
    Using TypedDict instead of Pydantic for LangGraph 0.2.x compatibility.
    """

    # Identity
    user_id: str
    phone_number: str
    message_id: str

    # Input
    audio_url: str
    audio_media_id: str
    audio_bytes: Optional[bytes]
    text_input: str

    # ASR
    transcript: str
    transcript_confidence: float
    language: str
    asr_model_used: str

    # Intent
    intent: str
    intent_confidence: float
    entities: dict[str, Any]
    needs_clarification: bool
    clarification_reason: str

    # Task
    task_handler: str
    task_result: dict[str, Any]
    task_error: Optional[str]
    cache_hit: bool

    # Response
    response_text: str
    response_audio_bytes: Optional[bytes]
    response_audio_url: str

    # Meta
    error: Optional[str]
    error_node: Optional[str]
    processing_start_ts: float
    processing_time_ms: int
    model_used: str
    fallback_triggered: bool
    tts_model_used: str


# ══════════════════════════════════════════════════════════════════
# NODE FUNCTIONS
# ══════════════════════════════════════════════════════════════════


async def ingest_voice(state: GraphState) -> dict[str, Any]:
    """
    Download audio from WhatsApp CDN and convert OGG→WAV.

    WhatsApp media URLs expire in 5 minutes, so we download immediately.
    """
    node = "ingest_voice"
    start = time.perf_counter()
    phone = state.get("phone_number", "XXXX")
    logger.info("[{}] ▶ START | user={}", node, _mask_phone(phone))

    try:
        # If text_input is provided, skip audio processing
        if state.get("text_input"):
            logger.info("[{}] ◀ DONE (text input, skipping audio) | {}ms", node, _ms(start))
            return {
                "transcript": state["text_input"],
                "transcript_confidence": 1.0,
                "language": "hindi",  # Assume Hindi for text
                "asr_model_used": "text_input",
            }

        settings = get_settings()
        audio_media_id = state.get("audio_media_id", "")
        audio_url = state.get("audio_url", "")

        # Step 1: Get media URL from media ID (if not already a URL)
        if audio_media_id and not audio_url:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{settings.whatsapp_base_url}/{audio_media_id}",
                    headers={"Authorization": f"Bearer {settings.whatsapp_access_token}"},
                )
                resp.raise_for_status()
                audio_url = resp.json().get("url", "")

        if not audio_url:
            raise ValueError("No audio URL or media ID provided")

        # Step 2: Download audio bytes
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                audio_url,
                headers={"Authorization": f"Bearer {settings.whatsapp_access_token}"},
            )
            resp.raise_for_status()
            raw_audio = resp.content

        # Step 3: Convert OGG/Opus → WAV 16kHz mono
        wav_bytes = convert_to_wav_16k(raw_audio, source_format="ogg")

        logger.info(
            "[{}] ◀ DONE | audio_size={}KB wav_size={}KB | {}ms",
            node, len(raw_audio) // 1024, len(wav_bytes) // 1024, _ms(start),
        )
        return {"audio_bytes": wav_bytes}

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {"error": str(exc), "error_node": node}


async def transcribe_audio(state: GraphState) -> dict[str, Any]:
    """
    Transcribe audio using ASR service (Bhashini → Groq fallback).
    """
    node = "transcribe_audio"
    start = time.perf_counter()
    logger.info("[{}] ▶ START", node)

    # Skip if already transcribed (text input path)
    if state.get("transcript") and state.get("asr_model_used") == "text_input":
        logger.info("[{}] ◀ SKIP (text input already set)", node)
        return {}

    try:
        audio_bytes = state.get("audio_bytes")
        if not audio_bytes:
            raise ValueError("No audio bytes available for transcription")

        asr = ASRService()
        language_hint = state.get("language", "hi")
        if language_hint in ("hindi", "unknown"):
            language_hint = "hi"
        elif language_hint == "marathi":
            language_hint = "mr"

        result = await asr.transcribe(
            audio_bytes=audio_bytes,
            language_hint=language_hint,
            source_format="wav",  # Already converted
        )

        fallback = "groq" in result.model_used

        logger.info(
            "[{}] ◀ DONE | lang={} conf={:.2f} model={} fallback={} | {}ms",
            node, result.language, result.confidence, result.model_used,
            fallback, _ms(start),
        )

        return {
            "transcript": result.transcript,
            "transcript_confidence": result.confidence,
            "language": result.language,
            "asr_model_used": result.model_used,
            "fallback_triggered": fallback,
        }

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {"error": str(exc), "error_node": node}


async def extract_intent(state: GraphState) -> dict[str, Any]:
    """
    Extract intent + entities using LLM (Claude → Groq → Gemini fallback).
    """
    node = "extract_intent"
    start = time.perf_counter()
    transcript = state.get("transcript", "")
    language = state.get("language", "hindi")
    logger.info("[{}] ▶ START | transcript_len={} lang={}", node, len(transcript), language)

    try:
        if not transcript:
            raise ValueError("No transcript available for intent extraction")

        llm = get_llm_client()
        messages = build_intent_messages(transcript, language)

        resp = await llm.complete(
            messages=messages,
            system=INTENT_SYSTEM_PROMPT,
            task_type="intent_extraction",
            use_thinking=True,
            thinking_budget=get_settings().anthropic_thinking_budget_complex,
            max_tokens=512,
            temperature=0.1,
        )

        # Parse JSON response
        content = resp.content.strip()
        # Handle markdown code blocks if model wraps in ```json
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        try:
            raw_result = json.loads(content)
        except json.JSONDecodeError:
            # Try to extract JSON from mixed output
            import re
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                raw_result = json.loads(json_match.group())
            else:
                raise ValueError(f"LLM returned non-JSON: {content[:200]}")

        intent_result = IntentResult(**raw_result)

        # Calibrate confidence
        calibrated_conf = calibrate_intent_confidence(
            raw_confidence=intent_result.confidence,
            transcript_confidence=state.get("transcript_confidence", 0.5),
            entities=intent_result.entities,
            intent=intent_result.intent,
        )

        fallback = resp.fallback_level > 0

        logger.info(
            "[{}] ◀ DONE | intent={} raw_conf={:.2f} cal_conf={:.2f} model={} fallback={} | {}ms",
            node, intent_result.intent, intent_result.confidence,
            calibrated_conf, resp.model_used, fallback, _ms(start),
        )

        return {
            "intent": intent_result.intent,
            "intent_confidence": calibrated_conf,
            "entities": intent_result.entities,
            "needs_clarification": intent_result.needs_clarification,
            "clarification_reason": intent_result.clarification_question,
            "model_used": resp.model_used,
            "fallback_triggered": state.get("fallback_triggered", False) or fallback,
        }

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {"error": str(exc), "error_node": node}


async def route_task(state: GraphState) -> dict[str, Any]:
    """
    Pure routing node — maps intent to task handler name.
    No API calls, no side effects.
    """
    node = "route_task"
    intent = state.get("intent", "unknown")
    logger.info("[{}] ▶ routing intent={}", node, intent)

    handler_map = {
        "pm_kisan_check": "pm_kisan",
        "ration_card_status": "ration_card",
        "mandi_price_query": "mandi_prices",
    }

    handler = handler_map.get(intent, "")
    logger.info("[{}] ◀ DONE → handler={}", node, handler or "none")
    return {"task_handler": handler}


async def execute_task(state: GraphState) -> dict[str, Any]:
    """
    Execute the routed task handler (PM-KISAN / Ration / Mandi).
    """
    node = "execute_task"
    start = time.perf_counter()
    handler = state.get("task_handler", "")
    logger.info("[{}] ▶ START | handler={}", node, handler)

    try:
        entities = state.get("entities", {})
        language = state.get("language", "hindi")

        if handler == "mandi_prices":
            from vaakshastra.tasks.mandi_prices import MandiPriceHandler
            h = MandiPriceHandler()
            result = await h.execute(entities)
        elif handler == "pm_kisan":
            from vaakshastra.tasks.pm_kisan import PMKisanHandler
            h = PMKisanHandler()
            result = await h.execute(entities)
        elif handler == "ration_card":
            from vaakshastra.tasks.ration_card import RationCardHandler
            h = RationCardHandler()
            result = await h.execute(entities)
        else:
            result = {
                "status": "error",
                "human_readable_response": ERROR_MESSAGES.get(
                    language, ERROR_MESSAGES["hindi"]
                )["unknown_intent"],
            }

        logger.info("[{}] ◀ DONE | status={} cache_hit={} | {}ms",
                     node, result.get("status"), result.get("cache_hit", False), _ms(start))
        return {
            "task_result": result,
            "cache_hit": result.get("cache_hit", False),
        }

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {
            "task_error": str(exc),
            "task_result": {
                "status": "error",
                "human_readable_response": ERROR_MESSAGES.get(
                    state.get("language", "hindi"), ERROR_MESSAGES["hindi"]
                )["service_unavailable"],
            },
        }


async def generate_response(state: GraphState) -> dict[str, Any]:
    """
    Format the task result into a human-readable response for TTS.
    """
    node = "generate_response"
    start = time.perf_counter()
    logger.info("[{}] ▶ START", node)

    try:
        task_result = state.get("task_result", {})
        intent = state.get("intent", "unknown")
        language = state.get("language", "hindi")

        # Use human_readable_response from task if available
        if task_result.get("human_readable_response"):
            response_text = task_result["human_readable_response"]
        else:
            response_text = prepare_response_text(task_result, intent, language)

        # Ensure closing phrase
        closing = CLOSING_PHRASES.get(language, CLOSING_PHRASES["hindi"])
        if closing not in response_text:
            if len(response_text) + len(closing) < 300:
                response_text = f"{response_text} {closing}"

        logger.info("[{}] ◀ DONE | response_len={} | {}ms", node, len(response_text), _ms(start))
        return {"response_text": response_text}

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {
            "response_text": ERROR_MESSAGES.get(
                state.get("language", "hindi"), ERROR_MESSAGES["hindi"]
            )["service_unavailable"],
        }


async def synthesize_voice(state: GraphState) -> dict[str, Any]:
    """
    Convert response text to speech audio (IndicTTS → MMS-TTS → text fallback).
    """
    node = "synthesize_voice"
    start = time.perf_counter()
    logger.info("[{}] ▶ START", node)

    try:
        from vaakshastra.voice.synthesizer import TTSService

        response_text = state.get("response_text", "")
        language = state.get("language", "hindi")

        if not response_text:
            logger.warning("[{}] No response text to synthesize", node)
            return {}

        tts = TTSService()
        result = await tts.synthesize(response_text, language)

        if result:
            logger.info(
                "[{}] ◀ DONE | model={} audio_size={}KB | {}ms",
                node, result["model_used"],
                len(result.get("audio_bytes", b"")) // 1024,
                _ms(start),
            )
            return {
                "response_audio_bytes": result["audio_bytes"],
                "tts_model_used": result["model_used"],
            }
        else:
            logger.warning("[{}] TTS failed, falling back to text-only", node)
            return {"tts_model_used": "text_fallback"}

    except Exception as exc:
        logger.error("[{}] ✘ FAILED (text fallback): {}", node, exc)
        return {"tts_model_used": "text_fallback"}


async def send_whatsapp(state: GraphState) -> dict[str, Any]:
    """
    Send voice or text response back to user via WhatsApp Cloud API.
    """
    node = "send_whatsapp"
    start = time.perf_counter()
    phone = state.get("phone_number", "")
    logger.info("[{}] ▶ START | to={}", node, _mask_phone(phone))

    try:
        settings = get_settings()
        base_url = settings.whatsapp_base_url
        token = settings.whatsapp_access_token
        phone_id = settings.whatsapp_phone_number_id

        if not all([token, phone_id, phone]):
            logger.warning("[{}] WhatsApp not configured, skipping send", node)
            return {"processing_time_ms": _ms(start)}

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        audio_bytes = state.get("response_audio_bytes")

        async with httpx.AsyncClient(timeout=15.0) as client:
            if audio_bytes:
                # Upload audio as media first
                upload_resp = await client.post(
                    f"{base_url}/{phone_id}/media",
                    headers={"Authorization": f"Bearer {token}"},
                    files={"file": ("response.ogg", audio_bytes, "audio/ogg")},
                    data={"messaging_product": "whatsapp"},
                )
                upload_resp.raise_for_status()
                media_id = upload_resp.json().get("id")

                # Send audio message
                payload = {
                    "messaging_product": "whatsapp",
                    "to": phone.lstrip("+"),
                    "type": "audio",
                    "audio": {"id": media_id},
                }
            else:
                # Text-only fallback
                payload = {
                    "messaging_product": "whatsapp",
                    "to": phone.lstrip("+"),
                    "type": "text",
                    "text": {"body": state.get("response_text", "Service unavailable.")},
                }

            resp = await client.post(
                f"{base_url}/{phone_id}/messages",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()

        elapsed = _ms(start)
        total_elapsed = int(
            (time.time() - state.get("processing_start_ts", time.time())) * 1000
        )

        logger.info("[{}] ◀ DONE | type={} | send={}ms total={}ms",
                     node, "audio" if audio_bytes else "text", elapsed, total_elapsed)
        return {"processing_time_ms": total_elapsed}

    except Exception as exc:
        logger.error("[{}] ✘ FAILED: {}", node, exc)
        return {"error": str(exc), "error_node": node}


async def ask_clarification(state: GraphState) -> dict[str, Any]:
    """
    Generate a clarification message when ASR confidence is too low.
    """
    node = "ask_clarification"
    language = state.get("language", "hindi")
    logger.info("[{}] ▶ ASR confidence too low ({:.2f})", node, state.get("transcript_confidence", 0))

    response_text = ERROR_MESSAGES.get(language, ERROR_MESSAGES["hindi"])["audio_unclear"]
    return {"response_text": response_text}


async def fallback_handler(state: GraphState) -> dict[str, Any]:
    """
    Handle unknown intents with helpful suggestions.
    """
    node = "fallback_handler"
    language = state.get("language", "hindi")
    clarification = state.get("clarification_reason", "")
    logger.info("[{}] ▶ Unknown intent", node)

    if clarification:
        response_text = clarification
    else:
        response_text = ERROR_MESSAGES.get(language, ERROR_MESSAGES["hindi"])["unknown_intent"]

    return {"response_text": response_text}


async def graceful_error_response(state: GraphState) -> dict[str, Any]:
    """
    Generate a user-friendly error message when a task fails.
    """
    node = "graceful_error_response"
    language = state.get("language", "hindi")
    error = state.get("error") or state.get("task_error") or "Unknown error"
    logger.info("[{}] ▶ Error: {}", node, error)

    response_text = ERROR_MESSAGES.get(language, ERROR_MESSAGES["hindi"])["service_unavailable"]
    return {"response_text": response_text, "error": None}  # Clear error after handling


# ══════════════════════════════════════════════════════════════════
# CONDITIONAL EDGE FUNCTIONS
# ══════════════════════════════════════════════════════════════════


def check_error(state: GraphState) -> str:
    """Route to error handler if any node set an error."""
    if state.get("error"):
        return "graceful_error_response"
    return "continue"


def check_transcript_confidence(state: GraphState) -> str:
    """Route based on ASR confidence threshold."""
    if state.get("error"):
        return "graceful_error_response"
    confidence = state.get("transcript_confidence", 0.0)
    if confidence < 0.7:
        return "ask_clarification"
    return "extract_intent"


def check_intent(state: GraphState) -> str:
    """Route based on extracted intent."""
    if state.get("error"):
        return "graceful_error_response"
    intent = state.get("intent", "unknown")
    if intent == "unknown" or state.get("needs_clarification"):
        return "fallback_handler"
    return "route_task"


def check_task_result(state: GraphState) -> str:
    """Route based on task execution result."""
    if state.get("task_error") or state.get("error"):
        return "graceful_error_response"
    return "generate_response"


# ══════════════════════════════════════════════════════════════════
# GRAPH BUILDER
# ══════════════════════════════════════════════════════════════════


def build_pipeline() -> StateGraph:
    """
    Construct the VaakShastra LangGraph pipeline.

    Returns a compiled graph ready for invocation.
    """
    graph = StateGraph(GraphState)

    # ── Add nodes ────────────────────────────────────────────────
    graph.add_node("ingest_voice", ingest_voice)
    graph.add_node("transcribe_audio", transcribe_audio)
    graph.add_node("extract_intent", extract_intent)
    graph.add_node("route_task", route_task)
    graph.add_node("execute_task", execute_task)
    graph.add_node("generate_response", generate_response)
    graph.add_node("synthesize_voice", synthesize_voice)
    graph.add_node("send_whatsapp", send_whatsapp)
    graph.add_node("ask_clarification", ask_clarification)
    graph.add_node("fallback_handler", fallback_handler)
    graph.add_node("graceful_error_response", graceful_error_response)

    # ── Entry point ──────────────────────────────────────────────
    graph.add_edge(START, "ingest_voice")

    # ── ingest → transcribe (with error check) ──────────────────
    graph.add_conditional_edges(
        "ingest_voice",
        check_error,
        {
            "continue": "transcribe_audio",
            "graceful_error_response": "graceful_error_response",
        },
    )

    # ── transcribe → extract_intent OR ask_clarification ────────
    graph.add_conditional_edges(
        "transcribe_audio",
        check_transcript_confidence,
        {
            "extract_intent": "extract_intent",
            "ask_clarification": "ask_clarification",
            "graceful_error_response": "graceful_error_response",
        },
    )

    # ── extract_intent → route_task OR fallback_handler ─────────
    graph.add_conditional_edges(
        "extract_intent",
        check_intent,
        {
            "route_task": "route_task",
            "fallback_handler": "fallback_handler",
            "graceful_error_response": "graceful_error_response",
        },
    )

    # ── route → execute ─────────────────────────────────────────
    graph.add_edge("route_task", "execute_task")

    # ── execute → generate_response OR error ────────────────────
    graph.add_conditional_edges(
        "execute_task",
        check_task_result,
        {
            "generate_response": "generate_response",
            "graceful_error_response": "graceful_error_response",
        },
    )

    # ── generate → synthesize → send → END ──────────────────────
    graph.add_edge("generate_response", "synthesize_voice")
    graph.add_edge("synthesize_voice", "send_whatsapp")
    graph.add_edge("send_whatsapp", END)

    # ── Error/clarification paths → synthesize → send → END ────
    graph.add_edge("ask_clarification", "synthesize_voice")
    graph.add_edge("fallback_handler", "synthesize_voice")
    graph.add_edge("graceful_error_response", "synthesize_voice")

    return graph.compile()


# Module-level compiled pipeline
pipeline = build_pipeline()


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════


def _mask_phone(phone: str) -> str:
    """Mask phone for logs: +91XXXX1234"""
    if len(phone) >= 8:
        return phone[:3] + "X" * (len(phone) - 7) + phone[-4:]
    return "XXXX"


def _ms(start: float) -> int:
    """Elapsed milliseconds since start."""
    return int((time.perf_counter() - start) * 1000)
