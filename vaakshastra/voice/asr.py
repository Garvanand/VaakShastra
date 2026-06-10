"""
VaakShastra ASR — Speech-to-text with dual-provider fallback.

Primary:  Bhashini/Dhruva IndicWhisper (best for Indian languages)
Fallback: Groq Whisper large-v3 (fast, broad multilingual)

Audio requirements: WAV, 16 kHz, mono, 16-bit PCM.
"""

from __future__ import annotations

import io
import time
from typing import Any, Optional

import httpx
from groq import AsyncGroq
from loguru import logger
from pydub import AudioSegment
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from vaakshastra.config import get_settings

# ── Language code mapping ────────────────────────────────────────
LANG_CODE_MAP = {
    "hi": "hindi",
    "mr": "marathi",
    "bho": "bhojpuri",
    "hindi": "hindi",
    "marathi": "marathi",
    "bhojpuri": "bhojpuri",
}


class ASRResult:
    """Standardised ASR output."""

    def __init__(
        self,
        transcript: str,
        confidence: float,
        language: str,
        model_used: str,
        latency_ms: int,
    ) -> None:
        self.transcript = transcript
        self.confidence = min(max(confidence, 0.0), 1.0)
        self.language = LANG_CODE_MAP.get(language, "unknown")
        self.model_used = model_used
        self.latency_ms = latency_ms


def convert_to_wav_16k(audio_bytes: bytes, source_format: str = "ogg") -> bytes:
    """
    Convert any audio format to WAV 16kHz mono 16-bit PCM.

    WhatsApp sends OGG/Opus. Most ASR systems want 16kHz WAV.
    Requires ffmpeg installed on the system.
    """
    try:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=source_format)
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        buf = io.BytesIO()
        audio.export(buf, format="wav")
        return buf.getvalue()
    except Exception as exc:
        logger.error("Audio conversion failed (format={}): {}", source_format, exc)
        # Try without specifying format (let ffmpeg auto-detect)
        try:
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            buf = io.BytesIO()
            audio.export(buf, format="wav")
            return buf.getvalue()
        except Exception:
            raise ValueError(f"Cannot convert audio: {exc}") from exc


class BhashiniASRClient:
    """
    Bhashini/Dhruva IndicWhisper ASR client.

    Uses the ULCA-standard pipeline inference API.
    Best accuracy for Hindi and Marathi among all options.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=10.0)
        return self._client

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=3),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def transcribe(
        self, audio_bytes: bytes, language_hint: str = "hi"
    ) -> ASRResult:
        """
        Transcribe audio using Bhashini/Dhruva pipeline.

        Args:
            audio_bytes: WAV audio bytes (16kHz mono)
            language_hint: ISO 639-1 code ("hi", "mr")
        """
        import base64

        start = time.perf_counter()
        client = self._get_client()

        # Map language hint to Bhashini service ID
        service_id = self._settings.bhashini_asr_service_id
        if language_hint == "mr":
            service_id = service_id.replace("-hi-", "-mr-")

        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        payload = {
            "pipelineTasks": [
                {
                    "taskType": "asr",
                    "config": {
                        "language": {"sourceLanguage": language_hint},
                        "serviceId": service_id,
                        "audioFormat": "wav",
                        "samplingRate": 16000,
                    },
                }
            ],
            "inputData": {
                "audio": [{"audioContent": audio_b64}]
            },
        }

        headers = {
            "Authorization": self._settings.bhashini_api_key,
            "Content-Type": "application/json",
        }
        if self._settings.bhashini_user_id:
            headers["userID"] = self._settings.bhashini_user_id

        response = await client.post(
            self._settings.bhashini_asr_endpoint,
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        data = response.json()

        latency_ms = int((time.perf_counter() - start) * 1000)

        # Parse Bhashini response format
        try:
            output = data["pipelineResponse"][0]["output"][0]
            transcript = output.get("source", "")
            # Bhashini doesn't always return confidence; default to 0.85 for successful calls
            confidence = float(output.get("confidence", 0.85))
        except (KeyError, IndexError) as exc:
            logger.warning("Unexpected Bhashini response format: {}", data)
            raise ValueError(f"Cannot parse Bhashini response: {exc}") from exc

        logger.info(
            "Bhashini ASR | lang={} conf={:.2f} len={} latency={}ms",
            language_hint,
            confidence,
            len(transcript),
            latency_ms,
        )

        return ASRResult(
            transcript=transcript,
            confidence=confidence,
            language=language_hint,
            model_used=f"bhashini/{service_id}",
            latency_ms=latency_ms,
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()


class GroqASRClient:
    """
    Groq Whisper large-v3 ASR client.

    Sub-second latency for most audio. Good multilingual coverage.
    Handles Bhojpuri better than Bhashini (broader training data).
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[AsyncGroq] = None

    def _get_client(self) -> AsyncGroq:
        if self._client is None:
            self._client = AsyncGroq(api_key=self._settings.groq_api_key)
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(Exception),
    )
    async def transcribe(
        self, audio_bytes: bytes, language_hint: str = "hi"
    ) -> ASRResult:
        """
        Transcribe audio using Groq Whisper large-v3.

        Args:
            audio_bytes: WAV audio bytes
            language_hint: ISO 639-1 code (used as prompt hint)
        """
        start = time.perf_counter()
        client = self._get_client()

        # Groq expects a file-like tuple: (filename, bytes, content_type)
        transcription = await client.audio.transcriptions.create(
            file=("audio.wav", audio_bytes),
            model=self._settings.groq_asr_model,
            language=language_hint,
            response_format="verbose_json",
            temperature=0.0,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        # verbose_json returns segments with avg_logprob
        transcript = transcription.text or ""

        # Calculate confidence from avg_logprob of segments
        confidence = 0.85  # Default if no segments
        if hasattr(transcription, "segments") and transcription.segments:
            import math

            avg_logprob = sum(
                s.get("avg_logprob", -0.3) if isinstance(s, dict) else getattr(s, "avg_logprob", -0.3)
                for s in transcription.segments
            ) / len(transcription.segments)
            # Convert log probability to 0-1 confidence
            confidence = min(max(math.exp(avg_logprob), 0.0), 1.0)

        detected_lang = getattr(transcription, "language", language_hint)

        logger.info(
            "Groq ASR | lang={} conf={:.2f} len={} latency={}ms",
            detected_lang,
            confidence,
            len(transcript),
            latency_ms,
        )

        return ASRResult(
            transcript=transcript,
            confidence=confidence,
            language=detected_lang or language_hint,
            model_used=f"groq/{self._settings.groq_asr_model}",
            latency_ms=latency_ms,
        )


class ASRService:
    """
    Unified ASR service with automatic fallback.

    Bhashini (IndicWhisper) → Groq (Whisper large-v3)
    """

    def __init__(self) -> None:
        self._bhashini = BhashiniASRClient()
        self._groq = GroqASRClient()

    async def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "hi",
        source_format: str = "ogg",
    ) -> ASRResult:
        """
        Transcribe audio with automatic fallback.

        1. Convert to WAV 16kHz mono
        2. Try Bhashini (5s timeout)
        3. If fails → try Groq Whisper
        """
        # Step 1: Convert to WAV
        wav_bytes = convert_to_wav_16k(audio_bytes, source_format)

        # Step 2: Try Bhashini first
        settings = get_settings()
        if settings.bhashini_api_key:
            try:
                result = await self._bhashini.transcribe(wav_bytes, language_hint)
                return result
            except Exception as exc:
                logger.warning("Bhashini ASR failed, falling back to Groq: {}", exc)

        # Step 3: Groq fallback
        if settings.groq_api_key:
            try:
                result = await self._groq.transcribe(wav_bytes, language_hint)
                return result
            except Exception as exc:
                logger.error("Groq ASR also failed: {}", exc)
                raise

        raise RuntimeError("No ASR provider configured (need BHASHINI_API_KEY or GROQ_API_KEY)")

    async def close(self) -> None:
        await self._bhashini.close()
