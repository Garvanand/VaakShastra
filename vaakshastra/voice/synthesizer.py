"""
VaakShastra TTS Synthesizer — Text-to-speech with 3-tier fallback.

Primary:  Bhashini IndicTTS (best Hindi/Marathi quality)
Fallback: HuggingFace MMS-TTS (free tier, decent quality)
Fallback: Text-only response (always works)

Post-processing converts WAV → OGG Opus (WhatsApp format, <100KB target).
"""

from __future__ import annotations

import io
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from loguru import logger
from pydub import AudioSegment
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from vaakshastra.config import get_settings

# ── Language → HuggingFace MMS-TTS model mapping ────────────────
MMS_MODEL_MAP = {
    "hindi": "facebook/mms-tts-hin",
    "marathi": "facebook/mms-tts-mar",
    "bhojpuri": "facebook/mms-tts-hin",  # No dedicated Bhojpuri model; Hindi is closest
    "unknown": "facebook/mms-tts-hin",
}

# ── Language → Bhashini service ID mapping ───────────────────────
BHASHINI_TTS_MAP = {
    "hindi": "ai4bharat/indic-tts-indo-aryan--gpu-t4",
    "marathi": "ai4bharat/indic-tts-indo-aryan--gpu-t4",
    "bhojpuri": "ai4bharat/indic-tts-indo-aryan--gpu-t4",
}

# ── Bhashini language codes ──────────────────────────────────────
BHASHINI_LANG_MAP = {
    "hindi": "hi",
    "marathi": "mr",
    "bhojpuri": "hi",  # Use Hindi for Bhojpuri
    "unknown": "hi",
}


def wav_to_ogg_opus(wav_bytes: bytes) -> bytes:
    """
    Convert WAV audio to OGG Opus format for WhatsApp.

    WhatsApp requires OGG Opus for voice messages.
    Target: <100KB for quick delivery over 2G.
    Uses ffmpeg subprocess for reliable conversion.
    """
    try:
        # Try using pydub first (simpler)
        audio = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")

        # Downsample if needed for size
        if audio.duration_seconds > 30:
            audio = audio[:30000]  # Cap at 30 seconds

        audio = audio.set_frame_rate(24000).set_channels(1)

        buf = io.BytesIO()
        audio.export(buf, format="ogg", codec="libopus", bitrate="24k")
        ogg_bytes = buf.getvalue()

        # If still too large, reduce bitrate
        if len(ogg_bytes) > 100 * 1024:
            buf = io.BytesIO()
            audio.export(buf, format="ogg", codec="libopus", bitrate="16k")
            ogg_bytes = buf.getvalue()

        return ogg_bytes

    except Exception as exc:
        logger.warning("pydub OGG conversion failed, trying ffmpeg subprocess: {}", exc)

        # Fallback: direct ffmpeg subprocess
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_file.write(wav_bytes)
            wav_path = wav_file.name

        ogg_path = wav_path.replace(".wav", ".ogg")

        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", wav_path,
                    "-c:a", "libopus", "-b:a", "24k",
                    "-ar", "24000", "-ac", "1",
                    ogg_path,
                ],
                capture_output=True,
                timeout=10,
                check=True,
            )

            with open(ogg_path, "rb") as f:
                return f.read()
        finally:
            Path(wav_path).unlink(missing_ok=True)
            Path(ogg_path).unlink(missing_ok=True)


def flac_to_ogg_opus(flac_bytes: bytes) -> bytes:
    """Convert FLAC (MMS-TTS output) to OGG Opus."""
    audio = AudioSegment.from_file(io.BytesIO(flac_bytes), format="flac")
    audio = audio.set_frame_rate(24000).set_channels(1)
    buf = io.BytesIO()
    audio.export(buf, format="ogg", codec="libopus", bitrate="24k")
    return buf.getvalue()


class BhashiniTTSClient:
    """Bhashini/Dhruva IndicTTS client."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=3),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def synthesize(self, text: str, language: str = "hindi") -> bytes | None:
        """
        Synthesize speech using Bhashini IndicTTS.

        Returns WAV audio bytes or None on failure.
        """
        import base64

        start = time.perf_counter()
        client = self._get_client()

        lang_code = BHASHINI_LANG_MAP.get(language, "hi")
        service_id = BHASHINI_TTS_MAP.get(language, BHASHINI_TTS_MAP["hindi"])

        payload = {
            "pipelineTasks": [
                {
                    "taskType": "tts",
                    "config": {
                        "language": {"sourceLanguage": lang_code},
                        "serviceId": service_id,
                        "gender": "female",
                        "samplingRate": 22050,
                    },
                }
            ],
            "inputData": {
                "input": [{"source": text}]
            },
        }

        headers = {
            "Authorization": self._settings.bhashini_api_key,
            "Content-Type": "application/json",
        }
        if self._settings.bhashini_user_id:
            headers["userID"] = self._settings.bhashini_user_id

        resp = await client.post(
            self._settings.bhashini_asr_endpoint.replace(
                "/inference/pipeline", "/inference/pipeline"
            ),
            json=payload,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()

        latency_ms = int((time.perf_counter() - start) * 1000)

        try:
            audio_b64 = data["pipelineResponse"][0]["audio"][0]["audioContent"]
            audio_bytes = base64.b64decode(audio_b64)
            logger.info(
                "Bhashini TTS | lang={} size={}KB | {}ms",
                lang_code, len(audio_bytes) // 1024, latency_ms,
            )
            return audio_bytes
        except (KeyError, IndexError) as exc:
            logger.warning("Unexpected Bhashini TTS response: {}", exc)
            return None

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()


class MMSTTSClient:
    """
    Meta MMS-TTS via HuggingFace Inference API.

    Free tier with rate limits. Returns FLAC audio.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def synthesize(self, text: str, language: str = "hindi") -> bytes | None:
        """
        Synthesize speech using HuggingFace MMS-TTS.

        Returns FLAC audio bytes or None on failure.
        """
        start = time.perf_counter()
        client = self._get_client()

        model = MMS_MODEL_MAP.get(language, MMS_MODEL_MAP["hindi"])
        api_url = f"https://api-inference.huggingface.co/models/{model}"

        resp = await client.post(
            api_url,
            headers={
                "Authorization": f"Bearer {self._settings.huggingface_api_token}",
            },
            json={"inputs": text},
        )

        latency_ms = int((time.perf_counter() - start) * 1000)

        if resp.status_code == 200:
            audio_bytes = resp.content
            logger.info(
                "MMS-TTS | model={} size={}KB | {}ms",
                model, len(audio_bytes) // 1024, latency_ms,
            )
            return audio_bytes
        elif resp.status_code == 503:
            # Model is loading
            logger.warning("MMS-TTS model {} is loading, retry later", model)
            return None
        else:
            logger.warning("MMS-TTS error: {} {}", resp.status_code, resp.text[:200])
            return None

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()


class TTSService:
    """
    Unified TTS service with 3-tier fallback.

    Bhashini IndicTTS → HuggingFace MMS-TTS → text-only
    """

    def __init__(self) -> None:
        self._bhashini = BhashiniTTSClient()
        self._mms = MMSTTSClient()
        self._settings = get_settings()

    async def synthesize(
        self, text: str, language: str = "hindi"
    ) -> dict[str, Any] | None:
        """
        Synthesize speech with automatic fallback.

        Returns dict with audio_bytes (OGG Opus) and model_used,
        or None if all TTS providers fail (caller sends text instead).
        """
        # Try Bhashini first
        if self._settings.bhashini_api_key:
            try:
                wav_bytes = await self._bhashini.synthesize(text, language)
                if wav_bytes:
                    ogg_bytes = wav_to_ogg_opus(wav_bytes)
                    return {
                        "audio_bytes": ogg_bytes,
                        "model_used": f"bhashini_indicTTS_{language}",
                    }
            except Exception as exc:
                logger.warning("Bhashini TTS failed, trying MMS-TTS: {}", exc)

        # Try MMS-TTS
        if self._settings.huggingface_api_token:
            try:
                flac_bytes = await self._mms.synthesize(text, language)
                if flac_bytes:
                    try:
                        ogg_bytes = flac_to_ogg_opus(flac_bytes)
                    except Exception:
                        # If FLAC conversion fails, try treating as raw audio
                        ogg_bytes = wav_to_ogg_opus(flac_bytes)
                    return {
                        "audio_bytes": ogg_bytes,
                        "model_used": f"mms_tts_{language}",
                    }
            except Exception as exc:
                logger.warning("MMS-TTS failed, falling back to text: {}", exc)

        # All TTS failed — return None (caller sends text message)
        logger.warning("All TTS providers failed. Text-only fallback.")
        return None

    async def close(self) -> None:
        await self._bhashini.close()
        await self._mms.close()


def prepare_response_text(text: str, language: str) -> str:
    """
    Prepare response text for TTS consumption.

    - Trim to 300 chars (TTS sweet spot)
    - Add closing phrase
    """
    from prompts.response_generation import CLOSING_PHRASES

    # Trim to 300 chars at sentence boundary
    if len(text) > 300:
        truncated = text[:300]
        last_period = max(truncated.rfind("."), truncated.rfind("।"))
        if last_period > 100:
            text = truncated[:last_period + 1]
        else:
            text = truncated.rsplit(" ", 1)[0] + "..."

    # Add closing if not present
    closing = CLOSING_PHRASES.get(language, CLOSING_PHRASES["hindi"])
    if closing not in text and len(text) + len(closing) + 1 < 300:
        text = f"{text} {closing}"

    return text
