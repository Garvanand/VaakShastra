"""
VaakShastra Configuration — Pydantic Settings.

All environment variables are loaded here with validation and defaults.
Every other module imports from this single source of truth.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ───────────────────────────────────────────────────────────
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    audio_temp_dir: str = Field(default="/tmp/vaakshastra_audio")
    max_requests_per_minute_per_user: int = Field(default=10, ge=1, le=100)
    pipeline_timeout_seconds: int = Field(default=30, ge=10, le=120)

    # ── Primary LLM (Anthropic) ──────────────────────────────────────
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-6-20250219"
    anthropic_daily_budget_usd: float = Field(default=10.0, ge=0)
    anthropic_thinking_budget_complex: int = Field(default=6000, ge=1000)
    anthropic_thinking_budget_simple: int = Field(default=2000, ge=500)

    # ── Fallback LLM 1 (Groq) ────────────────────────────────────────
    groq_api_key: str = ""
    groq_llm_model: str = "llama-3.3-70b-versatile"
    groq_llm_model_fast: str = "llama-3.1-8b-instant"
    groq_asr_model: str = "whisper-large-v3"

    # ── Fallback LLM 2 (OpenRouter) ──────────────────────────────────
    openrouter_api_key: str = ""
    openrouter_model: str = "google/gemini-2.5-pro"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = "https://vaakshastra.agentOS"
    openrouter_app_name: str = "VaakShastra"

    # ── ASR (Speech-to-Text) ─────────────────────────────────────────
    bhashini_api_key: str = ""
    bhashini_user_id: str = ""
    bhashini_asr_endpoint: str = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"
    bhashini_asr_service_id: str = "ai4bharat/conformer-hi-gpu--t4"

    # ── TTS (Text-to-Speech) ─────────────────────────────────────────
    bhashini_tts_service_id: str = "ai4bharat/indic-tts-indo-aryan--gpu-t4"
    huggingface_api_token: str = ""

    # ── WhatsApp Business API ────────────────────────────────────────
    whatsapp_phone_number_id: str = ""
    whatsapp_business_account_id: str = ""
    whatsapp_access_token: str = ""
    whatsapp_verify_token: str = "vaakshastra_verify_2024"
    whatsapp_api_version: str = "v19.0"

    # ── Government APIs ──────────────────────────────────────────────
    data_gov_in_api_key: str = ""
    ceda_api_base_url: str = "https://api.ceda.ashoka.edu.in/v1"

    # ── Database ─────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+asyncpg://vaakshastra:vaakshastra@localhost:5432/vaakshastra"

    # ── Derived Properties ───────────────────────────────────────────
    @property
    def whatsapp_base_url(self) -> str:
        return f"https://graph.facebook.com/{self.whatsapp_api_version}"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @field_validator("audio_temp_dir")
    @classmethod
    def ensure_audio_dir(cls, v: str) -> str:
        os.makedirs(v, exist_ok=True)
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton settings instance. Cached after first call."""
    return Settings()
