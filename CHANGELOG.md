# Changelog

All notable changes to the **VaakShastra** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Day 01 of AgentOS

### Added
- **Core Pipeline:** Implemented LangGraph StateGraph with 11 nodes encompassing ASR, Intent Extraction, Task Routing, and TTS.
- **Multilingual Support:** Hindi, Marathi, and Bhojpuri language handling.
- **Resilient Fallbacks:** 
  - 4-Tier LLM Fallback (Anthropic → Groq 70B/120B → Gemini → Groq 8B)
  - Dual ASR (Bhashini IndicWhisper → Groq Whisper)
  - Triple TTS (Bhashini IndicTTS → MMS-TTS → Text Fallback)
- **Voice Macros:** PostgreSQL + APScheduler integration allowing users to create voice-triggered alerts (e.g., price thresholds).
- **Government Tasks:** 
  - PM-KISAN beneficiary status check (Web scraping fallback).
  - Ration Card status check (Maharashtra PDS).
  - Mandi Prices (CEDA API + AGMARKNET scraping).
- **AgentOS Interface:** FastAPI router `/v1/agentOS/` allowing other 30-day ecosystem agents to tap into VaakShastra's transcription and synthesis capabilities.
- **Evaluation Harness:** Synthetic 50-case test suite measuring F1 intent accuracy, latency, and fallback hit rates.
- **Infrastructure:** Docker and Docker Compose setups optimized for a 4GB RAM VPS.

### Security
- Webhook signature validation via `X-Hub-Signature-256`.
- Rate-limiting (10 req/min per user) applied to all webhook entry points.
- Phone number masking across all application logs.
