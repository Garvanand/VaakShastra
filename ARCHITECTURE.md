# 🏛️ VaakShastra Architecture

VaakShastra is built as a state-machine using **LangGraph** to process voice messages reliably while integrating multiple AI models and external data sources.

## 1. System Components

The system is comprised of three primary domains:
1. **Core Pipeline:** The LangGraph state machine orchestrating ASR, LLM, Task Handlers, and TTS.
2. **Infrastructure:** Redis (rate limiting, caching, LLM cost tracking) and PostgreSQL (Voice Macros, User Profiles).
3. **AgentOS Interfaces:** FastAPI endpoints exposing capabilities to other systems.

## 2. The LangGraph State Machine

The core flow is defined in `vaakshastra/pipeline/graph.py` and uses an 11-node `StateGraph`.

```mermaid
graph TD
    A[START] --> B[Ingest Voice]
    B -->|Check Error| C{Transcribe Audio}
    C -->|Conf < 0.7| D[Ask Clarification]
    C -->|Conf >= 0.7| E[Extract Intent]
    
    E -->|Intent == unknown| F[Fallback Handler]
    E -->|Valid Intent| G[Route Task]
    
    G --> H[Execute Task]
    H -->|Error| I[Graceful Error]
    H -->|Success| J[Generate Response]
    
    D --> K[Synthesize Voice]
    F --> K
    I --> K
    J --> K
    
    K --> L[Send WhatsApp]
    L --> M[END]
```

### State Definition (`VaakState`)
The state is strongly typed and maintained throughout the graph execution. It holds the user's phone number, media IDs, transcription text, confidence scores, extracted entities, generated responses, and audio bytes.

## 3. The 4-Tier Fallback Philosophy

To guarantee response delivery in rural environments where network and APIs fail frequently, VaakShastra implements deep fallback chains.

### 3.1 LLM Fallback (`vaakshastra/llm/client.py`)
1. **Anthropic (Claude Opus):** Primary for complex intent extraction.
2. **Groq (Llama 3.3 70B / 120B):** Extremely fast sub-second fallback.
3. **OpenRouter (Gemini 2.5 Pro):** Multi-modal backup if Anthropic is down.
4. **Groq (Llama 3.1 8B):** Absolute last resort, guaranteeing low latency.

### 3.2 ASR Fallback
1. **Bhashini IndicWhisper:** Primary model optimized specifically for Indian regional languages and accents.
2. **Groq Whisper Large-V3:** Fast, general multilingual fallback.

### 3.3 TTS Fallback
1. **Bhashini IndicTTS:** High-quality Indian voices.
2. **HuggingFace MMS-TTS:** Free-tier Meta models (FLAC converted to OGG).
3. **Text-Only Fallback:** If all speech synthesis fails, the user receives a gracefully degraded text response on WhatsApp.

## 4. Government API Handlers

| Module | Source | Strategy |
| :--- | :--- | :--- |
| **Mandi Prices** | CEDA API / AGMARKNET | Primary CEDA JSON API. Falls back to scraping the AGMARKNET ASP.NET tables via BeautifulSoup. Redis cache TTL: 30m. |
| **PM-KISAN** | pmkisan.gov.in | No public API exists. Attempts scraping, but gracefully handles OTP walls by returning localized instructions on how the user can check manually. Redis cache TTL: 6h. |
| **Ration Card** | Maharashtra PDS | Scraping Maharashtra Food Dept. Extrapolates entitlement quotas based on card type (AAY/BPL/PHH/APL). Redis cache TTL: 1h. |

## 5. Voice Macros & Scheduling

Voice Macros allow users to create automations via speech.

**Flow:**
1. A user speaks a macro trigger: *"Jab pyaz sasta ho jaye toh batao"*.
2. The `extract_macro_intent` LLM call flags `is_macro: true`.
3. The macro is parsed into `trigger_type="price_threshold"` and saved to PostgreSQL.
4. **APScheduler** runs every 30 minutes, evaluating all active macros in PostgreSQL against the Mandi API.
5. If triggered, an asynchronous WhatsApp notification is dispatched.

**PostgreSQL Schema:**
- Table: `voice_macros`
- Indexed by `is_active` and `trigger_type` for rapid scheduled evaluation.
