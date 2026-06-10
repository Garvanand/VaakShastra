<div align="center">
  <h1>🗣️ VaakShastra</h1>
  <p><b>The Voice Intelligence Layer for AgentOS</b></p>
  <p><i>Day 01 of 30 • 500M+ Vernacular Voices • Zero English Required</i></p>

  <p>
    <a href="https://github.com/yourusername/VaakShastra/actions"><img src="https://img.shields.io/github/actions/workflow/status/yourusername/VaakShastra/eval.yml?label=eval%20harness" alt="Eval Status"></a>
    <a href="https://fastapi.tiangolo.com"><img src="https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi" alt="FastAPI"></a>
    <a href="https://www.langchain.com/langgraph"><img src="https://img.shields.io/badge/LangGraph-1C1C1C?style=flat&logo=python" alt="LangGraph"></a>
    <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python" alt="Python 3.11"></a>
  </p>
</div>

<br/>

**VaakShastra** is a production-grade voice AI system that allows rural Indian citizens to access government services, query agricultural data, and automate routines using simple WhatsApp voice messages in their mother tongue (Hindi, Marathi, Bhojpuri).

> **Mission:** Turn India's 500M+ vernacular voice speakers into first-class digital citizens. No reading. No typing. No English.

---

## 🚀 Features

- **Multilingual Voice-First Interface:** Supports Hindi, Marathi, and Bhojpuri out-of-the-box using state-of-the-art ASR (Bhashini IndicWhisper) and TTS (IndicTTS).
- **AgentOS Interoperability:** Exposes an API (`/v1/agentOS/`) that allows any of the 30 AgentOS ecosystem agents to transcribe and synthesize vernacular audio.
- **Voice Macros 🔔:** Users can create custom recurring automations via voice (e.g., *"Jab bhi gehun ka bhav 2200 se upar jaaye, mujhe batao"*).
- **Resilient AI Pipeline:** 4-tier LLM fallback chain (Claude → Groq 70B → Gemini → Groq 8B) ensures 99.9% uptime and zero dropped queries, coupled with dual ASR providers.
- **Production Infrastructure:** Built on FastAPI, Redis (caching & rate-limiting), and PostgreSQL (macro state), neatly containerized for a 4GB RAM VPS.

---

## 🧠 Supported Services (Day 01)

| Capability | Supported Intents | Example Voice Note |
| :--- | :--- | :--- |
| **Agriculture** | Mandi Price Query | *"Aaj Indore mandi mein soyabean ka kya bhav hai?"* |
| **Govt Schemes**| PM-KISAN Status | *"Mera PM Kisan ka installment kab aayega?"* |
| **Public Dist.** | Ration Card Check | *"Mera ration card ka status kya hai? Nashik se hoon."* |
| **Automation** | Voice Macros | *"Jab pyaz sasta ho jaye toh alert karo"* |

---

## 🛠️ Quick Start

### Prerequisites
- Docker & Docker Compose (or Python 3.11 for local development)
- WhatsApp Cloud API credentials
- API Keys: Groq (minimum required), Anthropic, OpenRouter, Bhashini (optional), HuggingFace (optional)

### 1. Environment Setup

Clone the repository and set up your environment variables:

```bash
git clone https://github.com/yourusername/VaakShastra.git
cd VaakShastra

# Copy the example environment file
cp .env.example .env

# Edit .env and insert your API keys
nano .env
```

### 2. Run via Docker (Recommended)

VaakShastra is optimized for low-memory VPS deployments (target <4GB RAM).

```bash
docker compose up -d
```
This spins up the FastAPI app, Redis, and PostgreSQL containers.

### 3. Local Development

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the evaluation harness to verify the LLM pipeline
python -m vaakshastra.eval.harness

# Start the webhook server
uvicorn vaakshastra.server.webhook:app --reload --port 8000
```

---

## 🏗️ System Architecture

For a deep dive into the LangGraph state machine, data models, and the 4-tier fallback matrix, please read the [**Architecture Guide**](ARCHITECTURE.md).

At a high level, the system executes the following flow:
1. **Ingest:** Download OGG voice note from WhatsApp CDN.
2. **ASR:** Convert OGG → WAV and transcribe using IndicWhisper.
3. **Intent Extraction:** Run transcript through few-shot LLM prompts to extract intents and entities (e.g., standardizing crop codes and state abbreviations).
4. **Task Execution:** Route to the specific service (e.g., CEDA API for Mandi prices).
5. **Response Generation:** Format the data into conversational, TTS-optimized text in the user's detected language.
6. **TTS:** Synthesize speech and convert back to WhatsApp-compatible OGG Opus (<100KB target).
7. **Dispatch:** Send audio back to the user via WhatsApp Cloud API.

---

## 🧪 Evaluation & Testing

VaakShastra includes a robust synthetic evaluation harness containing 50 diverse test cases across multiple Indian languages, tracking 7 distinct quality metrics.

```bash
# Run unit tests
pytest tests/ -v

# Run end-to-end evaluation harness
python -m vaakshastra.eval.harness
```

Check the generated markdown reports in `vaakshastra/eval/reports/` for detailed F1 scores and latency percentiles.

---

## 🤝 Contributing

Contributions are welcome! Please read the [**Contributing Guidelines**](CONTRIBUTING.md) to get started with the development workflow.

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
