# Contributing to VaakShastra

First off, thank you for considering contributing to VaakShastra! It's people like you that make this voice intelligence layer stronger and more resilient for India's vernacular internet users.

## 1. Where to Start

If you're looking for a way to contribute, you can:
- Check the [Issues](https://github.com/yourusername/VaakShastra/issues) tab for `good first issue` labels.
- Add support for a new regional language (e.g., Gujarati, Bengali, Tamil).
- Write a new API handler in `vaakshastra/tasks/` for a different government scheme.
- Improve the LLM prompts in `prompts/intent_extraction.py` with better edge-case handling.

## 2. Development Setup

1. **Fork & Clone:** Fork the repository and clone it locally.
2. **Virtual Environment:** 
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Environment Variables:** Copy `.env.example` to `.env` and add your API keys (you only *strictly* need a Groq key for local development as it handles both ASR and LLM fallbacks).

## 3. Adding a New Task Handler

If you want to add a new service (e.g., checking Weather or NREGA job cards):
1. **Prompts:** Add the new intent category to `prompts/intent_extraction.py` and update the few-shot examples.
2. **Handler:** Create a new handler in `vaakshastra/tasks/` inheriting from `BaseTaskHandler`.
3. **Routing:** Update `vaakshastra/pipeline/graph.py` to route your new intent to your new handler.
4. **Testing:** Add at least 3 synthetic test cases to `vaakshastra/eval/harness.py`.

## 4. Testing & Evaluation

Before submitting a Pull Request, please run the unit tests and the evaluation harness to ensure the AI pipeline's accuracy hasn't degraded.

```bash
# Run unit tests
pytest tests/ -v

# Run the 50-case evaluation harness
python -m vaakshastra.eval.harness
```

If the evaluation harness drops below a 75% Intent Accuracy or 70% Entity Accuracy threshold, your PR will not pass CI.

## 5. Pull Request Process

1. Create a descriptive branch name (`feature/add-nrega-handler` or `bugfix/marathi-asr-fix`).
2. Make your changes and commit them with clear messages.
3. Push to your fork and submit a Pull Request.
4. The GitHub Actions CI will automatically run the evaluation harness and post the results as a comment on your PR.
5. A maintainer will review your code. 

Thank you for building for Bharat! 🇮🇳
